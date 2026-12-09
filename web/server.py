# -*- coding: utf-8 -*-
"""本地网页看板：实时摄像头 + YOLO 姿态检测 + 深蹲计数 + DeepSeek 点评。

运行（电脑上）：

    cd pose-squat-coach
    python web/server.py
    # 默认拉板子的 MJPEG 流；没有板子时自动退回本机摄像头 0

    python web/server.py --source 0                  # 直接用电脑摄像头
    python web/server.py --source http://192.168.55.1:8080/stream.mjpg

浏览器打开：

    http://127.0.0.1:8000

DeepSeek 的 Key 填在 web/.env 的 LLM_API_KEY（该文件已被 gitignore）。
"""

import argparse
import json
import os
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_STATIC = os.path.join(_HERE, "static")
sys.path.insert(0, os.path.join(_ROOT, "src"))


def load_env():
    """读取 web/.env，写进环境变量（不覆盖已有值）。"""
    path = os.path.join(_HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(),
                                  value.strip().strip('"').strip("'"))


load_env()

from pose_squat_coach.config import get_llm_api_key, load_config  # noqa: E402
from pose_squat_coach.feedback.llm import call_llm  # noqa: E402
from pose_squat_coach.inference import create_backend  # noqa: E402
from pose_squat_coach.rules import create_engine  # noqa: E402
from pose_squat_coach.tracking.person_select import (  # noqa: E402
    PersonSelector, pick_person_tracked)
from pose_squat_coach.tracking.side_check import SideSanity  # noqa: E402
from pose_squat_coach.ui.text import draw_cn_text  # noqa: E402

DEFAULT_SOURCE = "http://192.168.55.1:8080/stream.mjpg"


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class MjpegClient(object):
    """从 MJPEG 网页流里解出最新一帧（板子上的 board_stream.py）。"""

    def __init__(self, url, timeout=8.0):
        self.url = url
        self._frame = None
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._seq = 0
        self._last_read = -1
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="mjpeg", daemon=True)
        self._thread.start()
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._frame is not None:
                return
            time.sleep(0.05)
        raise RuntimeError("连接 {} 后没有收到画面".format(url))

    def _loop(self):
        while not self._stop.is_set():
            try:
                import requests
                resp = requests.get(self.url, stream=True, timeout=10)
                resp.raise_for_status()
                buf = b""
                for chunk in resp.iter_content(chunk_size=4096):
                    if self._stop.is_set():
                        break
                    buf += chunk
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start < 0:
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end < 0:
                            break
                        jpg = buf[start:end + 2]
                        buf = buf[end + 2:]
                        frame = cv2.imdecode(
                            np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            with self._cv:
                                self._frame = frame
                                self._seq += 1
                                self._cv.notify_all()
                resp.close()
            except Exception as exc:  # noqa: BLE001 断流后自动重连
                print("[Source] 视频流断开，重连：{}".format(exc))
                time.sleep(1.0)

    def read(self):
        """只在有新帧时返回；没有新帧返回 None（避免重复推理、虚高 FPS）。"""
        with self._cv:
            if self._seq == self._last_read:
                self._cv.wait(timeout=0.25)
            if self._seq == self._last_read or self._frame is None:
                return None
            self._last_read = self._seq
            return self._frame.copy()

    def release(self):
        self._stop.set()


class LocalCamera(object):
    def __init__(self, device, width=640, height=480, fourcc="MJPG"):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头：{}".format(device))
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


class Dashboard(object):
    def __init__(self, cfg, source, imgsz, width, height, fourcc, flip=True):
        self.cfg = cfg
        self.flip = bool(flip)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.runtime = cfg.get("runtime") or {}
        self.llm_cfg = cfg.get("llm") or {}
        self.api_key = get_llm_api_key()
        self.cooldown = float((cfg.get("feedback") or {}).get("cooldown_sec", 8))

        self.source = source
        self.source_desc = source.url if isinstance(source, MjpegClient) else str(source)
        self.imgsz = int(imgsz)
        self.backend = create_backend(cfg, imgsz=imgsz)
        self.engines = [create_engine(name, cfg)
                        for name in (cfg.get("active_exercises") or ["squat"])]
        self.selector = PersonSelector(
            iou_thresh=float(self.runtime.get("person_iou", 0.25)),
            lost_frames=int(self.runtime.get("person_lost_frames", 5)),
            switch_frames=int(self.runtime.get("person_switch_frames", 6)))
        self.side = SideSanity(max_cross_frames=int(self.runtime.get("side_check_frames", 8)))
        self.person_conf = float(self.runtime.get("person_conf", 0.35))
        pose_cfg = cfg.get("pose") or {}
        self.kp_conf = float(pose_cfg.get("conf_thres", 0.5))
        self.min_kp = int(pose_cfg.get("min_kp", 8))

        self.fps = 0.0
        self.persons = 0
        self.valid = False
        self.side_ok = True
        self.angles = {}
        self.feedback = ""
        self.feedback_ts = 0.0
        self.llm_used = False
        self._last_llm = 0.0
        self.started_at = time.time()
        self._latest_jpeg = None
        self._jpeg_lock = threading.Lock()
        self._times = []

        self.thread = threading.Thread(target=self._run, name="worker", daemon=True)

    # ---------- 主循环 ----------
    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            frame = self.source.read()
            if frame is None:
                time.sleep(0.005)
                continue
            loop_start = time.perf_counter()
            try:
                result = self.backend.predict(frame, imgsz=self.imgsz)
            except Exception as exc:  # noqa: BLE001 一帧失败不拖垮看板
                print("[推理] 失败：{}".format(exc))
                time.sleep(0.1)
                continue
            keypoints, _area, persons, valid, _switched = pick_person_tracked(
                result, self.selector, self.person_conf,
                kp_conf=self.kp_conf, min_kp=self.min_kp)
            side_ok = self.side.update(keypoints if valid else None)
            for eng in self.engines:
                _side, angle, events = eng.update(
                    keypoints if (valid and side_ok) else None)
                self.angles[eng.name] = angle
                for event in events:
                    if event.get("type") == "warning":
                        continue
                    self._on_rep(eng, event)

            # 显示可以镜像（自拍视角），但计数/左右判定用未镜像的原始关键点。
            display = cv2.flip(frame, 1) if self.flip else frame
            kp_draw = keypoints
            if self.flip and keypoints is not None:
                kp_draw = keypoints.copy()
                kp_draw[:, 0] = (display.shape[1] - 1) - kp_draw[:, 0]
            if valid and kp_draw is not None:
                for eng in self.engines:
                    display = eng.draw_skeleton(display, kp_draw)

            with self.lock:
                self.persons = persons
                self.valid = valid
                self.side_ok = side_ok
            self._draw_hud(display)
            self._push_jpeg(display)

            now = time.time()
            self._times.append(now)
            self._times = [t for t in self._times if now - t <= 2.0]
            if len(self._times) >= 2:
                self.fps = (len(self._times) - 1) / max(1e-6, self._times[-1] - self._times[0])

    def _on_rep(self, engine, event):
        now = time.time()
        if now - self._last_llm < self.cooldown:
            return
        self._last_llm = now
        threading.Thread(target=self._llm_call, args=(engine, event), daemon=True).start()

    def _llm_call(self, engine, event):
        text, ok = call_llm(event, engine, self.llm_cfg, self.api_key)
        with self.lock:
            self.feedback = text
            self.feedback_ts = time.time()
            self.llm_used = bool(ok and self.api_key)

    def _draw_hud(self, frame):
        with self.lock:
            fps, persons, valid, side_ok = self.fps, self.persons, self.valid, self.side_ok
            feedback, feedback_ts = self.feedback, self.feedback_ts
        counts = "  ".join("{} {}".format(e.display_name, e.count) for e in self.engines)
        line = "FPS {:.1f}  人数 {}  {}".format(fps, persons, counts)
        draw_cn_text(frame, line, org=(16, 30), size=24, color=(0, 255, 255))
        if not valid:
            draw_cn_text(frame, "未检测到完整人形，请让头到脚进入画面",
                         org=(16, 66), size=22, color=(0, 200, 255))
        elif not side_ok:
            draw_cn_text(frame, "左右腿关键点疑似串位，已暂停计数",
                         org=(16, 66), size=22, color=(0, 120, 255))
        if feedback and time.time() - feedback_ts < 10.0:
            draw_cn_text(frame, "教练：" + feedback,
                         org=(16, frame.shape[0] - 24), size=26, color=(0, 255, 120))

    def _push_jpeg(self, frame):
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._jpeg_lock:
                self._latest_jpeg = jpg.tobytes()

    def latest_jpeg(self):
        with self._jpeg_lock:
            return self._latest_jpeg

    # ---------- 状态 / 操作 ----------
    def status(self):
        with self.lock:
            feedback, feedback_ts = self.feedback, self.feedback_ts
            payload = {
                "fps": round(self.fps, 1),
                "persons": self.persons,
                "valid": self.valid,
                "side_ok": self.side_ok,
                "angles": {k: round(float(v), 1) if v is not None else None
                           for k, v in self.angles.items()},
                "feedback": feedback,
                "feedback_age": round(time.time() - feedback_ts, 1) if feedback_ts else None,
                "llm": bool(self.api_key),
                "llm_used": self.llm_used,
                "backend": getattr(self.backend, "name", "?"),
                "source": self.source_desc,
                "flip": self.flip,
                "uptime": round(time.time() - self.started_at, 1),
            }
        payload["counts"] = {e.name: e.count for e in self.engines}
        payload["names"] = {e.name: e.display_name for e in self.engines}
        return payload

    def reset_counts(self):
        for eng in self.engines:
            eng.count = 0
        with self.lock:
            self.feedback = ""
            self.feedback_ts = 0.0

    def recalibrate(self):
        for eng in self.engines:
            restart = getattr(eng, "restart_calibration", None)
            if restart:
                restart()

    def toggle_flip(self):
        with self.lock:
            self.flip = not self.flip
        return self.flip

    def stop_all(self):
        self.stop.set()
        self.source.release()


class Handler(BaseHTTPRequestHandler):
    dashboard = None

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._file(os.path.join(_STATIC, "index.html"), "text/html; charset=utf-8")
        if self.path.startswith("/static/"):
            name = os.path.basename(self.path[len("/static/"):])
            return self._file(os.path.join(_STATIC, name), self._content_type(name))
        if self.path == "/api/status":
            return self._json(self.dashboard.status())
        if self.path.startswith("/stream.mjpg"):
            return self._stream()
        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/reset":
            self.dashboard.reset_counts()
            return self._json({"ok": True})
        if self.path == "/api/recalibrate":
            self.dashboard.recalibrate()
            return self._json({"ok": True})
        if self.path == "/api/flip":
            return self._json({"ok": True, "flip": self.dashboard.toggle_flip()})
        self.send_error(404)

    def _file(self, path, content_type):
        if not os.path.exists(path):
            self.send_error(404)
            return
        with open(path, "rb") as handle:
            body = handle.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while True:
                jpg = self.dashboard.latest_jpeg()
                if jpg:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n")
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                time.sleep(1.0 / 25)
        except (BrokenPipeError, ConnectionResetError):
            return

    @staticmethod
    def _content_type(name):
        if name.endswith(".css"):
            return "text/css; charset=utf-8"
        if name.endswith(".js"):
            return "application/javascript; charset=utf-8"
        if name.endswith(".html"):
            return "text/html; charset=utf-8"
        if name.endswith(".svg"):
            return "image/svg+xml"
        return "application/octet-stream"

    def log_message(self, fmt, *args):
        pass


def build_source(spec, cfg, width, height, fourcc):
    if spec == "auto":
        spec = DEFAULT_SOURCE
    if str(spec).startswith("http"):
        try:
            return MjpegClient(str(spec))
        except Exception as exc:  # noqa: BLE001 板子没开流时退回本机摄像头
            print("[Source] {} 不可用（{}），改用本机摄像头 0".format(spec, exc))
            spec = "0"
    return LocalCamera(int(spec) if str(spec).isdigit() else spec,
                       width, height, fourcc)


def main(argv=None):
    parser = argparse.ArgumentParser(description="深蹲教练网页看板")
    parser.add_argument("--source", default="auto",
                        help="auto / 0 / 设备路径 / MJPEG URL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--backend", default=None,
                        help="auto / ultralytics / onnx / tensorrt")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--flip", dest="flip", action="store_true", default=True,
                        help="镜像画面（默认开，符合自拍视角）")
    parser.add_argument("--no-flip", dest="flip", action="store_false",
                        help="关闭镜像")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.backend:
        cfg.setdefault("runtime", {})["backend"] = args.backend

    source = build_source(args.source, cfg, args.width, args.height, args.fourcc)
    dashboard = Dashboard(cfg, source, args.imgsz, args.width, args.height,
                          args.fourcc, flip=args.flip)
    dashboard.imgsz = args.imgsz
    Handler.dashboard = dashboard
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    dashboard.start()

    print("看板已启动：http://{}:{}/".format(args.host, args.port))
    print("  摄像头：{}".format(dashboard.source_desc))
    print("  推理后端：{}".format(getattr(dashboard.backend, "name", "?")))
    print("  DeepSeek：{}".format("已配置" if dashboard.api_key else
                                  "未配置（点评用内置规则）"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        dashboard.stop_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
