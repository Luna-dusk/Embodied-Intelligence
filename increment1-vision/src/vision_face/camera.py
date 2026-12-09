# -*- coding: utf-8 -*-
"""视频输入源。

支持四类输入：

* **摄像头**：Linux / Jetson 用 V4L2，设备可以写 ``/dev/video0`` 或索引 ``0``；
  Windows 用 DirectShow，写索引。
* **MJPEG 网页流**：``http://127.0.0.1:8080/stream.mjpg``。板上 ``board_stream.py``
  常驻时用它，就不用抢 ``/dev/video0``。
* **视频文件**：逐帧读，读完返回 None。
* **图片**：循环当作摄像头用（测流水线、演示时可复现）。

摄像头与网页流都在后台线程里只保留「最新一帧」，主循环不会拿到积压的旧帧。
接口统一为 ``wait_frame(timeout)``：阻塞到有新帧为止，超时返回 None。
"""

import glob
import os
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def default_backend():
    """当前平台默认的 OpenCV 采集后端。"""
    if os.name == "nt":
        return cv2.CAP_DSHOW
    return getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)


def normalize_device(device):
    if isinstance(device, str):
        text = device.strip()
        if text.isdigit():
            return int(text)
        return text
    return device


# ---------------------------------------------------------------- 线程源基类
class _LatestFrameSource(object):
    """后台线程只保留最新帧的源。"""

    is_live = True
    name = "source"

    def __init__(self):
        self._frame = None
        self._seq = 0
        self._cursor = 0
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._thread = None

    def _start(self):
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()

    def _publish(self, frame):
        with self._cv:
            self._frame = frame
            self._seq += 1
            self._cv.notify_all()

    def wait_frame(self, timeout=2.0):
        """等一帧「没处理过的」；超时返回 None，不会把同一帧交两次。"""
        with self._cv:
            if not self._cv.wait_for(lambda: self._seq > self._cursor, timeout):
                return None
            self._cursor = self._seq
            return None if self._frame is None else self._frame.copy()

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    # 子类实现
    def _loop(self):
        raise NotImplementedError


# ---------------------------------------------------------------- 摄像头
class CameraSource(_LatestFrameSource):
    """V4L2 / DirectShow 摄像头。"""

    name = "camera"

    def __init__(self, device=0, width=640, height=480, fourcc="MJPG", backend=None):
        super(CameraSource, self).__init__()
        self.device = normalize_device(device)
        self._backend = default_backend() if backend is None else int(backend)
        self._want = (int(width or 0), int(height or 0), str(fourcc or "").strip())
        self.reconnects = 0
        self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError(
                "无法打开摄像头 {!r}。\n"
                "  1) 用 --list-cameras 看看系统里有哪些设备；\n"
                "  2) 板上常驻的 board_stream.py 会占着 /dev/video0，"
                "可以先停掉它，或改用\n"
                "     --source http://127.0.0.1:8080/stream.mjpg".format(self.device))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height or 0)
        self._start()

    def _open(self):
        cap = cv2.VideoCapture(self.device, self._backend)
        if not cap.isOpened() and self._backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.device)
        width, height, fourcc = self._want
        try:
            # 先定格式再定分辨率：很多相机不指定格式时给的画面又糊帧率又低。
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _loop(self):
        lost_since = 0.0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                # 设备被禁用时 read() 可能阻塞近 1 秒，所以按时间而不是帧数判定
                now = time.time()
                if not lost_since:
                    lost_since = now
                if now - lost_since >= 1.0:
                    lost_since = 0.0
                    if self._reopen():
                        self.reconnects += 1
                        print("[相机] 已重新连接（第 {} 次）".format(self.reconnects))
                time.sleep(0.01)
                continue
            lost_since = 0.0
            self._publish(frame)

    def _reopen(self):
        try:
            self.cap.release()
        except Exception:
            pass
        time.sleep(0.3)
        try:
            self.cap = self._open()
            return bool(self.cap.isOpened())
        except Exception:
            return False

    def release(self):
        _LatestFrameSource.release(self)
        # OpenCV 的 release() 在采集线程卡在 DQBUF 时可能一直不返回
        # （比如设备被另一个进程同时打开、拿不到帧）。放到守护线程里等一小会儿，
        # 超时就不再管它，保证进程能正常退出。
        thread = threading.Thread(target=self._release_cap, daemon=True)
        thread.start()
        thread.join(timeout=2.0)

    def _release_cap(self):
        try:
            self.cap.release()
        except Exception:
            pass


# ---------------------------------------------------------------- MJPEG 网页流
class MjpegSource(_LatestFrameSource):
    """从 multipart/x-mixed-replace 的 MJPEG 流里解出最新帧。"""

    name = "mjpeg"

    def __init__(self, url, timeout=10.0):
        super(MjpegSource, self).__init__()
        self.url = url
        self._timeout = float(timeout)
        self.reconnects = 0
        self._start()

    def _loop(self):
        import urllib.request

        while not self._stop.is_set():
            try:
                request = urllib.request.Request(
                    self.url, headers={"User-Agent": "vision-face/0.1"})
                response = urllib.request.urlopen(request, timeout=self._timeout)
                buf = b""
                while not self._stop.is_set():
                    chunk = response.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start < 0:
                            buf = buf[-1:]
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end < 0:
                            buf = buf[start:]
                            break
                        jpg = buf[start:end + 2]
                        buf = buf[end + 2:]
                        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8),
                                             cv2.IMREAD_COLOR)
                        if frame is not None:
                            self._publish(frame)
                    if len(buf) > 4 * 1024 * 1024:
                        buf = buf[-65536:]  # 异常流不能让缓冲无限涨
                try:
                    response.close()
                except Exception:
                    pass
            except Exception:
                time.sleep(1.0)
                self.reconnects += 1


# ---------------------------------------------------------------- 文件 / 图片
class VideoFileSource(object):
    """视频文件：顺序读，读完返回 None。"""

    is_live = False
    name = "video"

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开视频文件：{}".format(path))
        self.path = path
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def wait_frame(self, timeout=2.0):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


class ImageSource(object):
    """把一张图循环当作摄像头用；fps_limit=0 表示不限速。"""

    is_live = False
    name = "image"

    def __init__(self, path, fps_limit=30.0):
        self.frame = cv2.imread(path)
        if self.frame is None:
            raise RuntimeError("读不到图片：{}".format(path))
        self.path = path
        self._period = 1.0 / float(fps_limit) if fps_limit and fps_limit > 0 else 0.0
        self._next = 0.0

    def wait_frame(self, timeout=2.0):
        if self._period:
            delay = self._next - time.time()
            if delay > 0:
                time.sleep(delay)
            self._next = max(time.time(), self._next) + self._period
        return self.frame.copy()

    def release(self):
        pass


# ---------------------------------------------------------------- 设备发现
def _run(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=8)
        return out.decode("utf-8", "replace")
    except Exception:
        return ""


def list_video_devices():
    """返回 ``[{"device": ..., "name": ..., "formats": ...}, ...]``。

    Linux 下优先用 ``v4l2-ctl``；没有就退回扫描 ``/dev/video*``。Windows 返回空列表。
    """
    if os.name == "nt":
        return []

    devices = []
    if shutil.which("v4l2-ctl"):
        text = _run(["v4l2-ctl", "--list-devices"])
        current = None
        for line in text.splitlines():
            if not line.strip():
                current = None
                continue
            if not line.startswith("\t"):
                current = {"device": None, "name": line.strip().rstrip(":"), "formats": ""}
                devices.append(current)
            elif current is not None and line.strip().startswith("/dev/video"):
                if current["device"] is None:
                    current["device"] = line.strip()
        for item in devices:
            if item["device"]:
                item["formats"] = _run(
                    ["v4l2-ctl", "-d", item["device"], "--list-formats-ext"])
        return devices

    for path in sorted(glob.glob("/dev/video*")):
        devices.append({"device": path, "name": path, "formats": ""})
    return devices


def describe_devices(devices):
    """把设备列表格式化成便于打印的文字。"""
    if not devices:
        return "没有找到视频设备（Windows 下请直接用 --source 0/1 试）。"
    lines = []
    for item in devices:
        lines.append("{}  {}".format(item.get("device") or "?", item.get("name") or ""))
        for line in (item.get("formats") or "").splitlines():
            if "Pixel Format" in line or "Size: Discrete" in line:
                lines.append("    " + line.strip())
    return "\n".join(lines)


# ---------------------------------------------------------------- 工厂
def classify_source(spec, camera_device="0"):
    """把 --source 的取值归类：返回 (kind, token)，kind 是 camera/url/image/video。

    ``auto`` 或空值使用 ``camera_device``。
    """
    token = str(spec if spec is not None else "").strip()
    if token.lower() in ("", "auto"):
        token = str(camera_device or "0")
    low = token.lower()
    if low.startswith("http://") or low.startswith("https://"):
        return "url", token
    if os.name == "nt" and token.startswith("/dev/video"):
        return "camera", "0"
    if token.isdigit() or token.startswith("/dev/video"):
        return "camera", token
    if low.endswith(IMAGE_EXTS):
        return "image", os.path.abspath(token)
    return "video", os.path.abspath(token)


def make_source(spec, camera_device="0", width=640, height=480, fourcc="MJPG",
                image_fps=30.0):
    """按 --source 建输入源。"""
    kind, token = classify_source(spec, camera_device)
    if kind == "camera":
        return CameraSource(token, width=width, height=height, fourcc=fourcc)
    if kind == "url":
        return MjpegSource(token)
    if kind == "image":
        return ImageSource(token, fps_limit=image_fps)
    return VideoFileSource(token)
