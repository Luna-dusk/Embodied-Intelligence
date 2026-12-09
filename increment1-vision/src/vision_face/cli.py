# -*- coding: utf-8 -*-
"""命令行入口：F1 = 摄像头 / 网页流 / 图片 → 检测 → 画框。

用法（在 increment1-vision 目录下）：

    PYTHONPATH=src python -m vision_face --list-cameras
    PYTHONPATH=src python -m vision_face --source /dev/video0 --no-show
    PYTHONPATH=src python -m vision_face --source http://127.0.0.1:8080/stream.mjpg --no-show
    PYTHONPATH=src python -m vision_face --source ../zidane.jpg --show

F1 只有检测；识别在 F2。``--detect-only`` 现在就是默认行为。
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from . import __version__
from .backend import load_model
from .camera import describe_devices, list_video_devices, make_source
from .config import load_config, resolve
from .detect import FaceDetector
from .overlay import draw


def build_parser():
    parser = argparse.ArgumentParser(
        description="F1：人脸检测（SCRFD + TensorRT / ONNX Runtime）")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--list-cameras", action="store_true",
                        help="列出视频设备后退出")
    parser.add_argument("--config", default="", help="config.yaml 路径")
    parser.add_argument("--source", default=None,
                        help="auto / 0 / /dev/video0 / http://.../stream.mjpg / 视频 / 图片")
    parser.add_argument("--backend", default=None,
                        help="auto / tensorrt / onnxruntime")
    parser.add_argument("--model", default="", help="显式指定检测模型（.engine 或 .onnx）")
    parser.add_argument("--imgsz", type=int, default=None, help="检测输入边长（默认 640）")
    parser.add_argument("--det-thresh", type=float, default=None)
    parser.add_argument("--nms-thresh", type=float, default=None)
    parser.add_argument("--width", type=int, default=None, help="摄像头采集宽度")
    parser.add_argument("--height", type=int, default=None, help="摄像头采集高度")
    parser.add_argument("--fourcc", default=None, help="摄像头像素格式（默认 MJPG）")
    parser.add_argument("--image-fps", type=float, default=30.0,
                        help="图片源循环速度；0 = 不限速")
    parser.add_argument("--show", dest="show", action="store_true", default=None)
    parser.add_argument("--no-show", dest="show", action="store_false")
    parser.add_argument("--snapshot-dir", default=None, help="每隔几秒存一张标注图")
    parser.add_argument("--snapshot-every", type=float, default=None, help="秒；0 = 不存")
    parser.add_argument("--duration", type=float, default=0.0, help="运行多少秒后退出；0 = 不限")
    parser.add_argument("--max-frames", type=int, default=0, help="处理多少帧后退出；0 = 不限")
    parser.add_argument("--print-every", type=float, default=5.0, help="状态打印间隔（秒）")
    parser.add_argument("--detect-only", action="store_true",
                        help="只检测不识别（F1 默认；识别在 F2 加入）")
    return parser


def _pick(*values):
    """返回第一个不是 None 的值。"""
    for value in values:
        if value is not None:
            return value
    return None


def _model_path(cfg, backend, explicit, prefer_engine):
    if explicit:
        return resolve(explicit)
    model = cfg.get("model") or {}
    engine = resolve(model.get("det_engine"))
    onnx = resolve(model.get("det_onnx"))
    name = str(backend or "auto").lower()
    if name in ("tensorrt", "trt"):
        return engine
    if name in ("onnxruntime", "onnx", "ort"):
        return onnx
    if prefer_engine:
        return engine
    return onnx


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.list_cameras:
        print(describe_devices(list_video_devices()))
        return 0

    cfg = load_config(args.config or None)
    model_cfg = cfg.get("model") or {}
    runtime = cfg.get("runtime") or {}

    backend = _pick(args.backend, runtime.get("backend"), "auto")
    source_spec = _pick(args.source, runtime.get("source"), "auto")
    width = int(_pick(args.width, runtime.get("camera_width"), 640))
    height = int(_pick(args.height, runtime.get("camera_height"), 480))
    fourcc = _pick(args.fourcc, runtime.get("camera_fourcc"), "MJPG")
    imgsz = int(_pick(args.imgsz, model_cfg.get("input_size"), 640))
    det_thresh = float(_pick(args.det_thresh, model_cfg.get("det_thresh"), 0.5))
    nms_thresh = float(_pick(args.nms_thresh, model_cfg.get("nms_thresh"), 0.4))
    show = bool(_pick(args.show, runtime.get("show"), True))
    snapshot_dir = _pick(args.snapshot_dir, runtime.get("snapshot_dir"), "") or ""
    snapshot_every = float(_pick(args.snapshot_every, runtime.get("snapshot_every"), 0.0) or 0.0)

    # 选模型：auto 时板子上有引擎就用引擎，PC 上用 onnx
    explicit = args.model
    prefer_engine = os.path.exists(resolve(model_cfg.get("det_engine") or ""))
    path = _model_path(cfg, backend, explicit, prefer_engine)
    if not path or not os.path.exists(path):
        print("[错误] 找不到检测模型：{}".format(path))
        print("  PC：bash scripts/fetch_models.sh")
        print("  板子：先 scp 模型，再 bash scripts/build_engines.sh")
        return 2

    print("[模型] {}  ({:.1f} MB)".format(path, os.path.getsize(path) / 1e6))
    model = load_model(path, backend=backend)
    print("[后端] {}  输入 {}".format(model.kind, getattr(model, "input_shape", "?")))
    detector = FaceDetector(model, size=imgsz, thresh=det_thresh, nms_thresh=nms_thresh)
    print("[检测] 输入 {}x{}  阈值 {:.2f}  NMS {:.2f}".format(
        detector.input_w, detector.input_h, det_thresh, nms_thresh))

    # 首次推理会触发 TensorRT 的 tactic 预热（板上约 1.5 秒），先空跑一帧
    print("[预热] 首次推理较慢，属正常……")
    warm = np.zeros((height, width, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    detector.detect(warm)
    print("[预热] 完成，用时 %.1f 秒" % (time.perf_counter() - t0))

    source = make_source(source_spec, camera_device=runtime.get("camera_device", "0"),
                         width=width, height=height, fourcc=fourcc,
                         image_fps=args.image_fps)
    print("[输入] {} {}".format(getattr(source, "name", "?"), source_spec))
    if getattr(source, "is_live", False) and hasattr(source, "device"):
        print("[输入] 实际采集 {}x{}".format(
            getattr(source, "width", "?"), getattr(source, "height", "?")))

    if show:
        try:
            cv2.namedWindow("vision_face")
        except Exception as exc:  # noqa: BLE001 无显示环境（板上）就自动关掉
            print("[显示] 打不开窗口（{}），改为无窗口运行".format(exc))
            show = False

    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)
        print("[快照] 每 {} 秒存一张到 {}".format(snapshot_every, snapshot_dir))

    start = time.perf_counter()
    window_start = start
    window_frames = 0
    window_det = []
    # 长跑时不能逐帧存 timing（44k 帧 ≈ 15 MB，内存会线性涨），只累加
    total_det = {"total_ms": 0.0, "infer_ms": 0.0, "prep_ms": 0.0, "decode_ms": 0.0}
    total_frames = 0
    last_print = start
    last_snapshot = 0.0
    fps = 0.0
    idle_reports = 0

    print("[运行] 开始（Ctrl+C 退出）")
    try:
        while True:
            frame = source.wait_frame(timeout=2.0)
            now = time.perf_counter()
            if frame is None:
                if not getattr(source, "is_live", False):
                    print("[输入] 读到结尾")
                    break
                idle_reports += 1
                if idle_reports == 5:
                    print("[等待] 10 秒没有新帧。摄像头可能被其他进程占用"
                          "（板上常驻的 board_stream.py？），或设备异常。")
                elif idle_reports % 10 == 1:
                    print("[等待] 仍未拿到新帧（累计 {} 次超时）".format(idle_reports))
                if args.duration and now - start >= args.duration:
                    break
                if args.max_frames and total_frames >= args.max_frames:
                    break
                continue

            det = detector.detect(frame)
            total_frames += 1
            window_frames += 1
            window_det.append(det.timing)
            for key in total_det:
                total_det[key] += det.timing.get(key, 0.0)

            dt = now - window_start
            if dt >= 1.0:
                fps = window_frames / dt
                window_frames = 0
                window_start = now

            annotated = draw(frame, det, fps=fps if fps > 0 else None)

            if show:
                try:
                    cv2.imshow("vision_face", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                except Exception as exc:  # noqa: BLE001
                    print("[显示] 窗口出错（{}），改为无窗口运行".format(exc))
                    show = False

            if snapshot_dir and snapshot_every > 0 and now - last_snapshot >= snapshot_every:
                last_snapshot = now
                name = time.strftime("snap_%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(os.path.join(snapshot_dir, name), annotated)

            if now - last_print >= args.print_every:
                last_print = now
                avg = _avg_timing(window_det)
                print("[状态] {:.0f} 秒  帧 {}  约 {:.1f} FPS  人脸 {}  "
                      "检测 {:.1f} ms（推理 {:.1f}）".format(
                          now - start, total_frames, fps, len(det),
                          avg["total_ms"], avg["infer_ms"]))
                window_det = []

            if args.duration and now - start >= args.duration:
                break
            if args.max_frames and total_frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[运行] 用户中断")
    finally:
        try:
            source.release()
        except Exception:
            pass
        if show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    elapsed = time.perf_counter() - start
    if total_frames:
        avg = {key: total_det[key] / float(total_frames) for key in total_det}
    else:
        avg = {"total_ms": 0.0, "infer_ms": 0.0}
    print("[结束] 运行 {:.1f} 秒，处理 {} 帧，平均 {:.1f} FPS，"
          "检测平均 {:.1f} ms（推理 {:.1f} ms）".format(
              elapsed, total_frames,
              total_frames / elapsed if elapsed > 0 else 0.0,
              avg["total_ms"], avg["infer_ms"]))
    return 0


def _avg_timing(items):
    """把一批 timing 字典取平均。"""
    if not items:
        return {"total_ms": 0.0, "infer_ms": 0.0}
    keys = ("total_ms", "infer_ms", "prep_ms", "decode_ms")
    out = {}
    for key in keys:
        out[key] = sum(item.get(key, 0.0) for item in items) / float(len(items))
    return out


if __name__ == "__main__":
    sys.exit(main())
