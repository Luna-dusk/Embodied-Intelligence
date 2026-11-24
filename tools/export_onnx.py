# -*- coding: utf-8 -*-
"""导出 ONNX 并与 PyTorch 对比推理速度。

用法：
    python tools/export_onnx.py --video 素材视频（深蹲）.mp4 --frames 80
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def sample_frames(video, n):
    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def preprocess(frame, size):
    img = cv2.resize(frame, (size, size))
    x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ONNX 导出与速度对比")
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="yolov8n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--frames", type=int, default=80)
    args = parser.parse_args(argv)

    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, args.model))

    t0 = time.perf_counter()
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, simplify=True)
    print("导出完成：{}（{:.1f}s，{:.1f} MB）".format(
        os.path.basename(onnx_path), time.perf_counter() - t0,
        os.path.getsize(onnx_path) / 1e6))

    frames = sample_frames(os.path.join(ROOT, args.video), args.frames)
    if not frames:
        raise SystemExit("没取到视频帧")
    print("测试帧数：{}".format(len(frames)))

    # PyTorch（ultralytics 全流程，含前处理）
    for f in frames[:5]:
        model.predict(f, imgsz=args.imgsz, verbose=False)
    t0 = time.perf_counter()
    for f in frames:
        model.predict(f, imgsz=args.imgsz, verbose=False)
    pt_ms = (time.perf_counter() - t0) / len(frames) * 1000

    # ONNX Runtime（纯推理 + 简化前处理，仅用于速度对比）
    import onnxruntime as ort
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    name = sess.get_inputs()[0].name
    batch = [preprocess(f, args.imgsz) for f in frames]
    for x in batch[:5]:
        sess.run(None, {name: x})
    t0 = time.perf_counter()
    for x in batch:
        sess.run(None, {name: x})
    ort_ms = (time.perf_counter() - t0) / len(frames) * 1000

    print("\n{:<26}{:>10}{:>10}".format("后端", "ms/帧", "FPS"))
    print("-" * 46)
    print("{:<26}{:>10.1f}{:>10.1f}".format("PyTorch (含前处理)", pt_ms, 1000 / pt_ms))
    print("{:<26}{:>10.1f}{:>10.1f}".format(
        "ONNX Runtime ({})".format(providers[0].replace("ExecutionProvider", "")),
        ort_ms, 1000 / ort_ms))
    print("\n速度比：ONNX / PyTorch = {:.2f}x".format(ort_ms / pt_ms))
    print("说明：两者前处理不同（PyTorch 走 ultralytics 全流程，ONNX 用简化缩放），")
    print("      该表只用于比较推理耗时，不代表端到端延迟。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
