# -*- coding: utf-8 -*-
"""小样本微调 YOLO pose（批次 C 的训练入口）。

用法：
    # 先跑 5 轮验证管线通不通（几十秒）
    python tools/train_pose.py --data datasets/squat_pose/data.yaml --epochs 5

    # 人工修正 hard/ 之后正式训练
    python tools/train_pose.py --data datasets/squat_pose/data.yaml --epochs 60
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def main(argv=None):
    parser = argparse.ArgumentParser(description="微调 YOLO pose")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="yolov8n-pose.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2, help="Windows 下别开太大")
    parser.add_argument("--name", default="squat_pose_ft")
    parser.add_argument("--device", default=None)
    parser.add_argument("--freeze", type=int, default=0, help="冻结前 N 层，小数据防过拟合")
    parser.add_argument("--lr0", type=float, default=0.0, help="初始学习率，0=用默认")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.model)
    kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=os.path.join(ROOT, "runs", "pose"),
        name=args.name,
        exist_ok=True,
        verbose=False,
    )
    if args.device:
        kwargs["device"] = args.device
    if args.freeze:
        kwargs["freeze"] = args.freeze
    if args.lr0:
        kwargs["lr0"] = args.lr0
    model.train(**kwargs)

    best = os.path.join(ROOT, "runs", "pose", args.name, "weights", "best.pt")
    print("\n训练完成，权重：{}".format(best))
    print("对比评估：python tools/eval_pose.py --video 素材视频.mp4 "
          "--model yolov8n-pose.pt --model {}".format(best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
