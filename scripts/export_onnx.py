# -*- coding: utf-8 -*-
"""把 YOLOv8-Pose 权重导出成 ONNX（给 Jetson 的 TensorRT 用）。

用法（在 PC 上，需要 ultralytics）：

    python scripts/export_onnx.py --model yolov8n-pose.pt --imgsz 640 --opset 12

注意：TensorRT 8.2（JetPack 4.6）解析不了 opset 20，必须用 opset 12。
导出后把 models/yolov8n-pose.onnx 拷到板子上，再跑 scripts/build_engine.sh。
"""

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="导出 YOLOv8-Pose ONNX")
    parser.add_argument("--model", default="yolov8n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12,
                        help="TensorRT 8.2 请用 12")
    parser.add_argument("--output", default="models/yolov8n-pose.onnx")
    args = parser.parse_args(argv)

    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, args.model) if not os.path.isabs(args.model) else args.model)
    exported = model.export(format="onnx", imgsz=args.imgsz,
                            opset=args.opset, simplify=True)

    output = os.path.join(ROOT, args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    if os.path.abspath(exported) != os.path.abspath(output):
        shutil.move(exported, output)
    print("ONNX 已生成：{}（{:.1f} MB，opset {}）".format(
        output, os.path.getsize(output) / 1e6, args.opset))
    print("下一步：把文件拷到板子，运行 bash scripts/build_engine.sh {}".format(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
