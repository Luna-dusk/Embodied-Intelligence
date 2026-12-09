#!/usr/bin/env bash
# 在 Jetson 上用 TensorRT 自带的 trtexec 把 ONNX 构建成 FP16 引擎。
#
# 用法（在仓库根目录）：
#   bash scripts/build_engine.sh models/yolov8n-pose.onnx models/yolov8n-pose.engine
#
# 前提：ONNX 由 PC 上的 scripts/export_onnx.py 导出（静态 640×640 输入），
#       并已拷贝到 models/ 目录。
set -euo pipefail

ONNX=${1:-models/yolov8n-pose.onnx}
ENGINE=${2:-models/yolov8n-pose.engine}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}

if [ ! -f "$ONNX" ]; then
  echo "找不到 ONNX：$ONNX" >&2
  exit 1
fi
mkdir -p "$(dirname "$ENGINE")"

"$TRTEXEC" \
  --onnx="$ONNX" \
  --fp16 \
  --workspace=1024 \
  --saveEngine="$ENGINE"

echo "引擎已生成：$ENGINE"
