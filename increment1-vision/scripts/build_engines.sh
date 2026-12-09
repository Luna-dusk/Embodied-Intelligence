#!/usr/bin/env bash
# 在 Jetson 上用 TensorRT 自带的 trtexec 把 ONNX 建成 FP16 引擎。
#
# 用法（在 increment1-vision 目录下）：
#   bash scripts/build_engines.sh          # 检测器 + 识别模型都建
#   bash scripts/build_engines.sh det      # 只建检测器
#   bash scripts/build_engines.sh rec      # 只建识别模型
#
# 注意：检测器的 H/W 是动态的，必须用 --shapes 固定成 640x640，
#       否则 trtexec 会建成 1x1 的废引擎（输出只有 2 个锚点）。
set -euo pipefail

MODELS=${MODELS:-models}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
WHICH=${1:-all}

build_det() {
  local onnx="$MODELS/det_500m.onnx" engine="$MODELS/det_500m.engine"
  [ -f "$onnx" ] || { echo "找不到 $onnx（先在本机运行 scripts/fetch_models.sh 再拷过来）" >&2; return 1; }
  echo "=== 检测器 $onnx -> $engine（1x3x640x640，FP16）==="
  "$TRTEXEC" --onnx="$onnx" --fp16 --workspace=1024 \
    --shapes=input.1:1x3x640x640 \
    --saveEngine="$engine"
}

build_rec() {
  local onnx="$MODELS/w600k_mbf.onnx" engine="$MODELS/w600k_mbf.engine"
  [ -f "$onnx" ] || { echo "找不到 $onnx（先在本机运行 scripts/fetch_models.sh 再拷过来）" >&2; return 1; }
  echo "=== 识别模型 $onnx -> $engine（1x3x112x112，FP16）==="
  "$TRTEXEC" --onnx="$onnx" --fp16 --workspace=1024 \
    --shapes=input.1:1x3x112x112 \
    --saveEngine="$engine"
}

case "$WHICH" in
  all) build_det && build_rec ;;
  det) build_det ;;
  rec) build_rec ;;
  *) echo "用法：bash scripts/build_engines.sh [all|det|rec]" >&2; exit 2 ;;
esac

echo "完成。引擎在 $MODELS/："
ls -la "$MODELS"/*.engine 2>/dev/null || true
