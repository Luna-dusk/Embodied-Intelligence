#!/usr/bin/env bash
# 在本机（能访问 GitHub 或镜像的机器）下载 InsightFace buffalo_sc 模型包。
#
# 用法（在 increment1-vision 目录下）：
#   bash scripts/fetch_models.sh
#   URL=https://hf-mirror.com/... bash scripts/fetch_models.sh   # 换源
#
# 板子直连不了 GitHub；下载后把 models/*.onnx 拷到板子上，再用 build_engines.sh。
# 许可：InsightFace 预训练模型仅限非商业研究用途，见方案文档第 9 节。
set -euo pipefail

MODELS=${MODELS:-models}
URL=${URL:-https://ghproxy.net/https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip}
ZIP="$MODELS/buffalo_sc.zip"

mkdir -p "$MODELS"
echo "下载 $URL"
# ghproxy 有时会掐断大文件，重试两次
curl -L --retry 2 --connect-timeout 15 --max-time 900 -o "$ZIP" "$URL" \
  -w 'HTTP %{http_code}  %{size_download} bytes  %{time_total}s\n'

echo "解压到 $MODELS/"
unzip -o "$ZIP" -d "$MODELS"
rm -f "$ZIP"

echo "校验 SHA-256"
(
  cd "$MODELS"
  printf '%s  %s\n' \
    "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a" "det_500m.onnx" \
    "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f" "w600k_mbf.onnx" \
    | sha256sum -c -
)

echo
echo "完成。下一步："
echo "  PC：  PYTHONPATH=src python -m vision_face --source 0 --show"
echo "  板子：先拷贝 models/*.onnx，再 bash scripts/build_engines.sh"
