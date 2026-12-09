#!/usr/bin/env bash
# 长稳测试：跑一段时间，同时每 60 秒记一次进程 RSS。
#
# 用法（在 increment1-vision 目录下）：
#   bash scripts/stability_run.sh 1800 http://127.0.0.1:8080/stream.mjpg
#   bash scripts/stability_run.sh 1800 /dev/video0 --backend tensorrt
#
# 输出：logs/stability_<时间>.log（程序输出）、logs/stability_<时间>_rss.log（内存）
set -euo pipefail

DURATION=${1:-1800}
SOURCE=${2:-/dev/video0}
shift 2 || true
if [ -z "${PY:-}" ]; then
  # 板上用 venv 的解释器（系统 python3 没有 pycuda / tensorrt 绑定）
  if [ -x "$HOME/embodied-ai/venv/bin/python" ]; then
    PY="$HOME/embodied-ai/venv/bin/python"
  else
    PY=python3
  fi
fi
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/stability_${STAMP}.log"
RSS="logs/stability_${STAMP}_rss.log"

echo "运行 ${DURATION} 秒，源 ${SOURCE}，日志 ${LOG}，内存 ${RSS}"
PYTHONUNBUFFERED=1 PYTHONPATH=src "$PY" -m vision_face \
  --source "$SOURCE" --duration "$DURATION" --no-show --print-every 300 "$@" \
  > "$LOG" 2>&1 &
PID=$!

while kill -0 "$PID" 2>/dev/null; do
  if [ -r "/proc/$PID/status" ]; then
    # 板子上的 awk 是 mawk，没有 strftime，时间戳用 date 生成
    RSS_KB=$(awk '/VmRSS/ {print $2}' "/proc/$PID/status" 2>/dev/null || true)
    echo "$(date '+%Y-%m-%d %H:%M:%S') ${RSS_KB:-0} kB" >> "$RSS"
  fi
  sleep 60
done

wait "$PID" || true
echo "结束。最后 3 行输出："
tail -3 "$LOG"
echo "内存记录（首/末）："
head -1 "$RSS" 2>/dev/null || true
tail -1 "$RSS" 2>/dev/null || true
