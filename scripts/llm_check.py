# -*- coding: utf-8 -*-
"""LLM 连通性自检：发真实请求，验证 Key / 地址 / 模型 / 流式 / 会话记忆。

用法：
    # 云端（DeepSeek / 通义 / Kimi 等 OpenAI 兼容服务）
    set LLM_API_KEY=sk-xxxx
    python tools\\llm_check.py --repeat 2 --stream

    # 本地 Ollama（先跑 ollama run qwen2.5:3b）
    python tools\\llm_check.py --base-url http://localhost:11434/v1 \\
        --model qwen2.5:3b --key ollama --stream

退出码 0 表示调用成功；常见失败会直接给出原因（401 / 超时 / 地址不通）。
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pose_squat_coach.config import load_config
from pose_squat_coach.rules import create_engine
from pose_squat_coach.app import call_llm

SAMPLE = {"exercise": "squat", "side": "left", "count": 7, "min_angle": 78.0,
          "target_angle": 76.0, "duration": 1.6, "descend_sec": 0.7,
          "ascend_sec": 0.9, "left_min": 78.0, "right_min": 80.0, "asymmetry": 2.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description="LLM 连通性自检")
    parser.add_argument("--base-url", default=None, help="默认取 config.yaml")
    parser.add_argument("--model", default=None, help="默认取 config.yaml")
    parser.add_argument("--key", default=None, help="默认读环境变量 LLM_API_KEY")
    parser.add_argument("--repeat", type=int, default=1, help="连发几次，>1 可验证会话记忆")
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config()
    llm_cfg = dict(cfg.get("llm") or {})
    if args.base_url:
        llm_cfg["base_url"] = args.base_url
    if args.model:
        llm_cfg["model"] = args.model
    key = args.key or os.getenv("LLM_API_KEY") or ""
    if not key:
        print("未提供 API Key（--key 或环境变量 LLM_API_KEY）。")
        print("规则点评仍可用；要跑通 LLM 必须先配 Key 或本地 Ollama。")
        return 2

    print("地址：{}  模型：{}  流式：{}".format(
        llm_cfg.get("base_url"), llm_cfg.get("model"), args.stream))
    engine = create_engine("squat", cfg)
    ok_count = 0
    for i in range(max(1, args.repeat)):
        event = dict(SAMPLE, count=SAMPLE["count"] + i,
                     min_angle=SAMPLE["min_angle"] - i * 2)
        started = time.perf_counter()
        text, ok = call_llm(event, engine, llm_cfg, key, stream=args.stream)
        spent = time.perf_counter() - started
        ok_count += 1 if ok else 0
        print("[{}] ok={} {:.2f}s -> {}".format(i + 1, ok, spent, text))

    print("\n成功 {}/{}".format(ok_count, args.repeat))
    if ok_count == 0:
        print("排查顺序：1) Key 是否有效 2) base_url 是否以 /v1 结尾 "
              "3) 模型名是否正确 4) 是否需要代理")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
