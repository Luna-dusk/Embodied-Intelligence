# -*- coding: utf-8 -*-
"""LLM 点评：OpenAI 兼容接口、流式输出、会话记忆与冷却。

没有配置 API Key 或调用失败时，主程序会退回内置规则点评。
"""

import collections
import json
import queue
import time


# ====================== LLM 反馈 ======================
def _new_http_session():
    """建一个可复用的 HTTP 连接池；requests 缺失时返回 None（走规则点评）。"""
    try:
        import requests
        return requests.Session()
    except Exception:
        return None


# 会话记忆：最近 6 轮（12 条消息）。模块级状态，调用方无需改动。
_LLM_HISTORY = collections.deque(maxlen=12)

# 跨会话上下文：由主程序在启动时挂上来，每次请求实时取摘要。
_LLM_STATS = None


def reset_history():
    """清空会话记忆（同一进程再次运行 main() 时用）。"""
    _LLM_HISTORY.clear()


def set_llm_stats(stats):
    """把会话统计挂到 LLM 上，让它知道"今天已经做了多少"。"""
    global _LLM_STATS
    _LLM_STATS = stats


SYSTEM_PROMPT = (
    "你是用户的 AI 私人教练。根据动作事件给出不超过 40 字的鼓励或纠正建议，"
    "语气自然、口语化，不要罗列要点，不要重复上一句。"
)


def event_to_line(event):
    """把事件压成一行，供会话记忆使用（比完整 prompt 省 token）。"""
    return "{}：第{}次，最低{}°，用时{:.1f}s".format(
        event.get("exercise", "动作"), event.get("count", 0),
        event.get("min_angle", 0.0), float(event.get("duration") or 0.0))


def call_llm(event, engine, llm_cfg, api_key, session=None, stream=False):
    """调用 OpenAI 兼容的 chat/completions 接口。

    返回 ``(点评文本, 是否真正调通了 LLM)``：
    返回 False 时调用方不该吃掉整个冷却期，否则一次网络抖动会让教练沉默十几秒。
    """
    if not api_key:
        return engine.rule_based_feedback(event), True   # 规则模式，冷却照常生效

    prompt = engine.build_prompt(event)
    # 会话记忆：带上最近几轮的「事件 + 点评」，让教练能说"刚才那次比这次深"，
    # 而不是每句都从零开始（路线 D53 的要求）。maxlen 控制上下文长度与成本。
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # 跨会话上下文：让教练知道今天累计做了什么，能说"比昨天多"这种话。
    if _LLM_STATS is not None:
        try:
            _today = _LLM_STATS.summary()
        except Exception:
            _today = ""
        if _today:
            messages.append({"role": "system", "content": _today})

    messages.extend(list(_LLM_HISTORY))
    messages.append({"role": "user", "content": prompt})

    try:
        import requests  # 延迟导入，避免无请求库时整个脚本 import 失败
        url = str(llm_cfg["base_url"]).rstrip("/") + "/chat/completions"
        payload = {
            "model": llm_cfg["model"],
            "messages": messages,
            "temperature": float(llm_cfg.get("temperature", 0.7)),
            "max_tokens": int(llm_cfg.get("max_tokens", 60)),
        }
        headers = {
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        }
        timeout = float(llm_cfg.get("timeout_sec", 15))
        poster = session.post if session is not None else requests.post

        started = time.perf_counter()
        if stream:
            # 流式：SSE 逐块解析，边收边拼。首字延迟决定了"教练反应快不快"，
            # 总耗时决定了冷却期会不会被撑满，两者都记下来便于调优。
            payload["stream"] = True
            resp = poster(url, headers=headers, json=payload, timeout=timeout, stream=True)
            resp.raise_for_status()
            first_at, chunks = None, []
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    delta = json.loads(chunk)["choices"][0]["delta"].get("content") or ""
                except Exception:
                    continue
                if delta and first_at is None:
                    first_at = time.perf_counter()
                chunks.append(delta)
            text = "".join(chunks)
            if first_at is not None:
                print("[LLM] 首字 {:.2f}s，总计 {:.2f}s".format(
                    first_at - started, time.perf_counter() - started))
        else:
            resp = poster(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "").strip()

        text = " ".join(text.split())
        if not text:
            return engine.rule_based_feedback(event), False
        text = text[:40]              # 硬截断，避免长句画出屏幕

        # 记入会话记忆（只留简短版，控制 token）
        _LLM_HISTORY.append({"role": "user", "content": event_to_line(event)})
        _LLM_HISTORY.append({"role": "assistant", "content": text})
        return text, True
    except Exception as exc:
        print("[LLM] 调用失败（{}），使用规则点评。".format(exc))
        return engine.rule_based_feedback(event), False


def event_is_stale(event, now, stale_sec=2.5):
    """事件是否已过期（压队列太久，别再放马后炮）。

    视频文件模式下引擎时钟被换成「视频时间」（秒），事件里的 ts 不是 Unix 时间戳，
    拿它和 time.time() 相减会得到几十亿秒，把每条事件都判成过期、点评全被丢掉。所以：
    * 优先用主循环写入的 wall_ts（墙上时间）；
    * 只有 ts 且它看起来像 Unix 时间戳时才用它判断；
    * 视频时间基准的 ts 判断不了新旧，按「不过期」处理。
    """
    ts = float(event.get("wall_ts") or 0.0)
    if not ts:
        ts = float(event.get("ts") or 0.0)
        if ts < 1e9:            # 1970 年以来的秒数远大于 1e9；更小的只可能是视频时间
            return False
    return (now - ts) > stale_sec


def llm_worker(event_q, feedback_q, engines, llm_cfg, api_key, cooldown, stop_event,
               retry_delay=2.0, stale_sec=2.5):
    """LLM 工作线程：取事件 -> 冷却/过期判断 -> 调 LLM -> 反馈文字入队。

    engines 是 {动作名: 引擎} 字典；事件自带 exercise 字段，据此找到对应引擎，
    因此多个动作共用一个反馈线程也不会串味。

    三处细节：
    * 冷却期内的事件直接丢弃，避免每做一次动作就叨叨一句；
    * 事件已经过期（压队列太久）就跳过，避免“人已经站起来了才点评上一个蹲”；
    * 调用失败只等 retry_delay 就允许重试，而不是白等一个完整冷却期。
    """
    session = _new_http_session()
    tag = "[LLM]" if api_key else "[规则]"     # 没配 Key 时说的是规则点评，别再印成 [LLM] 误导
    last_feedback_ts = {}          # {动作名: 上次真正出反馈的时间}；各动作冷却互不挤占
    while not stop_event.is_set():
        try:
            event = event_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if event is None:            # 停止哨兵
            break

        engine = engines.get(event.get("exercise"))
        if engine is None:           # 未知动作（理论上不会发生），忽略
            continue

        now = time.time()
        last_ts = last_feedback_ts.get(engine.name, 0.0)
        if now - last_ts < cooldown:               # 该动作冷却中，跳过这次事件
            continue
        if event_is_stale(event, now, stale_sec):
            continue                               # 事件已过期，别再放马后炮

        text, ok = call_llm(event, engine, llm_cfg, api_key, session,
                             stream=bool(llm_cfg.get("stream", False)))
        if text:
            feedback_q.put({"text": text, "ts": time.time()})
            if event.get("type") == "warning":
                print("{} {} 告警({}) -> {}".format(
                    tag, engine.display_name, event.get("reason"), text))
            else:
                print("{} {} 第{}次 ({}侧, min={:.0f}°) -> {}".format(
                    tag, engine.display_name, event["count"],
                    SIDE_CN.get(event["side"], ""), event["min_angle"], text))
        if ok:
            last_feedback_ts[engine.name] = time.time()
        else:
            # 失败：只等 retry_delay 就允许重试
            last_feedback_ts[engine.name] = time.time() - max(0.0, cooldown - retry_delay)


