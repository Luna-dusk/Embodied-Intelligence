# -*- coding: utf-8 -*-
"""pose_squat.py 改动前原版备份（2026-10-16 版，337 行）。

本次调试改动前的原始文件内容，仅作回退/对照用，不参与运行。
新版请用 pose_squat.py。
"""

import os
import queue
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO

from config import get_llm_api_key, load_config
from pose_rules import SIDE_CN, create_engine

# 两个队列 + 一个停止信号：主线程 与 LLM 线程 的桥梁
event_queue = queue.Queue()       # 主线程 -> LLM 线程：事件（每完成一次动作一条）
feedback_queue = queue.Queue()    # LLM 线程 -> 主线程：反馈文字
STOP = threading.Event()


# ====================== 动作模式（全局开关）======================
# 想切换“算哪个部位”，改这一行即可（不用动 config.yaml）：
#   "legs"       只算腿   -> 深蹲 + 站立
#   "arms"       只算手臂 -> 哑铃弯举 + 举手
#   "squat"      只算腿   -> 深蹲
#   "curl"       只算手臂 -> 哑铃弯举
#   "stand"      只算腿   -> 站立
#   "hand_raise" 只算手臂 -> 举手
#   "all"        腿 + 手臂 -> 深蹲 + 站立 + 哑铃弯举 + 举手
#   "auto"       用 config.yaml 里的 active_exercises（默认）
ACTION_MODE = "auto"

# ACTION_MODE -> 要启用的动作名列表（引擎名即 pose_rules/registry.py 里的注册名）
ACTION_MODE_PRESETS = {
    "legs": ["squat", "stand"],
    "arms": ["curl", "hand_raise"],
    "squat": ["squat"],
    "curl": ["curl"],
    "stand": ["stand"],
    "hand_raise": ["hand_raise"],
    "all": ["squat", "stand", "curl", "hand_raise"],
    "auto": None,                 # None -> 交给 config.yaml 的 active_exercises
}


def resolve_active_exercises(cfg, mode=None):
    """把 ACTION_MODE 解析成“要启用哪些动作”的名字列表。

    mode=None 时用全局 ACTION_MODE；"auto" / 未配置 / 未知值 -> 回退到
    config.yaml 的 active_exercises，再兜底 ["squat"]。
    """
    mode = ACTION_MODE if mode is None else mode
    names = ACTION_MODE_PRESETS.get(mode)
    if not names:
        if mode not in ACTION_MODE_PRESETS:
            print("[Warn] 未知 ACTION_MODE={!r}，回退到 config.yaml 的 active_exercises。".format(mode))
        names = cfg.get("active_exercises") or ["squat"]
    return list(names)


# ====================== LLM 反馈 ======================
def call_llm(event, engine, llm_cfg, api_key):
    """调用 OpenAI 兼容的 chat/completions 接口，返回一句中文点评。

    没配 API key 或请求异常时，退回该动作的规则兜底点评。
    """
    if not api_key:
        return engine.rule_based_feedback(event)

    prompt = engine.build_prompt(event)
    try:
        import requests  # 延迟导入，避免无请求库时整个脚本 import 失败
        resp = requests.post(
            str(llm_cfg["base_url"]).rstrip("/") + "/chat/completions",
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": llm_cfg["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": float(llm_cfg.get("temperature", 0.7)),
                "max_tokens": int(llm_cfg.get("max_tokens", 60)),
            },
            timeout=float(llm_cfg.get("timeout_sec", 15)),
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return text or engine.rule_based_feedback(event)
    except Exception as exc:  # noqa: BLE001 网络 / 解析异常统统兜底
        print("[LLM] 调用失败（{}），使用规则点评。".format(exc))
        return engine.rule_based_feedback(event)


def llm_worker(event_q, feedback_q, engines, llm_cfg, api_key, cooldown, stop_event):
    """LLM 工作线程：取事件 -> 冷却判断 -> 调 LLM -> 反馈文字入队。

    engines 是 {动作名: 引擎} 字典；事件自带 exercise 字段，据此找到对应引擎，
    因此多个动作共用一个反馈线程也不会串味。
    冷却期内的事件直接丢弃，避免每做一次动作就叨叨一句。
    """
    last_feedback_ts = 0.0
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
        if now - last_feedback_ts < cooldown:
            continue                 # 冷却中，跳过这次事件

        text = call_llm(event, engine, llm_cfg, api_key)
        last_feedback_ts = time.time()
        if text:
            feedback_q.put({"text": text, "ts": last_feedback_ts})
            print("[LLM] {} 第{}次 ({}侧, min={:.0f}°) -> {}".format(
                engine.display_name, event["count"],
                SIDE_CN.get(event["side"], ""), event["min_angle"], text))


# ====================== 中文文字绘制 ======================
_CN_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",     # 微软雅黑
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",   # 黑体
    "C:/Windows/Fonts/simsun.ttc",   # 宋体
]
_font_cache = {}


def _get_cn_font(size):
    """加载系统中文字体，找不到就返回 None（之后退回 cv2.putText 英文）。"""
    if size in _font_cache:
        return _font_cache[size]
    font = None
    try:
        from PIL import ImageFont
        for path in _CN_FONT_CANDIDATES:
            if os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001 Pillow 没装
        font = None
    _font_cache[size] = font
    return font


def draw_cn_text(frame, text, org=(20, 165), size=28, color=(0, 255, 255)):
    """在画面上画中文（用 PIL），字体缺失时退回 cv2.putText 画英文/ASCII。

    注意 color 是 RGB；返回新的 frame。
    """
    font = _get_cn_font(size)
    if font is None:
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return frame
    try:
        from PIL import Image, ImageDraw
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        try:
            bbox = draw.textbbox(org, text, font=font)
        except Exception:  # noqa: BLE001 老版本 Pillow
            w, h = draw.textsize(text, font=font)
            bbox = (org[0], org[1], org[0] + w, org[1] + h)
        pad = 6
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=(0, 0, 0),
        )
        draw.text(org, text, font=font, fill=color)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return frame


# ====================== 主程序 ======================
def main():
    # 0. 读配置（阈值 / 模型路径 / LLM 参数来自 config.yaml；API Key 走环境变量）
    cfg = load_config()
    model_path = cfg["model"]["path"]
    llm_cfg = cfg["llm"]
    api_key = get_llm_api_key()
    cooldown = float(cfg["feedback"]["cooldown_sec"])
    show_sec = float(cfg["feedback"]["show_sec"])

    # 1. 加载姿态估计模型
    model = YOLO(model_path)

    # 2. 打开默认摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头！请检查摄像头是否被占用，或把索引改成 1 / 2 再试。")
        return

    # 3. 创建规则引擎（多动作并行；启用哪些由 ACTION_MODE 决定，
    #    "auto" 时读 config.yaml 的 active_exercises）
    active = resolve_active_exercises(cfg)
    engines = [create_engine(name, cfg) for name in active]
    engine_by_name = {eng.name: eng for eng in engines}
    worker = threading.Thread(
        target=llm_worker,
        args=(event_queue, feedback_queue, engine_by_name, llm_cfg, api_key, cooldown, STOP),
        daemon=True,
    )
    worker.start()

    current_feedback = None            # (文字, 过期时间戳)

    print("开始运行，按 q 退出。动作={}，LLM 冷却期 {:.0f}s。".format(
        " / ".join(eng.display_name for eng in engines), cooldown))
    if not api_key:
        print("提示：未设置 LLM_API_KEY，将使用内置规则点评。")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("读取摄像头画面失败，退出。")
            break

        # ---- YOLO 姿态推理 ----
        results = model(frame, verbose=False)
        result = results[0]

        keypoints = None
        if result.keypoints is not None and len(result.keypoints) > 0:
            keypoints = result.keypoints.data[0].cpu().numpy()  # (17, 3)

        # ---- 交给各个规则引擎：多动作并行，每个引擎吃同一帧、各算各的 ----
        for eng in engines:
            _side, _angle, events = eng.update(keypoints)
            for event in events:
                event_queue.put(event)
                if event.get("type") == "warning":
                    print("[Warn] {} 动作不标准（{}），未计数。".format(
                        event["exercise"], event.get("reason")))
                else:
                    print("[Event] 第{}次 {} side={} min_angle={:.1f}°".format(
                        event["count"], event["exercise"], event["side"], event["min_angle"]))
            # 画骨架：每个引擎只画自己的关节，互不干扰
            frame = eng.draw_skeleton(frame, keypoints)
            # 自适应校准完成时，打印一次锁定后的阈值
            if getattr(eng, "calibrate_note_pending", False):
                eng.calibrate_note_pending = False
                print("[校准] {} 自适应阈值完成：UP={:.0f}° DOWN={:.0f}°（站立角 {:.0f}° × {:.0f}%）".format(
                    eng.display_name, eng.up_angle, eng.down_angle,
                    eng.up_angle, eng.down_ratio * 100))

        # ---- 每帧检查反馈队列：有文字就更新当前屏显 ----
        try:
            while True:
                fb = feedback_queue.get_nowait()
                current_feedback = (fb["text"], time.time() + show_sec)
        except queue.Empty:
            pass

        # ---- 绘制 HUD：每个动作一行计数（英文用 cv2，中文反馈用 PIL）----
        y = 40
        for eng in engines:
            if getattr(eng, "calibrating", False):
                line = "{}: calibrating... stand still {:.0f}s".format(
                    eng.count_label, float(getattr(eng, "calibrate_sec", 3)))
            else:
                line = "{}: {}  [{}]".format(eng.count_label, eng.count, eng.state)
                if eng.joint_angle is not None:
                    line += "  {}: {:.1f}".format(eng.angle_label, eng.joint_angle)
                asym = getattr(eng, "asymmetry", None)
                if asym is not None:
                    line += "  dLR: {:.0f}".format(asym)
            cv2.putText(frame, line, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            y += 34

        if current_feedback is not None:
            text, expire_at = current_feedback
            if time.time() < expire_at:
                frame = draw_cn_text(frame, "教练: " + text, org=(20, y + 25), size=28)
            else:
                current_feedback = None

        cv2.imshow("Pose Squat Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 收尾：通知线程退出，释放资源
    STOP.set()
    event_queue.put(None)
    worker.join(timeout=2.0)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
