# -*- coding: utf-8 -*-
"""开合跳（jumping jack）规则引擎。

判据（阈值来自实测素材视频（开合跳1））：
    spread   = 两踝水平间距 / 两肩水平间距    并拢 p25=0.59，张开 p95=1.98
    wrist_up = min(肩 y) − min(腕 y)          手举过头顶时 ~152px，垂下时 ~−138

    张开 = spread > 1.50 且 wrist_up > 60
    并拢 = spread < 0.90 或 wrist_up < 0
    张开 → 并拢 = 1 次

退化保护：肩宽 < 0.08 × 躯干长 时该帧无效（手臂遮挡会让肩宽趋零、比值爆掉，
实测视频里能冲到 10 以上）。

只新增本文件，不改动任何既有动作。
"""

from __future__ import annotations

import time

from .base import BaseRuleEngine
from .registry import register


@register
class JumpingJackRuleEngine(BaseRuleEngine):
    """开合跳计数：手臂举过头顶 + 双腿分开，收拢回来算一次。"""

    name = "jumping_jack"
    display_name = "开合跳"
    joints = (
        ("left", 5, 13, 15),      # 肩-髋-踝（只用于 min_kp 估算与骨架绘制）
        ("right", 6, 14, 16),
    )
    joint_colors = {
        "left": (255, 0, 0),
        "right": (0, 128, 255),
    }
    count_label = "Jumping Jacks"
    angle_label = "Open Ratio"
    side_label = "Side"
    state_rest = "closed"
    state_active = "open"

    # 张开 / 并拢阈值（迟滞区 0.90 ~ 1.50，避免单帧抖动反复触发）
    open_ratio = 1.50
    closed_ratio = 0.90
    open_wrist_up = 60.0
    open_hold_frames = 3          # 张开状态至少持续帧数
    min_rep_sec = 0.30

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.count = 0
        self._open_frames = 0
        self._open_ts = None
        self._last_ratio = None
        self._last_side = "both"

    # ---------------- 度量 ----------------
    @staticmethod
    def _spread(keypoints):
        """返回 (spread, wrist_up) 或 (None, None)。"""
        ls, rs = keypoints[5], keypoints[6]
        la, ra = keypoints[15], keypoints[16]
        lw, rw = keypoints[9], keypoints[10]
        if min(ls[2], rs[2], la[2], ra[2], lw[2], rw[2]) < 0.3:
            return None, None
        shoulder_w = abs(float(ls[0]) - float(rs[0]))
        # 躯干长（肩中点 → 髋中点）作为退化保护尺度
        torso = abs(float(keypoints[11][1] + keypoints[12][1]) / 2.0
                    - float(ls[1] + rs[1]) / 2.0)
        if shoulder_w < 0.08 * max(torso, 1.0):
            return None, None
        spread = abs(float(la[0]) - float(ra[0])) / shoulder_w
        wrist_up = min(float(ls[1]), float(rs[1])) - min(float(lw[1]), float(rw[1]))
        return spread, wrist_up

    # ---------------- 主循环接口 ----------------
    def update(self, keypoints):
        now = self._time() if callable(getattr(self, "_time", None)) else time.time()
        if keypoints is None:
            self._open_frames = 0
            return None, None, []

        spread, wrist_up = self._spread(keypoints)
        if spread is None:
            self._open_frames = 0
            return None, None, []

        self._last_ratio = spread
        events = []
        is_open = spread > self.open_ratio and wrist_up > self.open_wrist_up
        is_closed = spread < self.closed_ratio or wrist_up < 0.0

        if is_open:
            self._open_frames += 1
            if self._open_frames == self.open_hold_frames:
                self._open_ts = now
        elif is_closed and self._open_frames >= self.open_hold_frames:
            if self._open_ts is not None and (now - self._open_ts) >= self.min_rep_sec:
                self.count += 1
                events.append(self._make_event(now, spread))
            self._open_frames = 0
            self._open_ts = None
        elif is_closed:
            self._open_frames = 0
            self._open_ts = None

        return self._last_side, spread, events

    def _make_event(self, now, spread):
        """事件字段与既有引擎保持一致，避免 CSV / 语音 / LLM 缺字段。"""
        return {
            "type": "rep",
            "exercise": self.name,
            "side": self._last_side,
            "count": self.count,
            "min_angle": float(spread),      # 复用 min_angle 承载"张开度"
            "target_angle": float(self.open_ratio),
            "left_min": float(spread),
            "right_min": float(spread),
            "asymmetry": 0.0,
            "duration": 0.0,
            "descend_sec": 0.0,
            "ascend_sec": 0.0,
            "ts": now,
        }

    # 让主程序的"重置计数 / 重新校准 / 作废动作"照常可用
    def reset(self):
        self.count = 0
        self._open_frames = 0
        self._open_ts = None

    def restart_calibration(self):
        self.reset()
        return False

    def abort_rep(self):
        self._open_frames = 0
        self._open_ts = None

    def reset_filters(self):
        self._open_frames = 0
        self._open_ts = None

    # 骨架：开合跳没有主侧，画两侧即可
    def draw_skeleton(self, frame, keypoints):
        return frame

    # ---------------- 点评 ----------------
    def rule_based_feedback(self, event):
        return "开合跳第 {} 次，手臂再举高一点、落地轻一些。".format(event["count"])

    def build_prompt(self, event):
        return (
            "你是健身教练。学员刚完成第 {n} 次开合跳（张开度 {ratio:.2f}，"
            "标准是张开度 1.5 以上且双手举过头顶）。请用中文给一句不超过 20 字的点评，"
            "只输出这句话，不要引号。"
        ).format(n=event["count"], ratio=event["min_angle"])
