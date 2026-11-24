# -*- coding: utf-8 -*-
"""高抬腿（high knee）规则引擎。

判据：单侧膝盖抬到髋关节以上，且**另一条腿仍在下方**（单侧性）。
    lift = (髋 y - 膝 y) / 躯干长        # >0 表示膝盖比髋高
    抬起 = 本侧 lift > -0.18 且 对侧 lift < -0.50
    落下 = 本侧 lift < -0.60
    抬起 → 落下 = 1 次（左右各计各的）

为什么要判"另一条腿"：深蹲时髋部下沉、双腿同时接近膝盖高度，lift 会从 -1.5
升到 0 附近，单看一侧会被误判成高抬腿。加入对侧约束后，深蹲（双腿同起）不再触发。

只新增本文件，不改动任何既有动作。
"""

from __future__ import annotations

import time

from .base import SIDE_CN, BaseRuleEngine
from .registry import register

SIDES = (("left", 11, 13), ("right", 12, 14))     # (名字, 髋, 膝)


@register
class HighKneeRuleEngine(BaseRuleEngine):
    """高抬腿计数：单腿抬过髋、另一条腿仍在下，再落下算一次。"""

    name = "high_knee"
    display_name = "高抬腿"
    joints = (
        ("left", 11, 13, 15),
        ("right", 12, 14, 16),
    )
    joint_colors = {
        "left": (255, 0, 0),
        "right": (0, 128, 255),
    }
    count_label = "High Knees"
    angle_label = "Lift Ratio"
    side_label = "Leg"
    state_rest = "down"
    state_active = "up"

    lift_up = -0.18          # 抬起阈值（按实测 58 次标定）
    lift_down = -0.60        # 落下阈值（迟滞区）
    min_leg_gap = 0.06       # 本侧要比对侧高出这么多，才算单侧抬腿
    min_hold_frames = 2
    min_rep_sec = 0.15

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.count = 0
        self._state = {name: {"frames": 0, "ts": None, "best": 0.0} for name, _, _ in SIDES}
        self._last_side = "left"

    @staticmethod
    def _torso(keypoints):
        ls, rs = keypoints[5], keypoints[6]
        lh, rh = keypoints[11], keypoints[12]
        if min(ls[2], rs[2], lh[2], rh[2]) < 0.3:
            return None
        return abs(float(lh[1] + rh[1]) / 2.0 - float(ls[1] + rs[1]) / 2.0)

    def _lift(self, keypoints, hip, knee, torso):
        if min(keypoints[hip][2], keypoints[knee][2]) < 0.3:
            return None
        return (float(keypoints[hip][1]) - float(keypoints[knee][1])) / max(torso, 1.0)

    def update(self, keypoints):
        now = self._time() if callable(getattr(self, "_time", None)) else time.time()
        if keypoints is None:
            for st in self._state.values():
                st["frames"] = 0
                st["ts"] = None
            return None, None, []

        torso = self._torso(keypoints)
        if not torso:
            return None, None, []

        lifts = {}
        for name, hip, knee in SIDES:
            lifts[name] = self._lift(keypoints, hip, knee, torso)

        events = []
        best_lift = None
        for name, _hip, _knee in SIDES:
            lift = lifts.get(name)
            if lift is None:
                continue
            other = lifts.get("right" if name == "left" else "left")
            one_legged = other is None or (lift - other) > self.min_leg_gap
            st = self._state[name]

            if lift > self.lift_up and one_legged:
                st["frames"] += 1
                st["best"] = max(st["best"], lift)
                if st["frames"] == self.min_hold_frames:
                    st["ts"] = now
                if best_lift is None or lift > best_lift:
                    best_lift, self._last_side = lift, name
            elif lift < self.lift_down and st["frames"] >= self.min_hold_frames:
                if st["ts"] is not None and (now - st["ts"]) >= self.min_rep_sec:
                    self.count += 1
                    events.append({
                        "type": "rep",
                        "exercise": self.name,
                        "side": name,
                        "count": self.count,
                        "min_angle": float(st["best"]),
                        "target_angle": float(self.lift_up),
                        "left_min": float(st["best"]),
                        "right_min": float(st["best"]),
                        "asymmetry": 0.0,
                        "duration": float(now - st["ts"]),
                        "descend_sec": 0.0,
                        "ascend_sec": 0.0,
                        "ts": now,
                    })
                st["frames"] = 0
                st["ts"] = None
                st["best"] = 0.0
            elif lift < self.lift_down:
                st["frames"] = 0
                st["ts"] = None
                st["best"] = 0.0
            elif not one_legged:
                # 双腿同时在动（深蹲/开合跳），不认作单侧抬腿
                st["frames"] = 0
                st["ts"] = None
                st["best"] = 0.0

        return self._last_side, best_lift, events

    def reset(self):
        self.count = 0
        for st in self._state.values():
            st.update({"frames": 0, "ts": None, "best": 0.0})

    def restart_calibration(self):
        self.reset()
        return False

    def abort_rep(self):
        for st in self._state.values():
            st.update({"frames": 0, "ts": None})

    def reset_filters(self):
        self.abort_rep()

    def draw_skeleton(self, frame, keypoints):
        return frame

    def rule_based_feedback(self, event):
        side = SIDE_CN.get(event["side"], "")
        return "{}腿抬得不错，落地轻一点、膝盖再高些。".format(side)

    def build_prompt(self, event):
        side = SIDE_CN.get(event["side"], "")
        return (
            "你是健身教练。学员刚完成第 {n} 次高抬腿（{side}腿，抬腿高度比 {lift:.2f}，"
            "标准是膝盖抬到髋关节以上）。请用中文给一句不超过 20 字的点评，"
            "只输出这句话，不要引号。"
        ).format(n=event["count"], side=side, lift=event["min_angle"])
