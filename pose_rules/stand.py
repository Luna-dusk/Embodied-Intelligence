# -*- coding: utf-8 -*-
"""站立（stand）动作规则引擎。

属于「状态提醒」型（:class:`NotifyRuleEngine`）：双腿接近伸直即视为站立，
状态出现时报一次，同一段持续站立只报一次，两次报事件至少间隔
``dedup_sec`` 秒（默认 5 秒），不会刷屏。
"""

from .base import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    SIDE_CN,
    NotifyRuleEngine,
    joint_angle,
)
from .registry import register


@register
class StandRuleEngine(NotifyRuleEngine):
    """站立判定：某条腿膝盖角 > up_angle（默认 160°）即认为站直。"""

    name = "stand"
    display_name = "站立"
    joints = (
        ("left", LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        ("right", RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    )
    joint_colors = {
        "left": (255, 0, 0),      # 左腿：蓝
        "right": (0, 128, 255),   # 右腿：橙
    }
    count_label = "Stands"
    angle_label = "Knee Angle"
    side_label = "Leg"
    state_rest = "bent"
    state_active = "standing"
    default_up_angle = 160
    default_dedup_sec = 5.0

    def detect(self, keypoints):
        """膝盖接近伸直就算站立，返回置信度更高的一侧。"""
        best = None  # (name, angle, conf)
        for name, a_i, b_i, c_i in self.joints:
            ang, conf = joint_angle(keypoints, a_i, b_i, c_i, self.conf_thres)
            if ang is not None and ang > self.up_angle and (best is None or conf > best[2]):
                best = (name, ang, conf)
        if best is None:
            return None, None
        return best[0], best[1]

    def rule_based_feedback(self, event):
        return "已站直保持{}腿，准备开始下一组。".format(SIDE_CN.get(event["side"], ""))

    def build_prompt(self, event):
        return (
            "你是健身教练。学员现在处于站立姿态（{side}腿膝盖约 {ang:.0f} 度）。"
            "请用中文给一句不超过 15 字的提醒，只输出这句话，不要引号。"
        ).format(side=SIDE_CN.get(event["side"], ""), ang=event["min_angle"])
