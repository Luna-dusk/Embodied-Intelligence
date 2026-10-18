# -*- coding: utf-8 -*-
"""举手（hand_raise）动作规则引擎。

属于「状态提醒」型（:class:`NotifyRuleEngine`）：手腕高于肩膀即视为举手，
状态出现时报一次；同一段持续举手只报一次，两次报事件至少间隔
``dedup_sec`` 秒（默认 5 秒）——即「5 秒内只报一次」。
"""

import math

from .base import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    SIDE_CN,
    NotifyRuleEngine,
    get_point,
    joint_angle,
)
from .registry import register


@register
class HandRaiseRuleEngine(NotifyRuleEngine):
    """举手判定：手腕纵坐标小于肩膀纵坐标（图像 y 越小越高）。"""

    name = "hand_raise"
    display_name = "举手"
    joints = (
        ("left", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        ("right", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    )
    joint_colors = {
        "left": (255, 0, 0),      # 左臂：蓝
        "right": (0, 128, 255),   # 右臂：橙
    }
    count_label = "Hands Raised"
    angle_label = "Arm Angle"
    side_label = "Arm"
    state_rest = "down"
    state_active = "raised"
    default_dedup_sec = 5.0
    # 手腕要高出肩膀至少「上臂长 × 该比例」（同时不低于最小像素门槛），
    # 否则只高一点点就算举手，误报很多（实测随手一比划就会触发）。
    min_margin_ratio = 0.6
    min_margin_px = 8.0

    def detect(self, keypoints):
        """哪只手臂举得够高、且肘关节可见，就取哪只，举得更高的优先。

        比“手腕只要高过肩膀”更严：
        * 肘不可见（关键点飘移）时一律不算 —— 实测会把“手放下”误判成举手；
        * 手腕要高出肩膀至少「上臂长 × min_margin_ratio」，避免做个弯举 / 抬一下手就误报。
        """
        best = None  # (name, margin, angle)
        for name, s_i, e_i, w_i in self.joints:
            shoulder, _sc = get_point(keypoints, s_i, self.conf_thres)
            wrist, _wc = get_point(keypoints, w_i, self.conf_thres)
            if shoulder is None or wrist is None:
                continue
            ang, _ = joint_angle(keypoints, s_i, e_i, w_i, self.conf_thres)
            if ang is None:                      # 肘不可信，别拿飘移的腕点硬判
                continue
            margin = shoulder[1] - wrist[1]      # >0 表示手腕在肩膀上方
            # 尺度基准取上臂（肩->肘）长度；肘不够置信时退回最小像素门槛。
            elbow, _ec = get_point(keypoints, e_i, self.conf_thres)
            ref = math.hypot(elbow[0] - shoulder[0], elbow[1] - shoulder[1]) if elbow else 0.0
            need = max(self.min_margin_px, ref * self.min_margin_ratio)
            if margin < need:                    # 只高过一点点：当作没举，避免误报
                continue
            if best is None or margin > best[1]:
                best = (name, margin, ang)
        if best is None:
            return None, None
        return best[0], best[2]

    def rule_based_feedback(self, event):
        return "检测到{}手举起。".format(SIDE_CN.get(event["side"], ""))

    def build_prompt(self, event):
        return (
            "你是健身教练。学员刚举起{side}手示意。"
            "请用中文回一句不超过 15 字的确认，只输出这句话，不要引号。"
        ).format(side=SIDE_CN.get(event["side"], ""))
