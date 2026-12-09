# -*- coding: utf-8 -*-
"""哑铃弯举（curl）动作规则引擎。

沿用手臂关节（肩-肘-腕）肘夹角做两阈值计数：
肘角 < down_angle（默认 50°）判为「弯举到位」，> up_angle（默认 150°）
判为「手臂伸直」；从到位回到伸直即记 1 次。通用状态机在 BaseRuleEngine。
"""

from .base import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    SIDE_CN,
    BaseRuleEngine,
)
from .registry import register


@register
class CurlRuleEngine(BaseRuleEngine):
    """哑铃弯举计数状态机：肘角收小到位，伸直还原记一次。"""

    name = "curl"
    display_name = "哑铃弯举"
    joints = (
        ("left", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        ("right", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    )
    joint_colors = {
        "left": (255, 0, 0),      # 左臂：蓝
        "right": (0, 128, 255),   # 右臂：橙
    }
    count_label = "Curls"
    angle_label = "Elbow Angle"
    side_label = "Arm"
    state_rest = "down"           # 手臂伸直
    state_active = "up"           # 弯举到位
    default_down_angle = 50
    default_up_angle = 150
    # 肘角不可能小于 20°（那已经是手贴肩了，实测多为关键点误检）
    plausible_angle_range = (20.0, 180.0)

    def rule_based_feedback(self, event):
        """不联网 / LLM 失败时的规则兜底点评（按最小肘角分档）。"""
        side = SIDE_CN.get(event["side"], "")
        ang = event["min_angle"]
        if ang <= 45:
            return "{}臂弯举很到位，顶峰收缩保持住！".format(side)
        if ang <= 70:
            return "{}臂再收一点，让二头肌充分发力。".format(side)
        return "这次{}臂弯举幅度偏小，注意把哑铃举到位。".format(side)

    def build_prompt(self, event):
        side = SIDE_CN.get(event["side"], "")
        return (
            "你是健身教练。学员刚完成第 {n} 个哑铃弯举，{side}臂肘关节最小角度约 {ang:.0f} 度"
            "（角度越小举得越高）。请用中文给一句不超过 20 字的实时点评，可以是鼓励或"
            "姿势纠正，只输出这句话，不要引号、不要解释。"
        ).format(n=event["count"], side=side, ang=event["min_angle"])
