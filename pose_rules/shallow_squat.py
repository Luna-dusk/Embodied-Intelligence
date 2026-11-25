# -*- coding: utf-8 -*-
"""弯腿（浅蹲）规则引擎。

和深蹲同构（髋-膝-踝），只是幅度浅：DOWN 放宽到 130°，膝盖刚弯到 130° 以下
就算"这一下做到了"，回到 165° 以上算一次。适合热身、康复、久坐起身。
"""

from .base import SIDE_CN
from .registry import register
from .squat import SquatRuleEngine


@register
class ShallowSquatRuleEngine(SquatRuleEngine):
    """浅蹲：膝关节只弯一小段就计数，阈值比标准深蹲宽松。"""

    name = "shallow_squat"
    display_name = "弯腿"
    count_label = "Shallow Squats"
    angle_label = "Knee Angle"
    side_label = "Leg"
    # 浅蹲：膝盖弯到 130° 即视为到位，回到 165° 视为站直
    default_down_angle = 130
    default_up_angle = 165

    def rule_based_feedback(self, event):
        side = SIDE_CN.get(event["side"], "")
        ang = event["min_angle"]
        if ang <= 115:
            return "{}腿这一下弯得够深，节奏保持住。".format(side)
        if ang <= 130:
            return "{}腿幅度刚好，注意膝盖别超过脚尖。".format(side)
        return "{}腿弯得太浅了，再往下坐一点。".format(side)

    def build_prompt(self, event):
        side = SIDE_CN.get(event["side"], "")
        return (
            "你是健身教练。学员刚完成第 {n} 次弯腿（浅蹲），{side}腿膝盖最小角度约 {ang:.0f} 度"
            "（浅蹲的到位标准是 130 度以下）。请用中文给一句不超过 20 字的点评，"
            "只输出这句话，不要引号。"
        ).format(n=event["count"], side=side, ang=event["min_angle"])
    # 浅蹲幅度浅，两腿角度容易一前一后越过阈值，双侧约束会导致大量漏计；这里显式关闭
    require_both_legs = False
