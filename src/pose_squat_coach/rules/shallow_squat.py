# -*- coding: utf-8 -*-
"""弯腿（浅蹲）规则引擎。

和深蹲同构（髋-膝-踝），只是幅度浅：DOWN 放宽到 145°，膝盖刚弯到 145° 以下
就算"这一下做到了"，回到 168° 以上算一次。适合热身、康复、久坐起身。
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
    # 浅蹲：膝盖弯到 145° 即视为到位（实测最低约 135-140°），回到 168° 视为站直
    default_down_angle = 145
    default_up_angle = 168

    def rule_based_feedback(self, event):
        side = SIDE_CN.get(event["side"], "")
        ang = event["min_angle"]
        # 分档线跟着实际阈值走：达标线以下 30° 算"够深"，达标线以内算"刚好"
        deep = self.down_angle - 30.0
        if ang <= deep:
            return "{}腿这一下弯得够深，节奏保持住。".format(side)
        if ang <= self.down_angle:
            return "{}腿幅度刚好，注意膝盖别超过脚尖。".format(side)
        return "{}腿弯得太浅了，再往下坐一点。".format(side)

    def build_prompt(self, event):
        side = SIDE_CN.get(event["side"], "")
        return (
            "你是健身教练。学员刚完成第 {n} 次弯腿（浅蹲），{side}腿膝盖最小角度约 {ang:.0f} 度"
            "（浅蹲的到位标准是 {target:.0f} 度以下）。请用中文给一句不超过 20 字的点评，"
            "只输出这句话，不要引号。"
        ).format(n=event["count"], side=side, ang=event["min_angle"],
                 target=event.get("target_angle", self.down_angle))
    # 浅蹲幅度浅，两腿角度容易一前一后越过阈值，双侧约束会导致大量漏计；这里显式关闭
    require_both_legs = False
