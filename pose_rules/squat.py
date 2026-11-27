# -*- coding: utf-8 -*-
"""深蹲（squat）动作规则引擎。

只包含深蹲专属的东西：关节三元组（髋-膝-踝）、默认阈值、点评措辞、
LLM 提示词、HUD 标签与骨架颜色。通用逻辑全在 BaseRuleEngine。
"""

from .base import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    SIDE_CN,
    SKIP_SINGLE_LEG,
    BaseRuleEngine,
)
from .registry import register


@register
class SquatRuleEngine(BaseRuleEngine):
    """深蹲计数状态机：膝盖角度 < down_angle 判蹲下，> up_angle 判站起。"""

    name = "squat"
    display_name = "深蹲"
    joints = (
        ("left", LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        ("right", RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    )
    joint_colors = {
        "left": (255, 0, 0),      # 左腿：蓝
        "right": (0, 128, 255),   # 右腿：橙
    }
    count_label = "Squats"
    angle_label = "Knee Angle"
    side_label = "Leg"
    state_rest = "up"
    state_active = "down"
    default_down_angle = 90
    default_up_angle = 160
    # 膝盖角不可能小于 40°：小于它一定是 YOLO 把别的部位认成了膝盖
    # （实测跑视频时出现过 9° / 20° 的假“深蹲”，就是靠这条挡掉的）
    plausible_angle_range = (40.0, 180.0)

    def rule_based_feedback(self, event):
        """不联网 / LLM 失败时的规则兜底点评（按最小膝盖角分档）。"""
        if event.get("type") == "warning":
            if event.get("reason") == "asymmetric":
                return "这次左右腿差约 {:.0f} 度，两腿不均衡，没计数，注意均衡下蹲。".format(
                    event.get("asymmetry") or 0.0)
            return "这次动作太快（{:.2f} 秒），疑似抖动，没计数，请放慢速度。".format(
                event.get("duration") or 0.0)
        side = SIDE_CN.get(event["side"], "")
        ang = event["min_angle"]
        if ang <= 80:
            base = "{}腿蹲得很标准，大腿已经到位，继续保持！".format(side)
        elif ang <= 100:
            base = "{}腿深度不错，再低一点点就满分了。".format(side)
        elif ang <= 130:
            base = "{}腿还差一点，膝盖再往下压一压。".format(side)
        else:
            base = "这次{}腿基本没蹲下去，注意屈膝下蹲。".format(side)

        # 节奏 / 左右差：只在明显异常时补一句，避免点评变成套话
        asym = event.get("asymmetry")
        if asym is not None and asym >= 15:
            return base + "另外左右差 {:.0f} 度，注意均衡发力。".format(asym)
        descend = event.get("descend_sec")
        ascend = event.get("ascend_sec")
        if descend is not None and ascend is not None and descend > 0:
            if ascend < descend * 0.45:
                base += "起身偏快，试着慢一点控制。"
            elif ascend > max(1.5, descend * 2.5):
                base += "起身偏慢，注意发力果断一点。"
        return base

    def build_prompt(self, event):
        side = SIDE_CN.get(event["side"], "")
        if event.get("type") == "warning":
            if event.get("reason") == "asymmetric":
                return (
                    "你是健身教练。学员做深蹲时左右腿角度相差约 {:.0f} 度，动作不标准，"
                    "本次未计数。请用中文给一句不超过 20 字的纠正提醒（提醒两腿均衡发力），"
                    "只输出这句话，不要引号、不要解释。"
                ).format(event.get("asymmetry") or 0.0)
            return (
                "你是健身教练。学员做深蹲从下蹲到站起只用了约 {:.2f} 秒，太快疑似抖动刷分，"
                "本次未计数。请用中文给一句不超过 20 字的提醒（让他放慢速度、平稳完成），"
                "只输出这句话，不要引号、不要解释。"
            ).format(event.get("duration") or 0.0)

        # 把这次动作的关键数据都给模型，点评才可能「说到点上」
        trend = event.get("trend") or ()
        trend_txt = "、".join("{:.0f}".format(t) for t in trend) if trend else "（本次是第一蹲）"
        tempo_txt = ""
        if event.get("descend_sec") is not None and event.get("ascend_sec") is not None:
            tempo_txt = "本次下蹲 {:.1f} 秒、起身 {:.1f} 秒（总 {:.1f} 秒）。".format(
                event["descend_sec"], event["ascend_sec"], event.get("duration") or 0.0)
        lr_txt = ""
        if event.get("left_min") is not None and event.get("right_min") is not None:
            lr_txt = "左腿最低 {:.0f} 度、右腿最低 {:.0f} 度。".format(
                event["left_min"], event["right_min"])
        asym = event.get("asymmetry")
        asym_txt = "最深时左右腿差 {:.0f} 度。".format(asym) if asym is not None else ""
        return (
            "你是健身教练。学员刚完成第 {n} 个深蹲，{side}腿膝盖最小角度约 {ang:.0f} 度"
            "（角度越小蹲得越深，本次达标线 {target:.0f} 度）。"
            "{tempo}{lr}{asym}最近几次最低角：{trend}。"
            "请用中文给一句不超过 20 字的实时点评，从深度 / 节奏 / 左右均衡里挑最值得说的"
            "一点来说，只输出这句话，不要引号、不要解释。"
        ).format(n=event["count"], side=side, ang=event["min_angle"],
                 target=event.get("target_angle", self.down_angle),
                 tempo=tempo_txt, lr=lr_txt, asym=asym_txt, trend=trend_txt)

    # ---- 双侧性约束（可选）----
    # 深蹲是双腿同时下蹲；高抬腿只有一条腿弯，不约束的话抬一次腿就会被记成一次深蹲
    # （实测多动作视频里，深蹲数恰好是高抬腿数的一半）。
    require_both_legs = True

    def update(self, keypoints):
        from .base import joint_angle

        if not hasattr(self, "_leg_min"):
            self._leg_min = {}
        if keypoints is not None:
            for _name, _a, _b, _c in self.joints:
                _ang, _conf = joint_angle(keypoints, _a, _b, _c, self.conf_thres)
                if _ang is not None:
                    self._leg_min[_name] = min(self._leg_min.get(_name, 999.0), _ang)

        side, angle, events = super().update(keypoints)
        if not self.require_both_legs or not events:
            return side, angle, events

        kept = []
        for event in events:
            if event.get("type") != "rep":
                kept.append(event)
                continue
            if self._one_leg_never_bent():
                # 整轮里有一条腿几乎没弯过 -> 不是深蹲（这条一直有效）
                self.count = max(0, self.count - 1)
                self.last_skip_reason = SKIP_SINGLE_LEG
            elif self._legs_not_in_phase():
                # 两条腿都弯过，但不同时弯（高抬腿是左右交替）
                self.count = max(0, self.count - 1)
                self.last_skip_reason = SKIP_SINGLE_LEG
            else:
                kept.append(event)
        self._leg_min.clear()
        return side, angle, kept

    def _one_leg_never_bent(self):
        """整轮里有一条腿始终没弯到 UP 以下（另一条腿在单独动）。"""
        left = self._leg_min.get("left")
        right = self._leg_min.get("right")
        if left is None or right is None:
            return False
        return left >= self.up_angle or right >= self.up_angle

    def _legs_not_in_phase(self):
        """两条腿都弯了，但不是同一时刻弯的。

        判据（同时成立）：
        1. 最深那一刻左右差 > ``symmetry_tol_deg``；
        2. 那一刻另一条腿离它自己的最低点还差 > ``both_legs_lag_deg``。

        只看第 1 条会误杀「左右不均匀、但两腿确实一起蹲」的动作（实测 asym 能到 50°）；
        只看第 2 条会误伤一条腿略微先到位的深蹲。两条一起才指向「交替动作」。
        """
        audit = self.last_rep_audit or {}
        asym = audit.get("asym_at_deepest")
        other_now = audit.get("other_at_deepest")
        other_name = audit.get("opposite_side")
        leg_mins = audit.get("leg_mins") or {}
        if asym is None or other_now is None or other_name is None:
            return False                  # 另一侧被遮挡：没有判据，按老行为放行
        other_min = leg_mins.get(other_name)
        if other_min is None:
            return False
        lag = float(other_now) - float(other_min)
        return float(asym) > self.symmetry_tol_deg and lag > self.both_legs_lag_deg
