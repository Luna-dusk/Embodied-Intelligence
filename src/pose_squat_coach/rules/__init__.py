# -*- coding: utf-8 -*-
"""动作计数规则引擎包。

拆分目的：把原先「一个 RuleEngine 里塞满深蹲」改成
    基类 BaseRuleEngine（通用状态机）
        └── 各动作子类（squat / 以后新增的 curl、pushup ...）

新增动作步骤：
    1. 新建 pose_rules/<action>.py，继承 BaseRuleEngine；
    2. 设置 name / joints / 阈值默认值 / HUD 标签，按需覆盖
       rule_based_feedback、build_prompt；
    3. 用 @register 装饰，并在本文件底部 import 一次即可。

主程序只需 create_engine("<name>", config) 一行，不关心具体动作。
"""

# 导入即注册（放最后，避免循环导入）
from . import curl, hand_raise, squat, stand  # noqa: F401
from .base import SIDE_CN, BaseRuleEngine, NotifyRuleEngine, angle, get_point, joint_angle
from .registry import REGISTRY, available, create_engine, register

__all__ = [
    "BaseRuleEngine",
    "NotifyRuleEngine",
    "SIDE_CN",
    "angle",
    "get_point",
    "joint_angle",
    "REGISTRY",
    "available",
    "create_engine",
    "register",
]
from .high_knee import HighKneeRuleEngine  # noqa: F401
from .jumping_jack import JumpingJackRuleEngine  # noqa: F401
from .shallow_squat import ShallowSquatRuleEngine  # noqa: F401
