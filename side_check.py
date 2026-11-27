# -*- coding: utf-8 -*-
"""左右关键点串位检测。

弓步、交叉步时双腿在画面上交叠，姿态模型会把同一侧的膝盖判给左右两个索引，
膝角随之失真（用户实测：左腿弯曲时，膝盖被标到了右腿的位置）。

判据只用两条腿的「左右顺序」：
    髋：x_left_hip  - x_right_hip
    膝：x_left_knee - x_right_knee
正常情况下两者同号；串位时膝的顺序会翻过来。连续 ``max_cross_frames`` 帧翻转
就判为疑似串位，调用方应暂停计数（喂 None 给引擎），而不是算出一个错的深度。

实测 6 段素材视频的最长连续翻转帧数：
    深蹲 0 / 开合跳 0 / 浅蹲 0 / 高抬腿 0 / 弯举 4 / 含弓步的多动作 70
因此默认阈值 8 帧既能拦住串位，又不会误伤正常动作。
"""

LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE = 11, 12, 13, 14


class SideSanity:
    """逐帧检查左右腿关键点是否串位。纯逻辑，可单测。"""

    def __init__(self, max_cross_frames=8, conf_thres=0.5):
        self.max_cross_frames = int(max_cross_frames)
        self.conf_thres = float(conf_thres)
        self._run = 0
        self.suspect = False

    @property
    def crossed_frames(self):
        """当前连续翻转的帧数（HUD/日志用）。"""
        return self._run

    def update(self, keypoints):
        """喂一帧关键点，返回 True=可以计数，False=疑似串位应暂停。

        ``keypoints`` 为 None（没检测到人/不完整）、置信度不足、或阈值 <= 0 时
        一律视为「可用」，并清零计数——宁可放过，也不要因为一次遮挡就停掉计数。
        """
        if keypoints is None or self.max_cross_frames <= 0:
            self._run = 0
            self.suspect = False
            return True
        if min(float(keypoints[LEFT_HIP][2]), float(keypoints[RIGHT_HIP][2]),
               float(keypoints[LEFT_KNEE][2]), float(keypoints[RIGHT_KNEE][2])) < self.conf_thres:
            self._run = 0
            self.suspect = False
            return True

        hip_dx = float(keypoints[LEFT_HIP][0]) - float(keypoints[RIGHT_HIP][0])
        knee_dx = float(keypoints[LEFT_KNEE][0]) - float(keypoints[RIGHT_KNEE][0])
        crossed = (hip_dx >= 0) != (knee_dx >= 0)
        self._run = self._run + 1 if crossed else 0
        self.suspect = self._run >= self.max_cross_frames
        return not self.suspect

    def reset(self):
        self._run = 0
        self.suspect = False
