# -*- coding: utf-8 -*-
"""多人选人（PersonSelector / pick_person_tracked）的单元测试。

跑法（在本仓库根目录下）：
    python -m pytest test_person_select.py -q
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pose_squat_coach.tracking.person_select import PersonSelector, pick_person_tracked  # noqa: E402


class _Tensor:
    def __init__(self, array):
        self._array = np.asarray(array, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self._array

    def __getitem__(self, item):
        return _Tensor(self._array[item])

    def __len__(self):
        return len(self._array)


class _Boxes:
    def __init__(self, xyxy):
        self.xyxy = _Tensor(xyxy)


class _Keypoints:
    def __init__(self, data):
        self.data = _Tensor(data)


class _Result:
    def __init__(self, keypoints, boxes=None):
        self.keypoints = _Keypoints(keypoints)
        self.boxes = _Boxes(boxes) if boxes is not None else None


def _kp(marker, conf=0.9):
    kp = np.zeros((17, 3))
    kp[:, 2] = conf
    kp[13][0] = marker
    return kp


A_BOX = [0.0, 0.0, 200.0, 400.0]        # 小
B_BOX = [300.0, 0.0, 700.0, 400.0]      # 大


def _result(order, markers=(1.0, 2.0)):
    kps = np.stack([_kp(markers[0]), _kp(markers[1])])
    boxes = np.array([A_BOX, B_BOX], dtype=float)
    if order:
        kps, boxes = kps[::-1], boxes[::-1]
    return _Result(kps, boxes)


def test_locked_person_survives_detection_order_flip():
    sel = PersonSelector()
    index, switched = sel.select(np.array([A_BOX, B_BOX]), [0, 1])
    assert index == 1 and switched is False, "首帧应选面积最大的 B"
    assert sel.target is not None

    index, _ = sel.select(np.array([B_BOX, A_BOX]), [0, 1])
    assert index == 0, "顺序翻转后仍应是 B（此时下标为 0）"


def test_short_occlusion_returns_nothing_but_keeps_lock():
    sel = PersonSelector(lost_frames=3, switch_frames=2)
    sel.select(np.array([A_BOX, B_BOX]), [0, 1])
    for _ in range(3):
        index, switched = sel.select(np.array([A_BOX]), [0])   # 只剩另一个人
        assert index is None and switched is False
    assert sel.target is not None, "容错期内不该放弃锁定"


def test_switch_requires_confirmation():
    sel = PersonSelector(lost_frames=2, switch_frames=3)
    sel.select(np.array([A_BOX, B_BOX]), [0, 1])               # 锁定 B
    for _ in range(2):
        assert sel.select(np.array([A_BOX]), [0])[0] is None   # 容错期
    assert sel.select(np.array([A_BOX]), [0])[0] is None       # 确认 1/3
    assert sel.select(np.array([A_BOX]), [0])[0] is None       # 确认 2/3
    index, switched = sel.select(np.array([A_BOX]), [0])       # 确认 3/3 -> 接管
    assert index == 0 and switched is True


def test_tracked_returns_keypoints_and_switch_flag():
    sel = PersonSelector(lost_frames=0, switch_frames=1)
    kp, area, count, valid, switched = pick_person_tracked(_result(False), sel)
    assert kp is not None and count == 2 and valid is True and switched is False
    assert area == 400.0 * 400.0
    assert kp[13][0] == 2.0, "应该拿到 B 的关键点"

    # 只剩小框那个人：容错 0 帧、确认 1 帧 -> 立刻接管，并报告 switched
    only_a = _Result(np.stack([_kp(1.0)]), np.array([A_BOX]))
    kp, _area, _count, valid, switched = pick_person_tracked(only_a, sel)
    assert switched is True and kp is not None and valid is True
    assert kp[13][0] == 1.0


def test_tracked_pauses_when_nobody_valid():
    sel = PersonSelector(lost_frames=5, switch_frames=2)
    pick_person_tracked(_result(False), sel)
    empty = np.zeros((0, 17, 3))
    kp, _area, _count, valid, switched = pick_person_tracked(_Result(empty), sel)
    assert kp is None and valid is False and switched is False


# ====================== 左右腿串位检测（side_check）======================
def _pose(hip_l=100, hip_r=200, knee_l=100, knee_r=200, conf=0.9):
    """构造一副只有髋/膝有意义的关键点。"""
    kp = np.zeros((17, 3), dtype=float)
    kp[:, 2] = conf
    kp[11] = (hip_l, 300, conf)
    kp[12] = (hip_r, 300, conf)
    kp[13] = (knee_l, 200, conf)
    kp[14] = (knee_r, 200, conf)
    return kp


def test_side_sanity_flags_crossed_knees():
    """连续 N 帧「膝的顺序与髋相反」-> 判为串位、返回不可用；恢复后立刻放行。"""
    from pose_squat_coach.tracking.side_check import SideSanity

    sanity = SideSanity(max_cross_frames=3, conf_thres=0.5)
    normal = _pose()
    crossed = _pose(knee_l=220, knee_r=120)      # 膝盖左右互换

    assert sanity.update(normal) is True         # 正常
    assert sanity.update(crossed) is True        # 第 1 帧翻转，还没到阈值
    assert sanity.update(crossed) is True        # 第 2 帧
    assert sanity.update(crossed) is False       # 第 3 帧 -> 判定串位
    assert sanity.suspect is True
    assert sanity.update(normal) is True         # 恢复正常，立刻放行
    assert sanity.suspect is False


def test_side_sanity_ignores_missing_or_low_conf():
    """没人 / 关键点不可信 / 关闭阈值时一律放行，不能因为遮挡就停掉计数。"""
    from pose_squat_coach.tracking.side_check import SideSanity

    sanity = SideSanity(max_cross_frames=2, conf_thres=0.5)
    assert sanity.update(None) is True
    assert sanity.update(_pose(conf=0.1)) is True
    assert SideSanity(max_cross_frames=0).update(_pose(knee_l=220, knee_r=120)) is True
