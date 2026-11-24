# -*- coding: utf-8 -*-
"""多人选人（PersonSelector / pick_person_tracked）的单元测试。

跑法（在 D:\\yolo\\ultralytics-main 下）：
    python -m pytest test_person_select.py -q
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from person_select import PersonSelector, pick_person_tracked  # noqa: E402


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
