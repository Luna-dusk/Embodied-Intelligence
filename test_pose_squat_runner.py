# -*- coding: utf-8 -*-
"""主程序 pose_squat.py 里可单测的部分：取人策略 pick_person。

不需要摄像头 / 模型，用假的 result 对象驱动；只有 import 主程序时需要
ultralytics，所以缺依赖时整个文件跳过。

运行：
    conda activate yolov8
    python -m pytest test_pose_squat_runner.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("ultralytics", reason="主程序 import 需要 ultralytics")
pytest.importorskip("cv2", reason="主程序 import 需要 opencv")

from pose_squat import pick_person  # noqa: E402


# ====================== 假 result（只实现 pick_person 用到的那几个接口）======================
class _Tensor:
    """模拟 ultralytics 的 tensor：只要能 .cpu().numpy() / 下标 / len。"""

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
    def __init__(self, keypoints=None, boxes=None):
        self.keypoints = _Keypoints(keypoints) if keypoints is not None else None
        self.boxes = _Boxes(boxes) if boxes is not None else None


def _kp(conf=0.9, marker=0.0):
    """(17, 3) 关键点；marker 写进左膝坐标，用来区分选中的是哪一个。"""
    kp = np.zeros((17, 3))
    kp[:, 2] = conf
    kp[13][0] = marker
    return kp


# ====================== 测试 ======================
def test_no_person_returns_none():
    assert pick_person(_Result()) == (None, None, 0, False)
    assert pick_person(_Result(keypoints=np.zeros((0, 17, 3)))) == (None, None, 0, False)


def test_single_person_without_boxes():
    out, area, count, valid = pick_person(_Result(keypoints=np.stack([_kp(0.9, 1.0)])))
    assert count == 1
    assert area is None
    assert out.shape == (17, 3)
    assert valid is False, "没有框信息时只能算兜底结果，不能当成完整人形"


def test_picks_largest_box_not_the_first_one():
    """有人从镜头前走过（框小）时，必须仍然跟踪主体（框大），而不是第 0 个。"""
    keypoints = np.stack([_kp(0.95, 111.0), _kp(0.90, 222.0)])   # 第 0 个置信度更高
    boxes = np.array([[0, 0, 40, 80], [0, 0, 400, 600]])          # 第 1 个框大得多

    out, area, count, valid = pick_person(_Result(keypoints=keypoints, boxes=boxes))

    assert count == 2
    assert out[13][0] == 222.0, "应选检测框最大的那个人（主体）"
    assert area == 400 * 600
    assert valid is True, "17 个关键点全部高置信，应判为完整人形"


def test_two_people_without_boxes_falls_back_to_first():
    keypoints = np.stack([_kp(0.9, 111.0), _kp(0.9, 222.0)])
    out, area, count, valid = pick_person(_Result(keypoints=keypoints, boxes=None))
    assert count == 2 and area is None
    assert out[13][0] == 111.0
    assert valid is False


def test_misaligned_boxes_fall_back_instead_of_crashing():
    """框数与关键点数不一致（理论上不会发生）时应安全退回，而不是抛异常。"""
    keypoints = np.stack([_kp(0.9, 111.0), _kp(0.9, 222.0)])
    boxes = np.array([[0, 0, 10, 10]])                # 只有 1 个框、2 个人
    out, area, count, valid = pick_person(_Result(keypoints=keypoints, boxes=boxes))
    assert count == 2 and area is None and out is not None
    assert valid is False


def test_low_confidence_keypoints_are_flagged_invalid():
    """框有、但关键点几乎全丢失（半截身子 / 误检）时，必须 valid=False。"""
    keypoints = np.stack([_kp(0.1, 111.0)])
    boxes = np.array([[0, 0, 400, 600]])
    out, area, count, valid = pick_person(_Result(keypoints=keypoints, boxes=boxes))
    assert out is not None and count == 1
    assert valid is False, "关键点不够时不能当成完整人形，否则会拿假骨架计数"
