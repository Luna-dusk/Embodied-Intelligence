# -*- coding: utf-8 -*-
"""NMS 行为测试。"""

import numpy as np

from vision_face.detect import nms


def test_disjoint_boxes_are_all_kept():
    boxes = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    assert sorted(nms(boxes, scores, 0.4)) == [0, 1]


def test_overlapping_boxes_keep_highest_score():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32)
    scores = np.array([0.5, 0.9], np.float32)
    assert nms(boxes, scores, 0.4) == [1]


def test_empty_input():
    assert nms(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), 0.4) == []
