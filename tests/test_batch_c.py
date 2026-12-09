# -*- coding: utf-8 -*-
"""批次 C 的纯逻辑测试：YOLO pose 标签编解码 + 手写 IoU/NMS。

不需要 ultralytics / 摄像头，只依赖 numpy + pyyaml（可选）。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pose_squat_coach.tracking.nms import iou, nms, soft_nms              # noqa: E402
from pose_squat_coach.rules.labels import (                 # noqa: E402
    FLIP_IDX, keypoint_count_ok, keypoints_to_line, line_to_keypoints,
)


def _kp():
    kp = np.zeros((17, 3))
    for i in range(17):
        kp[i] = (100 + i * 10, 200 + i * 5, 0.9)
    return kp


def test_yolo_pose_label_roundtrip():
    kp = _kp()
    line = keypoints_to_line(kp, box=(90, 190, 280, 300), img_w=640, img_h=480)
    assert len(line.split()) == 5 + 17 * 3
    back, box = line_to_keypoints(line, img_w=640, img_h=480)
    assert np.allclose(back[:5, 0], kp[:5, 0], atol=0.01)
    assert back[0, 2] == 2.0
    assert abs(box[0] - 90) < 0.01 and abs(box[3] - 300) < 0.01


def test_low_conf_keypoints_are_marked_invisible():
    kp = _kp()
    kp[15, 2] = 0.1
    line = keypoints_to_line(kp, img_w=640, img_h=480)
    vals = line.split()[5:]
    assert vals[15 * 3 + 2] == "0", "低置信点应标 v=0"
    assert keypoint_count_ok(kp) == 16


def test_flip_idx_is_a_valid_involution():
    assert len(FLIP_IDX) == 17 and sorted(FLIP_IDX) == list(range(17))
    assert [FLIP_IDX[i] for i in FLIP_IDX] == list(range(17)), "翻转两次应回到原样"


def test_iou_basic_cases():
    a = (0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, (20, 20, 30, 30)) == 0.0
    half = iou(a, (0, 0, 5, 10))            # 一半重叠
    assert abs(half - 0.5) < 1e-6


def test_nms_suppresses_duplicates_and_keeps_the_best():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    scores = [0.9, 0.8, 0.7]
    keep = nms(boxes, scores, iou_thres=0.5)
    assert keep == [0, 2], keep


def test_nms_keeps_boxes_below_threshold():
    boxes = [(0, 0, 10, 10), (8, 0, 18, 10)]   # IoU ≈ 0.14
    keep = nms(boxes, [0.9, 0.8], iou_thres=0.5)
    assert keep == [0, 1]


def test_soft_nms_decays_overlapping_scores():
    boxes = [(0, 0, 10, 10), (0, 0, 10, 10), (100, 100, 110, 110)]
    scores = [0.9, 0.85, 0.4]
    keep = soft_nms(boxes, scores, sigma=0.5, thresh=0.001)
    assert keep[0] == 0, "最高分应排在最前"
    assert 1 in keep, "Soft-NMS 默认只降分、不删框"
    # 把衰减阈值抬高，完全重叠的次优框才会被丢掉
    keep_strict = soft_nms(boxes, scores, sigma=0.5, thresh=0.2)
    assert 1 not in keep_strict, keep_strict
