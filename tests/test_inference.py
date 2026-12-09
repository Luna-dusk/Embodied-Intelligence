# -*- coding: utf-8 -*-
"""ONNX/TensorRT 后处理与统一结果结构的单测（纯 numpy，不需要模型）。"""

import numpy as np

from pose_squat_coach.inference.base import PoseFrame
from pose_squat_coach.inference.postprocess import decode_pose
from pose_squat_coach.tracking.person_select import pick_person


def _fake_output(box_cx=320.0, box_cy=320.0, box_w=100.0, box_h=200.0,
                 score=0.9, kp_score_logit=2.0, n_anchors=2):
    """构造 (1, 56, N) 的 YOLOv8-Pose 原始输出。"""
    pred = np.zeros((1, 56, n_anchors), dtype=np.float32)
    pred[0, 0, 0] = box_cx
    pred[0, 1, 0] = box_cy
    pred[0, 2, 0] = box_w
    pred[0, 3, 0] = box_h
    pred[0, 4, 0] = score
    for k in range(17):
        pred[0, 5 + 3 * k, 0] = 320.0 + k
        pred[0, 6 + 3 * k, 0] = 300.0 + k
        pred[0, 7 + 3 * k, 0] = kp_score_logit
    return pred


def test_decode_pose_returns_box_and_keypoints():
    frame = decode_pose(_fake_output(), conf_thres=0.35, iou_thres=0.45,
                        ratio=1.0, pad_w=0, pad_h=0, orig_shape=(640, 640))
    assert isinstance(frame, PoseFrame)
    assert len(frame.boxes.xyxy) == 1
    x1, y1, x2, y2 = frame.boxes.xyxy[0]
    assert abs(x1 - 270.0) < 1e-3 and abs(x2 - 370.0) < 1e-3
    assert abs(y1 - 220.0) < 1e-3 and abs(y2 - 420.0) < 1e-3
    assert frame.keypoints.data.shape == (1, 17, 3)
    # logits 2.0 -> sigmoid ≈ 0.881
    assert abs(float(frame.keypoints.data[0, 0, 2]) - 0.8808) < 1e-3


def test_decode_pose_drops_low_confidence():
    frame = decode_pose(_fake_output(score=0.1), conf_thres=0.35,
                        iou_thres=0.45, orig_shape=(640, 640))
    assert len(frame.boxes.xyxy) == 0
    assert frame.keypoints.data.shape == (0, 17, 3)


def test_decode_pose_undoes_letterbox_padding():
    # 640×480 原图放进 640×640：上下各 80 像素灰边，缩放比 1.0
    frame = decode_pose(_fake_output(box_cx=320.0, box_cy=320.0),
                        conf_thres=0.35, iou_thres=0.45,
                        ratio=1.0, pad_w=0, pad_h=80, orig_shape=(480, 640))
    assert len(frame.boxes.xyxy) == 1
    _, y1, _, y2 = frame.boxes.xyxy[0]
    assert abs(y1 - 140.0) < 1e-3 and abs(y2 - 340.0) < 1e-3


def test_pose_frame_is_compatible_with_person_select():
    kp = np.zeros((1, 17, 3), dtype=float)
    kp[0, :, 0] = 100.0
    kp[0, :, 1] = 100.0
    kp[0, :, 2] = 0.9
    frame = PoseFrame(np.array([[10.0, 10.0, 200.0, 300.0]]), np.array([0.9]), kp)
    keypoints, area, count, valid = pick_person(frame, 0.35, 0.5, 8)
    assert count == 1 and valid is True
    assert keypoints.shape == (17, 3)
    assert abs(area - 190.0 * 290.0) < 1e-6
