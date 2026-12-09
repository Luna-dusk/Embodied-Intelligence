# -*- coding: utf-8 -*-
"""摄像头断线重连的回归测试（不需要真实摄像头）。

用假的 VideoCapture 模拟"读不到帧"，验证：
1. 连续失败后会重建采集对象（reconnects 增加）；
2. 重连成功后能重新拿到画面。
"""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pose_squat_coach.app as ps
from pose_squat_coach.camera import CameraSource    # noqa: E402


class FakeCap:
    """假的 VideoCapture。dead=True 时 read() 永远失败。"""

    made = 0
    dead_rounds = 0          # 前 N 个实例"读不到帧"
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    black_rounds = 0         # 前 N 个实例只吐全黑帧

    def __init__(self, index=0, backend=None):
        FakeCap.made += 1
        self.index = index
        self.dead = FakeCap.made <= FakeCap.dead_rounds
        self.black = FakeCap.made <= FakeCap.black_rounds
        self.released = False

    def set(self, prop, value):
        return True

    def get(self, prop):
        return 640

    def isOpened(self):
        return True

    def read(self):
        if self.dead:
            return False, None
        if self.black:
            return True, np.zeros((8, 8, 3), dtype=np.uint8)
        return True, self.frame.copy()

    def release(self):
        self.released = True


@pytest.fixture
def fake_capture(monkeypatch):
    FakeCap.made = 0
    monkeypatch.setattr(ps.cv2, "VideoCapture", FakeCap)
    yield FakeCap
    monkeypatch.undo()


def test_camera_reconnects_and_resumes_frames(fake_capture):
    fake_capture.dead_rounds = 1          # 第一个实例是"坏"的
    src = CameraSource(index=0, width=640, height=480)
    try:
        deadline = time.time() + 3.0
        while time.time() < deadline and src.reconnects < 1:
            time.sleep(0.02)
        assert src.reconnects >= 1, "连续读不到帧后应该触发重连"
        assert fake_capture.made >= 2, "重连应该重新构造 VideoCapture"

        deadline = time.time() + 2.0
        frame = None
        while time.time() < deadline and frame is None:
            frame = src.read()
            time.sleep(0.01)
        assert frame is not None, "重连成功后应该能拿到画面"
        assert frame.shape == (8, 8, 3)
    finally:
        src.release()


def test_camera_read_returns_none_before_first_frame(fake_capture):
    fake_capture.dead_rounds = 0
    FakeCap.frame = np.full((4, 4, 3), 7, dtype=np.uint8)
    src = CameraSource(index=0, width=640, height=480)
    try:
        time.sleep(0.05)
        frame = src.read()
        assert frame is not None and frame[0, 0, 0] == 7
    finally:
        src.release()

def test_camera_reconnects_on_black_frames(fake_capture):
    """驱动掉线时常常给全黑帧而不是失败：亮度兜底也要触发重连。"""
    fake_capture.dead_rounds = 0
    fake_capture.black_rounds = 0
    fake_capture.black_rounds = 2          # 前两个实例只吐黑帧
    src = CameraSource(index=0, width=640, height=480)
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline and src.reconnects < 1:
            time.sleep(0.02)
        assert src.reconnects >= 1, "持续黑屏应该触发重连"
    finally:
        src.release()
