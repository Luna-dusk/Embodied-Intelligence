# -*- coding: utf-8 -*-
"""推理结果的统一结构。

ultralytics 的 Results、ONNX/TensorRT 的自定义后处理都转成 :class:`PoseFrame`，
主程序与 ``person_select`` 只依赖这里的字段：

* ``frame.boxes.xyxy``   (N, 4)  float
* ``frame.boxes.conf``   (N,)    float
* ``frame.keypoints.data`` (N, 17, 3)  float，最后一维是 (x, y, score)
"""

import numpy as np

N_KP = 17


class Boxes(object):
    __slots__ = ("xyxy", "conf")

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=float).reshape(-1)


class Keypoints(object):
    __slots__ = ("data",)

    def __init__(self, data):
        self.data = np.asarray(data, dtype=float).reshape(-1, N_KP, 3)


class PoseFrame(object):
    """一帧推理结果，字段与 ultralytics Results 的用法保持兼容。"""

    __slots__ = ("boxes", "keypoints")

    def __init__(self, xyxy, conf, keypoints):
        self.boxes = Boxes(xyxy, conf)
        self.keypoints = Keypoints(keypoints)

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, N_KP, 3)))
