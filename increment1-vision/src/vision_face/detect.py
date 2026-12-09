# -*- coding: utf-8 -*-
"""SCRFD-500M 人脸检测：前处理、解码、NMS。

模型输入的 H、W 是动态的，引擎构建时必须固定成静态尺寸（640×640）。
输出的绑定顺序在 TensorRT 和 ONNX Runtime 里不一样，所以解码时按「形状」识别：

* 行数 = 该尺度的锚点数（fh*fw*num_anchors）→ 判断属于哪个步长；
* 列数 1 / 4 / 10 → 分数 / 框偏移 / 关键点偏移。

踩过的坑见《方案-人脸识别系统-设计方案.md》6.4。
"""

import time

import cv2
import numpy as np


class Detections(object):
    """一帧的检测结果。坐标是原图像素系，x1y1x2y2。"""

    __slots__ = ("boxes", "scores", "kps", "timing")

    def __init__(self, boxes, scores, kps, timing=None):
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        self.kps = np.asarray(kps, dtype=np.float32).reshape(-1, 5, 2)
        self.timing = timing or {}

    def __len__(self):
        return int(self.boxes.shape[0])

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                   np.zeros((0, 5, 2), np.float32))


def prep_det(frame, out_w, out_h):
    """保持宽高比缩放进 out_w×out_h，右下补 0；返回 (1,3,out_h,out_w) blob 和缩放比。"""
    height, width = frame.shape[:2]
    scale = min(float(out_w) / float(width), float(out_h) / float(height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(frame, (new_w, new_h),
                                        interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (out_w, out_h),
                                 (127.5, 127.5, 127.5), swapRB=True)
    return blob, scale


def nms(boxes, scores, thresh=0.4):
    """贪心 NMS，返回保留框的下标（纯 numpy）。"""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        inter_w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        inter_h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = inter_w * inter_h
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= thresh]
    return keep


class FaceDetector(object):
    def __init__(self, model, size=640, thresh=0.5, nms_thresh=0.4,
                 strides=(8, 16, 32), num_anchors=2):
        self.model = model
        self.size = int(size)
        self.thresh = float(thresh)
        self.nms_thresh = float(nms_thresh)
        self.strides = tuple(int(s) for s in strides)
        self.num_anchors = int(num_anchors)
        self._anchors = {}
        self.input_h, self.input_w = self._input_hw()

    def _input_hw(self):
        """优先用模型实际的静态输入尺寸；动态（-1 / '?'）时用 size×size。"""
        shape = getattr(self.model, "input_shape", None)
        if shape and len(shape) == 4:
            height, width = shape[2], shape[3]
            if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
                return int(height), int(width)
        return self.size, self.size

    def _anchor(self, stride):
        """某一尺度的锚点中心 (x, y)，行序与模型输出一致；按步长缓存。"""
        if stride not in self._anchors:
            fh = self.input_h // stride
            fw = self.input_w // stride
            xs, ys = np.meshgrid(np.arange(fw, dtype=np.float32),
                                 np.arange(fh, dtype=np.float32))
            grid = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1) * stride
            if self.num_anchors > 1:
                grid = np.stack([grid] * self.num_anchors, axis=1).reshape(-1, 2)
            self._anchors[stride] = grid.astype(np.float32)
        return self._anchors[stride]

    def _decode(self, outs):
        """outs: 9 个输出，按形状归组，返回原图坐标系的 (boxes, scores, kps)。"""
        by_rows = {}
        for out in outs:
            arr = np.asarray(out, dtype=np.float32)
            arr = arr.reshape(arr.shape[0], -1)
            by_rows.setdefault(int(arr.shape[0]), []).append(arr)

        boxes, scores, kpss = [], [], []
        for stride in self.strides:
            anchor = self._anchor(stride)
            group = by_rows.get(int(anchor.shape[0]))
            if not group or len(group) != 3:
                raise RuntimeError(
                    "步长 {} 的输出对不上：行的形状有 {}，需要 3 个 {} 行的输出".format(
                        stride, sorted(by_rows.keys()), anchor.shape[0]))
            score = [a for a in group if a.shape[1] == 1]
            bbox = [a for a in group if a.shape[1] == 4]
            kps = [a for a in group if a.shape[1] == 10]
            if len(score) != 1 or len(bbox) != 1 or len(kps) != 1:
                raise RuntimeError("步长 {} 的输出列数对不上：{}".format(
                    stride, [a.shape for a in group]))
            sc = score[0].reshape(-1)
            bb = bbox[0] * stride
            kp = kps[0] * stride
            keep = np.where(sc >= self.thresh)[0]
            if keep.size == 0:
                continue
            a = anchor[keep]
            b = bb[keep]
            k = kp[keep]
            boxes.append(np.stack([a[:, 0] - b[:, 0], a[:, 1] - b[:, 1],
                                   a[:, 0] + b[:, 2], a[:, 1] + b[:, 3]], axis=1))
            scores.append(sc[keep])
            cols = []
            for j in range(5):
                cols.append(a[:, 0] + k[:, 2 * j])
                cols.append(a[:, 1] + k[:, 2 * j + 1])
            kpss.append(np.stack(cols, axis=1).reshape(-1, 5, 2))

        if not boxes:
            return Detections.empty()
        boxes = np.concatenate(boxes).astype(np.float32)
        scores = np.concatenate(scores).astype(np.float32)
        kpss = np.concatenate(kpss).astype(np.float32)
        keep = nms(boxes, scores, self.nms_thresh)
        return Detections(boxes[keep], scores[keep], kpss[keep])

    def detect(self, frame):
        timing = {}
        t0 = time.perf_counter()
        blob, scale = prep_det(frame, self.input_w, self.input_h)
        t1 = time.perf_counter()
        outs = self.model.run(blob)
        t2 = time.perf_counter()
        det = self._decode(outs)
        t3 = time.perf_counter()

        height, width = frame.shape[:2]
        boxes = det.boxes / scale
        kps = det.kps / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height - 1)
        kps[:, :, 0] = np.clip(kps[:, :, 0], 0, width - 1)
        kps[:, :, 1] = np.clip(kps[:, :, 1], 0, height - 1)
        timing = {"prep_ms": (t1 - t0) * 1000.0,
                  "infer_ms": (t2 - t1) * 1000.0,
                  "decode_ms": (t3 - t2) * 1000.0,
                  "total_ms": (t3 - t0) * 1000.0}
        return Detections(boxes, det.scores, kps, timing)
