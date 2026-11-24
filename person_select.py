# -*- coding: utf-8 -*-
"""多人场景下"锁定同一个人"的选择器。

为什么要多这一层
----------------
``pick_person`` 每帧独立挑「框最大且关键点够多」的那个人。画面里走进第二个人、
或者自己蹲下去时框变小，选中的人就可能瞬间换掉 —— 关节角在两个人之间跳变，
轻则状态机乱跳，重则把两个人的姿势拼成一次动作。

这里在其外面加一层时序锁定：

1. 未锁定时选面积最大的候选；
2. 已锁定时只认与上一帧目标框 IoU 达标的那个，别人再大也不换；
3. 目标这一帧没匹配上：保持沉默 ``lost_frames`` 帧，期间不输出任何人
   （宁可这一帧不判动作，也不要拿两个人的角度拼数）；
4. 确认丢失：连续 ``switch_frames`` 帧指向同一个新目标才接管，接管那一帧
   ``switched=True``，调用方据此作废进行中的动作窗口。

只依赖 numpy，可脱离摄像头与模型单测。
"""

from __future__ import annotations

import numpy as np


class Candidates:
    """一帧里所有"够格"的候选：原始数据、框、面积、严格档下标、可用下标。"""

    __slots__ = ("data", "corners", "areas", "strict", "keep")

    def __init__(self, data, corners, areas, strict, keep):
        self.data = data
        self.corners = corners
        self.areas = areas
        self.strict = strict
        self.keep = keep


def _to_numpy(value):
    return value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value, dtype=float)


def person_candidates(result, conf_thres=0.5, kp_conf=0.5, min_kp=8):
    """解析一帧结果为 :class:`Candidates`；拿不到对齐的框时返回 None（调用方兜底）。"""
    keypoints = getattr(result, "keypoints", None)
    data = getattr(keypoints, "data", None)
    if data is None or len(data) == 0:
        return None

    count = len(data)
    boxes = getattr(result, "boxes", None)
    xyxy = getattr(boxes, "xyxy", None) if boxes is not None else None
    if xyxy is None or len(xyxy) != count:
        return None

    corners = np.asarray(_to_numpy(xyxy), dtype=float).reshape(-1, 4)
    areas = (corners[:, 2] - corners[:, 0]) * (corners[:, 3] - corners[:, 1])

    conf = getattr(boxes, "conf", None)
    if conf is not None and len(conf) == count:
        confs = np.asarray(_to_numpy(conf), dtype=float)
    else:
        confs = np.ones(count, dtype=float)

    # 高置信关键点个数：真人通常有一批；海报 / 人影 / 杂物往往只有零星几个。
    kp_score = (np.asarray(_to_numpy(data[:, :, 2]), dtype=float) >= float(kp_conf)).sum(axis=1)

    strict = [int(i) for i in np.where((confs >= float(conf_thres))
                                       & (kp_score >= int(min_kp)))[0]]
    keep = strict
    if not keep:
        keep = [int(i) for i in np.where(confs >= float(conf_thres))[0]]
    if not keep:
        keep = [int(areas.argmax())]
    return Candidates(data, corners, areas, strict, keep)


def _fallback(result):
    """拿不到框时的兜底：退回置信度排序的第一个人（valid=False）。"""
    keypoints = getattr(result, "keypoints", None)
    data = getattr(keypoints, "data", None)
    if data is None or len(data) == 0:
        return None, None, 0, False
    return data[0].cpu().numpy(), None, len(data), False


def pick_person(result, conf_thres=0.5, kp_conf=0.5, min_kp=8):
    """每帧独立挑人（无时序锁定）。返回 (keypoints, box_area, count, valid)。"""
    cand = person_candidates(result, conf_thres, kp_conf, min_kp)
    if cand is None:
        return _fallback(result)
    index = int(max(cand.keep, key=lambda i: cand.areas[i]))
    valid = index in cand.strict
    return cand.data[index].cpu().numpy(), float(cand.areas[index]), len(cand.keep), valid


class PersonSelector:
    """在候选集里锁定同一个人，避免"检测顺序/大小一变就换人"。"""

    def __init__(self, iou_thresh=0.25, lost_frames=12, switch_frames=6):
        self.iou_thresh = float(iou_thresh)
        self.lost_frames = int(lost_frames)
        self.switch_frames = max(1, int(switch_frames))
        self.target = None
        self.miss = 0
        self._challenger = None
        self._streak = 0

    @staticmethod
    def _iou(a, b):
        x1 = max(float(a[0]), float(b[0]))
        y1 = max(float(a[1]), float(b[1]))
        x2 = min(float(a[2]), float(b[2]))
        y2 = min(float(a[3]), float(b[3]))
        iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
        area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def reset(self):
        self.target = None
        self.miss = 0
        self._challenger = None
        self._streak = 0

    def select(self, corners, keep):
        """返回 ``(index | None, switched)``；index 是候选里要用的那一行。"""
        if not keep:
            self.miss += 1
            if self.miss > self.lost_frames:
                self.target = None
            return None, False

        keep = list(keep)
        if self.target is None:
            index = int(max(keep, key=lambda i: self._area(corners[i])))
            self.target = np.asarray(corners[index], dtype=float).copy()
            self.miss = 0
            self._challenger = None
            self._streak = 0
            return index, False

        best = max(keep, key=lambda i: self._iou(self.target, corners[i]))
        if self._iou(self.target, corners[best]) >= self.iou_thresh:
            self.target = np.asarray(corners[best], dtype=float).copy()
            self.miss = 0
            self._challenger = None
            self._streak = 0
            return best, False

        # 目标这一帧没匹配上：先不换人，给遮挡 / 快速移动留余地
        self.miss += 1
        if self.miss <= self.lost_frames:
            return None, False

        cand = int(max(keep, key=lambda i: self._area(corners[i])))
        if (self._challenger is not None
                and self._iou(self._challenger, corners[cand]) >= self.iou_thresh):
            self._streak += 1
        else:
            self._streak = 1
        self._challenger = np.asarray(corners[cand], dtype=float).copy()
        if self._streak < self.switch_frames:
            return None, False

        self.target = np.asarray(corners[cand], dtype=float).copy()
        self._challenger = None
        self._streak = 0
        self.miss = 0
        return cand, True

    @staticmethod
    def _area(box):
        return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def pick_person_tracked(result, selector, conf_thres=0.5, kp_conf=0.5, min_kp=8):
    """pick_person + 时序锁定。返回 (keypoints, box_area, count, valid, switched)。"""
    cand = person_candidates(result, conf_thres, kp_conf, min_kp)
    if cand is None:
        keypoints, area, count, valid = _fallback(result)
        return keypoints, area, count, valid, False
    if selector is None:
        index = int(max(cand.keep, key=lambda i: cand.areas[i]))
        valid = index in cand.strict
        return (cand.data[index].cpu().numpy(), float(cand.areas[index]),
                len(cand.keep), valid, False)

    index, switched = selector.select(cand.corners, cand.keep)
    if index is None:
        return None, None, len(cand.keep), False, switched
    return (cand.data[index].cpu().numpy(), float(cand.areas[index]),
            len(cand.keep), index in cand.strict, switched)
