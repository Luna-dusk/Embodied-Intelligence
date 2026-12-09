# -*- coding: utf-8 -*-
"""检测解码测试：锚点位置、两种输出顺序、坐标换算。

用假的模型（给定输出）跑解码，不需要真的引擎。
"""

import numpy as np

from vision_face.detect import FaceDetector, prep_det

INPUT = 64  # 64 能被 8/16/32 整除，锚点数少，好算


class FakeModel(object):
    input_shape = (1, 3, INPUT, INPUT)

    def __init__(self, outs):
        self.outs = outs

    def run(self, blob):
        return self.outs


def make_outputs(score_at=None, bbox_delta=(1.0, 1.0, 1.0, 1.0), stride=8):
    """生成 9 个输出。score_at = (x 格, y 格, 第几个锚点)。

    返回按「步长分组」排的列表：[s8,b8,k8, s16,b16,k16, s32,b32,k32]。
    """
    outs = []
    for s in (8, 16, 32):
        fh = fw = INPUT // s
        count = fh * fw * 2
        score = np.zeros((count, 1), np.float32)
        bbox = np.zeros((count, 4), np.float32)
        kps = np.zeros((count, 10), np.float32)
        if s == stride and score_at is not None:
            gx, gy, anchor_id = score_at
            index = (gy * fw + gx) * 2 + anchor_id
            score[index, 0] = 0.9
            bbox[index] = np.array(bbox_delta, np.float32)
        outs.extend([score, bbox, kps])
    return outs


def test_anchor_centers_and_scale_back():
    # 步长 8、格点 (3, 2) → 中心 (24, 16)；偏移 1 格 = 8 px
    det = FaceDetector(FakeModel(make_outputs(score_at=(3, 2, 0))),
                       size=INPUT, thresh=0.5)
    frame = np.zeros((INPUT, INPUT, 3), np.uint8)
    result = det.detect(frame)
    assert len(result) == 1
    box = result.boxes[0]
    assert np.allclose(box, [16, 8, 32, 24], atol=1e-4)
    assert np.allclose(result.scores[0], 0.9, atol=1e-6)
    # 关键点偏移全 0 → 每个关键点都在锚点中心
    assert np.allclose(result.kps[0], [[24, 16]] * 5, atol=1e-4)


def test_second_anchor_slot_maps_to_same_grid_cell():
    det = FaceDetector(FakeModel(make_outputs(score_at=(3, 2, 1))),
                       size=INPUT, thresh=0.5)
    result = det.detect(np.zeros((INPUT, INPUT, 3), np.uint8))
    assert np.allclose(result.boxes[0], [16, 8, 32, 24], atol=1e-4)


def test_output_order_does_not_matter():
    """TensorRT 和 ONNX 的输出顺序不同，解码结果必须一致。"""
    by_stride = make_outputs(score_at=(3, 2, 0))
    by_type = [by_stride[0], by_stride[3], by_stride[6],
               by_stride[1], by_stride[4], by_stride[7],
               by_stride[2], by_stride[5], by_stride[8]]
    frame = np.zeros((INPUT, INPUT, 3), np.uint8)
    a = FaceDetector(FakeModel(by_stride), size=INPUT, thresh=0.5).detect(frame)
    b = FaceDetector(FakeModel(by_type), size=INPUT, thresh=0.5).detect(frame)
    assert np.allclose(a.boxes, b.boxes)
    assert np.allclose(a.kps, b.kps)
    assert np.allclose(a.scores, b.scores)


def test_low_score_is_filtered():
    outs = make_outputs(score_at=(3, 2, 0))
    det = FaceDetector(FakeModel(outs), size=INPUT, thresh=0.95)
    assert len(det.detect(np.zeros((INPUT, INPUT, 3), np.uint8))) == 0


def test_prep_det_keeps_aspect_and_pads():
    frame = np.zeros((480, 640, 3), np.uint8)
    blob, scale = prep_det(frame, INPUT, INPUT)
    assert blob.shape == (1, 3, INPUT, INPUT)
    assert abs(scale - INPUT / 640.0) < 1e-9


def test_box_scales_back_to_original_frame():
    # 图片 128×64，输入 64×64：缩放比 0.5；解码得到的框要乘 2 回到原图
    det = FaceDetector(FakeModel(make_outputs(score_at=(3, 2, 0))),
                       size=INPUT, thresh=0.5)
    result = det.detect(np.zeros((64, 128, 3), np.uint8))
    assert np.allclose(result.boxes[0], [32, 16, 64, 48], atol=1e-4)
