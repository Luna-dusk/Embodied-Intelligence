# -*- coding: utf-8 -*-
"""ONNX Runtime 推理后端（需要 onnxruntime；Jetson 上可先用于验证后处理）。"""

import numpy as np

from .postprocess import decode_pose, letterbox


class OnnxBackend(object):
    name = "onnxruntime"

    def __init__(self, model_path, imgsz=640, providers=None):
        import onnxruntime as ort
        self.model_path = model_path
        self.imgsz = int(imgsz or 640)
        if providers is None:
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                         if p in available] or available
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        # 静态导出的模型以输入 shape 为准；避免 --imgsz 与模型不一致时崩掉
        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0:
            self.imgsz = int(shape[3])

    def predict(self, frame, imgsz=None):
        size = int(self.imgsz)
        img, ratio, pad_w, pad_h = letterbox(frame, size)
        tensor = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: np.ascontiguousarray(tensor)})[0]
        return decode_pose(output, conf_thres=0.35, iou_thres=0.45,
                           ratio=ratio, pad_w=pad_w, pad_h=pad_h,
                           orig_shape=frame.shape)

    def fallback_cpu(self):
        pass
