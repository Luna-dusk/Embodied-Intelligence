# -*- coding: utf-8 -*-
"""ultralytics 推理后端（Windows / 有 PyTorch 的 Linux PC）。"""


class UltralyticsBackend(object):
    name = "ultralytics"

    def __init__(self, model_path, device=None):
        from ultralytics import YOLO
        self.model_path = model_path
        self.device = device
        self.model = YOLO(model_path)
        if device:
            self.model.to(device)

    def predict(self, frame, imgsz=640):
        kwargs = {"verbose": False}
        if imgsz:
            kwargs["imgsz"] = int(imgsz)
        if self.device:
            kwargs["device"] = self.device
        return self.model.predict(frame, **kwargs)[0]

    def fallback_cpu(self):
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        from ultralytics import YOLO
        self.model = YOLO(self.model_path).to("cpu")
        self.device = "cpu"
