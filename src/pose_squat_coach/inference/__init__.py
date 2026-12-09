# -*- coding: utf-8 -*-
"""推理后端工厂。

``runtime.backend``：
* ``auto``        先试 ultralytics，再试 onnxruntime，最后试 TensorRT
* ``ultralytics`` 需要 PyTorch（Windows / 带 GPU 的 Linux PC）
* ``onnx``        需要 onnxruntime
* ``tensorrt``    需要 TensorRT + pycuda（Jetson）
"""

import os

# __file__ 在 src/pose_squat_coach/inference/ 下，往上三层才是仓库根目录
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(_MODULE_DIR)))


def _resolve(path):
    if not path:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT_DIR, path)


def create_backend(cfg, model_path=None, imgsz=640, device=None):
    runtime = cfg.get("runtime") or {}
    model_cfg = cfg.get("model") or {}
    name = str(runtime.get("backend") or "auto").lower()
    size = int(imgsz or runtime.get("imgsz") or 640) or 640

    errors = []

    def _try(label, factory):
        try:
            return factory()
        except Exception as exc:  # noqa: BLE001 记录后继续试下一个后端
            errors.append("{}: {}".format(label, exc))
            return None

    if name in ("auto", "ultralytics"):
        from .ultralytics_backend import UltralyticsBackend
        pt_path = _resolve(model_path or model_cfg.get("path") or "yolov8n-pose.pt")
        backend = _try("ultralytics", lambda: UltralyticsBackend(pt_path, device))
        if backend is not None:
            return backend
        if name == "ultralytics":
            raise RuntimeError("; ".join(errors))

    if name in ("auto", "onnx", "onnxruntime"):
        path = _resolve(model_cfg.get("onnx_path") or model_path)
        if path and os.path.exists(path):
            from .onnx_backend import OnnxBackend
            backend = _try("onnxruntime", lambda: OnnxBackend(path, size))
            if backend is not None:
                return backend
        else:
            errors.append("onnx: 找不到模型 {}".format(path))
        if name in ("onnx", "onnxruntime"):
            raise RuntimeError("; ".join(errors))

    if name in ("auto", "tensorrt", "trt"):
        path = _resolve(model_cfg.get("engine_path") or model_cfg.get("onnx_path"))
        if path and os.path.exists(path):
            from .tensorrt_backend import TensorRTBackend
            backend = _try("tensorrt", lambda: TensorRTBackend(path, size))
            if backend is not None:
                return backend
        else:
            errors.append("tensorrt: 找不到引擎 {}".format(path))
        if name in ("tensorrt", "trt"):
            raise RuntimeError("; ".join(errors))

    raise RuntimeError("没有可用的推理后端：" + "；".join(errors))
