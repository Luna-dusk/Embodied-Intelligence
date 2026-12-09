# -*- coding: utf-8 -*-
"""TensorRT 推理后端（Jetson Nano / JetPack 4.6）。

依赖：JetPack 自带的 TensorRT Python 绑定 + pycuda。
引擎先用 ``trtexec`` 从 ONNX 构建（见 scripts/build_engine.sh），
本模块只负责加载引擎、前处理、执行和复用后处理。
"""

import os

import numpy as np

from .postprocess import decode_pose, letterbox


class TensorRTBackend(object):
    name = "tensorrt"

    def __init__(self, engine_path, imgsz=640):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401  初始化 CUDA context

        self.imgsz = int(imgsz or 640)
        self.engine_path = engine_path
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as handle:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(handle.read())
        if self.engine is None:
            raise RuntimeError("TensorRT 引擎加载失败：{}".format(engine_path))
        self.context = self.engine.create_execution_context()

        self.input_idx = None
        self.output_idx = None
        for idx in range(self.engine.num_bindings):
            if self.engine.binding_is_input(idx):
                self.input_idx = idx
            else:
                self.output_idx = idx
        if self.input_idx is None or self.output_idx is None:
            raise RuntimeError("TensorRT 引擎缺少输入/输出绑定")

        shape = tuple(self.engine.get_binding_shape(self.input_idx))
        if any(dim <= 0 for dim in shape):
            shape = (1, 3, self.imgsz, self.imgsz)
            self.context.set_binding_shape(self.input_idx, shape)
        self.input_shape = tuple(shape)
        if len(self.input_shape) == 4 and self.input_shape[3] > 0:
            self.imgsz = int(self.input_shape[3])   # 以引擎的静态输入为准
        self.output_shape = tuple(self.context.get_binding_shape(self.output_idx))
        if any(dim <= 0 for dim in self.output_shape):
            raise RuntimeError("TensorRT 输出形状未确定，请用静态 shape 构建引擎")

        self.input_size = int(np.prod(self.input_shape))
        self.output_size = int(np.prod(self.output_shape))
        self.d_input = cuda.mem_alloc(self.input_size * 4)
        self.d_output = cuda.mem_alloc(self.output_size * 4)
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_idx] = int(self.d_input)
        self.bindings[self.output_idx] = int(self.d_output)
        self.stream = cuda.Stream()

    def predict(self, frame, imgsz=None):
        size = int(self.imgsz)
        img, ratio, pad_w, pad_h = letterbox(frame, size)
        tensor = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(tensor)

        import pycuda.driver as cuda
        cuda.memcpy_htod_async(self.d_input, tensor, self.stream)
        self.context.execute_async_v2(bindings=self.bindings,
                                      stream_handle=self.stream.handle)
        output = np.empty(self.output_shape, dtype=np.float32)
        cuda.memcpy_dtoh_async(output, self.d_output, self.stream)
        self.stream.synchronize()

        return decode_pose(output, conf_thres=0.35, iou_thres=0.45,
                           ratio=ratio, pad_w=pad_w, pad_h=pad_h,
                           orig_shape=frame.shape)

    def fallback_cpu(self):
        raise RuntimeError("TensorRT 后端没有 CPU 回退，请降低 imgsz 或改用 onnx 后端")
