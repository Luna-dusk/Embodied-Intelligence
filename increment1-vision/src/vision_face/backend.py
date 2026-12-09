# -*- coding: utf-8 -*-
"""模型执行器：TensorRT（Jetson）和 ONNX Runtime（PC）。

两个执行器接口相同：``run(tensor) -> [输出数组, ...]``，顺序与模型输出绑定一致。
前处理、后处理在 detect.py / recognize.py 里，两端共用。
"""

import os


class TrtModel(object):
    """静态 shape 的 TensorRT 引擎（TRT 8.2 的旧绑定 API）。"""

    kind = "tensorrt"

    def __init__(self, path):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401  初始化 CUDA context

        self._cuda = cuda
        self.path = path
        with open(path, "rb") as handle:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(handle.read())
        if self.engine is None:
            raise RuntimeError("TensorRT 引擎加载失败：{}".format(path))
        self.context = self.engine.create_execution_context()

        self.input_idx = None
        self.output_idx = []
        for idx in range(self.engine.num_bindings):
            if self.engine.binding_is_input(idx):
                self.input_idx = idx
            else:
                self.output_idx.append(idx)
        if self.input_idx is None or not self.output_idx:
            raise RuntimeError("引擎缺少输入或输出绑定：{}".format(path))

        self.input_shape = tuple(int(v) for v in
                                 self.engine.get_binding_shape(self.input_idx))
        if any(dim <= 0 for dim in self.input_shape):
            raise RuntimeError(
                "引擎的输入形状是动态的 {}。请用 scripts/build_engines.sh 重建，"
                "检测器要带 --shapes=input.1:1x3x640x640。".format(self.input_shape))
        self.output_shapes = []
        for idx in self.output_idx:
            shape = tuple(int(v) for v in self.engine.get_binding_shape(idx))
            if any(dim <= 0 for dim in shape):
                raise RuntimeError("输出形状未确定，请用静态 shape 建引擎：{}".format(path))
            self.output_shapes.append(shape)

        import numpy as np
        self._np = np
        self.dev = [None] * self.engine.num_bindings
        for idx in range(self.engine.num_bindings):
            if idx == self.input_idx:
                shape = self.input_shape
            else:
                shape = self.output_shapes[self.output_idx.index(idx)]
            self.dev[idx] = cuda.mem_alloc(max(1, int(np.prod(shape))) * 4)
        self.host_out = [np.empty(shape, dtype=np.float32)
                         for shape in self.output_shapes]
        self.stream = cuda.Stream()
        self.bindings = [int(ptr) for ptr in self.dev]

    def run(self, tensor):
        np = self._np
        cuda = self._cuda
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if tuple(tensor.shape) != self.input_shape:
            raise ValueError("输入形状 {} 与引擎的 {} 不符".format(
                tensor.shape, self.input_shape))
        cuda.memcpy_htod_async(self.dev[self.input_idx], tensor, self.stream)
        self.context.execute_async_v2(bindings=self.bindings,
                                      stream_handle=self.stream.handle)
        for pos, idx in enumerate(self.output_idx):
            cuda.memcpy_dtoh_async(self.host_out[pos], self.dev[idx], self.stream)
        self.stream.synchronize()
        return [out.copy() for out in self.host_out]


class OrtModel(object):
    """ONNX Runtime 执行器（PC 用，板上没有 onnxruntime）。"""

    kind = "onnxruntime"

    def __init__(self, path, threads=0):
        import onnxruntime as ort

        self.path = path
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(path, options)
        self.input_name = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        # 动态维度在 onnxruntime 里可能是字符串，比如 '?'
        self.input_shape = tuple(d if isinstance(d, int) else -1 for d in shape)

    def run(self, tensor):
        return self.sess.run(None, {self.input_name: tensor})


def load_model(path, backend="auto", threads=0):
    """按扩展名选执行器；backend 可以强制指定。"""
    if not path:
        raise RuntimeError("没有指定模型路径")
    ext = os.path.splitext(path)[1].lower()
    name = str(backend or "auto").lower()

    if name == "auto":
        name = "tensorrt" if ext == ".engine" else "onnxruntime"

    if name in ("tensorrt", "trt"):
        if ext != ".engine":
            raise RuntimeError(
                "TensorRT 后端需要 .engine 文件，不能直接用 ONNX：{}\n"
                "先在板子上运行 scripts/build_engines.sh 构建引擎。".format(path))
        if not os.path.exists(path):
            raise RuntimeError("找不到引擎：{}（先运行 scripts/build_engines.sh）".format(path))
        return TrtModel(path)

    if name in ("onnxruntime", "onnx", "ort"):
        if ext != ".onnx":
            raise RuntimeError("ONNX Runtime 后端需要 .onnx 文件：{}".format(path))
        if not os.path.exists(path):
            raise RuntimeError("找不到模型：{}（先运行 scripts/fetch_models.sh）".format(path))
        return OrtModel(path, threads=threads)

    raise ValueError("未知后端：{}（可选 auto / tensorrt / onnxruntime）".format(backend))
