# -*- coding: utf-8 -*-
"""SCRFD-500M + MobileFaceNet(ArcFace) 流水线探针。

同一份代码在两端运行：
  * Jetson：--backend trt （tensorrt + pycuda，静态 shape 引擎）
  * PC    ：--backend ort （onnxruntime，CPU）
两端各自把检测结果和特征写进 JSON，再由 compare.py 逐项比对。
兼容 Python 3.6 / numpy 1.13（板上环境）。

用法：
  python face_pipeline.py --backend trt --det det.engine --rec rec.engine --out trt.json IMG...
  python face_pipeline.py --backend ort  --det det.onnx  --rec rec.onnx  --out ort.json IMG...
"""
from __future__ import print_function

import argparse
import json
import os
import time

import cv2
import numpy as np

ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)


# ---------------------------------------------------------------- 模型执行器
class TrtModel(object):
    """静态 shape 的 TensorRT 引擎（TRT 8.2 的旧绑定 API）。"""

    def __init__(self, path):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401  初始化 CUDA context
        self._cuda = cuda
        with open(path, "rb") as handle:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(handle.read())
        if self.engine is None:
            raise RuntimeError("engine load failed: " + path)
        self.context = self.engine.create_execution_context()
        self.input_idx = None
        self.output_idx = []
        for idx in range(self.engine.num_bindings):
            if self.engine.binding_is_input(idx):
                self.input_idx = idx
            else:
                self.output_idx.append(idx)
        self.input_shape = tuple(int(v) for v in self.engine.get_binding_shape(self.input_idx))
        self.output_shapes = [tuple(int(v) for v in self.engine.get_binding_shape(i))
                              for i in self.output_idx]
        self.dev = [None] * self.engine.num_bindings
        for idx in range(self.engine.num_bindings):
            if idx == self.input_idx:
                shape = self.input_shape
            else:
                shape = self.output_shapes[self.output_idx.index(idx)]
            self.dev[idx] = cuda.mem_alloc(max(1, int(np.prod(shape))) * 4)
        self.host_out = [np.empty(shape, dtype=np.float32) for shape in self.output_shapes]
        self.stream = cuda.Stream()
        self.bindings = [int(d) for d in self.dev]

    def run(self, tensor):
        cuda = self._cuda
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if tuple(tensor.shape) != self.input_shape:
            raise ValueError("input %s != engine %s" % (tensor.shape, self.input_shape))
        cuda.memcpy_htod_async(self.dev[self.input_idx], tensor, self.stream)
        self.context.execute_async_v2(bindings=self.bindings,
                                      stream_handle=self.stream.handle)
        for pos, idx in enumerate(self.output_idx):
            cuda.memcpy_dtoh_async(self.host_out[pos], self.dev[idx], self.stream)
        self.stream.synchronize()
        return [out.copy() for out in self.host_out]


class OrtModel(object):
    def __init__(self, path, threads=4):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def run(self, tensor):
        return self.sess.run(None, {self.input_name: tensor})


def load_model(backend, path):
    if backend == "trt":
        return TrtModel(path)
    return OrtModel(path)


# ---------------------------------------------------------------- 检测
def prep_det(frame, size):
    """保持宽高比缩放到 size×size 内，右下补 0；返回 (1,3,size,size) blob 和缩放比。"""
    h, w = frame.shape[:2]
    if h > w:
        nh = size
        nw = int(float(nh) * w / h)
    else:
        nw = size
        nh = int(float(nw) * h / w)
    scale = float(nh) / h
    det_img = np.zeros((size, size, 3), dtype=np.uint8)
    det_img[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(det_img, 1.0 / 128.0, (size, size),
                                 (127.5, 127.5, 127.5), swapRB=True)
    return blob, scale


def nms(boxes, scores, thresh=0.4):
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
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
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
        self.strides = tuple(strides)
        self.num_anchors = int(num_anchors)
        self._anchors = {}

    def _anchor(self, stride):
        """某个步长下的锚点中心 (x, y)，行序与模型输出一致。按步长缓存。"""
        if stride not in self._anchors:
            count = self.size // stride
            xs, ys = np.meshgrid(np.arange(count, dtype=np.float32),
                                 np.arange(count, dtype=np.float32))
            grid = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1) * stride
            if self.num_anchors > 1:
                grid = np.stack([grid] * self.num_anchors, axis=1).reshape(-1, 2)
            self._anchors[stride] = grid
        return self._anchors[stride]

    def _decode(self, outs):
        """outs: 9 个输出，按步长分成 3 组，每组 (score, bbox, kps)。

        不按位置硬编码「第几个是 score」：按数组形状识别（行数 = 锚点数 → 步长；
        列数 1 / 4 / 10 → score / bbox / kps）。
        实测 TensorRT 引擎的绑定顺序是按步长挨着排的：
            [score8, bbox8, kps8, score16, bbox16, kps16, score32, bbox32, kps32]
        而 ONNX 文件里声明的输出顺序不同，所以两端不能共用下标。
        """
        by_len = {}
        for out in outs:
            arr = np.asarray(out, dtype=np.float32)
            arr = arr.reshape(arr.shape[0], -1)
            by_len.setdefault(int(arr.shape[0]), []).append(arr)
        boxes, scores, kpss = [], [], []
        for stride in self.strides:
            anchor = self._anchor(stride)
            group = by_len.get(int(anchor.shape[0]))
            if not group or len(group) != 3:
                raise RuntimeError(
                    "步长 %d 的输出数量不对：%s" % (stride, [a.shape for a in group or []]))
            score = [a for a in group if a.shape[1] == 1]
            bbox = [a for a in group if a.shape[1] == 4]
            kps = [a for a in group if a.shape[1] == 10]
            if len(score) != 1 or len(bbox) != 1 or len(kps) != 1:
                raise RuntimeError("步长 %d 的输出列数不对：%s" % (
                    stride, [a.shape for a in group]))
            sc, bb, kp = score[0].reshape(-1), bbox[0] * stride, kps[0] * stride
            if sc.size != anchor.shape[0]:
                raise RuntimeError("步长 %d：score %d 个，anchor %d 个" % (
                    stride, sc.size, anchor.shape[0]))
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
        empty = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                 np.zeros((0, 5, 2), np.float32))
        if not boxes:
            return empty
        boxes = np.concatenate(boxes).astype(np.float32)
        scores = np.concatenate(scores).astype(np.float32)
        kpss = np.concatenate(kpss).astype(np.float32)
        keep = nms(boxes, scores, self.nms_thresh)
        return boxes[keep], scores[keep], kpss[keep]

    def detect(self, frame):
        """返回 (boxes, scores, kps, timing)；坐标已换算回原帧。"""
        timing = {}
        t0 = time.perf_counter()
        blob, scale = prep_det(frame, self.size)
        t1 = time.perf_counter()
        outs = self.model.run(blob)
        t2 = time.perf_counter()
        boxes, scores, kps = self._decode(outs)
        t3 = time.perf_counter()
        timing = {"prep_ms": (t1 - t0) * 1000.0, "infer_ms": (t2 - t1) * 1000.0,
                  "decode_ms": (t3 - t2) * 1000.0, "total_ms": (t3 - t0) * 1000.0}
        return boxes / scale, scores, kps / scale, timing


# ---------------------------------------------------------------- 识别
def similarity_transform(src, dst):
    """Umeyama 相似变换（旋转 + 均匀缩放 + 平移），返回 2x3 仿射矩阵：dst ≈ M·[src;1]。"""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = float(src.shape[0])
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean
    a = np.dot(dst_d.T, src_d) / n
    u, s, vt = np.linalg.svd(a)
    c = np.eye(2)
    if np.linalg.det(a) < 0:
        c[1, 1] = -1.0
    rot = np.dot(u, np.dot(c, vt))
    var = float((src_d ** 2).sum()) / n
    scale = float(s.sum()) / var if var > 1e-12 else 1.0
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = dst_mean - scale * np.dot(rot, src_mean)
    return m


class FaceRecognizer(object):
    def __init__(self, model, size=112):
        self.model = model
        self.size = int(size)

    def embed(self, frame, kps):
        """按 5 点关键点对齐后提特征；返回 (对齐后的图, L2 归一化的特征)。"""
        m = similarity_transform(kps, ARCFACE_DST)
        aligned = cv2.warpAffine(frame, m.astype(np.float32), (self.size, self.size),
                                 flags=cv2.INTER_LINEAR, borderValue=0.0)
        blob = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (self.size, self.size),
                                     (127.5, 127.5, 127.5), swapRB=True)
        feat = np.asarray(self.model.run(blob)[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feat))
        return aligned, feat / norm


# ---------------------------------------------------------------- 主流程
def bench(label, fn, n):
    for _ in range(3):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    print("%-34s mean %7.2f ms   median %7.2f ms   min %7.2f ms" % (
        label, float(arr.mean()), float(np.median(arr)), float(arr.min())))
    return float(arr.mean())


def draw(frame, boxes, scores):
    out = frame.copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(out, "%.2f" % float(score), (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="face pipeline probe")
    parser.add_argument("--backend", choices=("trt", "ort"), required=True)
    parser.add_argument("--det", required=True)
    parser.add_argument("--rec", required=True)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--thresh", type=float, default=0.5)
    parser.add_argument("--bench", type=int, default=30)
    parser.add_argument("--frame", default="640x480", help="先把图片缩成这个尺寸，模拟摄像头帧")
    parser.add_argument("--save-prefix", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("images", nargs="+")
    args = parser.parse_args(argv)

    fw, fh = [int(v) for v in args.frame.lower().split("x")]
    t0 = time.perf_counter()
    det = FaceDetector(load_model(args.backend, args.det), size=args.det_size, thresh=args.thresh)
    rec = FaceRecognizer(load_model(args.backend, args.rec))
    print("backend=%s load %.2f s" % (args.backend, time.perf_counter() - t0))

    result = {"backend": args.backend, "det_size": args.det_size, "thresh": args.thresh,
              "images": {}}
    det_timings = []
    last_frame, last_kps = None, None
    for index, path in enumerate(args.images):
        raw = cv2.imread(path)
        if raw is None:
            raise SystemExit("读不到图片：" + path)
        frame = cv2.resize(raw, (fw, fh), interpolation=cv2.INTER_AREA)
        boxes, scores, kps, timing = det.detect(frame)
        det_timings.append(timing)
        print("%s: %d face(s)  det %.1f ms (prep %.1f / infer %.1f / decode %.1f)" % (
            os.path.basename(path), len(boxes), timing["total_ms"], timing["prep_ms"],
            timing["infer_ms"], timing["decode_ms"]))
        faces = []
        for box, score, kp in zip(boxes, scores, kps):
            aligned, feat = rec.embed(frame, kp)
            faces.append({
                "bbox": [float(v) for v in box],
                "score": float(score),
                "kps": [[float(v) for v in row] for row in kp],
                "feat": [float(v) for v in feat],
            })
            print("   bbox=%s score=%.3f" % ([round(float(v), 1) for v in box], float(score)))
            if args.save_prefix:
                cv2.imwrite("%s_crop%d_%d.jpg" % (args.save_prefix, index, len(faces) - 1),
                            aligned)
        result["images"][os.path.basename(path)] = {"faces": faces}
        if args.save_prefix:
            cv2.imwrite("%s_annot%d.jpg" % (args.save_prefix, index),
                        draw(frame, boxes, scores))
        if len(boxes):
            last_frame, last_kps = frame, kps[int(np.argmax(scores))]

    print("--- single-stage timings ---")
    probe = np.zeros((fh, fw, 3), np.uint8)
    probe[:20, :20] = 255
    bench("det prep (640x480 frame)", lambda: prep_det(probe, args.det_size), args.bench)
    blob, _ = prep_det(probe, args.det_size)
    bench("det model.run", lambda: det.model.run(blob), args.bench)
    outs = det.model.run(blob)
    bench("det decode (no faces)", lambda: det._decode(outs), args.bench)
    if last_frame is not None:
        blob_r = cv2.dnn.blobFromImage(last_frame[:112, :112], 1.0 / 127.5, (112, 112),
                                       (127.5, 127.5, 127.5), swapRB=True)
        bench("rec align (warp)", lambda: similarity_transform(last_kps, ARCFACE_DST), args.bench)
        bench("rec model.run", lambda: rec.model.run(blob_r), args.bench)

        def pipeline():
            b, s, k, _ = det.detect(last_frame)
            for kp in k:
                rec.embed(last_frame, kp)

        bench("full pipeline (1 frame, %d face)" % last_kps.shape[0], pipeline, args.bench)
    n = float(max(1, len(det_timings)))
    print("det avg over images: %.1f ms" % (
        sum(t["total_ms"] for t in det_timings) / n))

    with open(args.out, "w") as handle:
        json.dump(result, handle)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
