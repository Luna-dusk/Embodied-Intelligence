# -*- coding: utf-8 -*-
"""比对两份 face_pipeline.py 输出：框、分数、关键点的差异，以及两端特征向量的余弦相似度。

用途：确认板上的 TensorRT FP16 引擎和 PC 上的 ONNX Runtime 给出同样的结果。
每次换模型或重建引擎后都应该重跑一次。

用法：python3 compare.py <A.json> <B.json>
依赖：numpy。兼容 Python 3.6。
"""
from __future__ import print_function

import json
import sys

import numpy as np


def main(a_path, b_path):
    a = json.load(open(a_path))
    b = json.load(open(b_path))
    print("A =", a["backend"], " B =", b["backend"])
    for name in sorted(set(a["images"]) & set(b["images"])):
        fa, fb = a["images"][name]["faces"], b["images"][name]["faces"]
        print("%s: A %d face(s), B %d face(s)" % (name, len(fa), len(fb)))
        for i, (x, y) in enumerate(zip(fa, fb)):
            bb = np.abs(np.array(x["bbox"]) - np.array(y["bbox"]))
            kk = np.abs(np.array(x["kps"]) - np.array(y["kps"]))
            cx = np.array(x["feat"])
            cy = np.array(y["feat"])
            print("  face %d: bbox max diff %.3f px, kps max diff %.3f px, score %.4f vs %.4f" % (
                i, bb.max(), kk.max(), x["score"], y["score"]))
            print("          feat dim %d, cos(A,B) = %.6f, max abs diff %.4f" % (
                cx.size, float(np.dot(cx, cy)), float(np.abs(cx - cy).max())))
        if len(fa) >= 2:
            c = float(np.dot(np.array(fa[0]["feat"]), np.array(fa[1]["feat"])))
            print("  (backend A) cos(face0, face1) = %.4f" % c)
            print("  注意：脚本不知道这两张脸是不是同一个人，这个数要自己对照图片解释。")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
