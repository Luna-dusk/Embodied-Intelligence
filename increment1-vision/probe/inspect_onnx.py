# -*- coding: utf-8 -*-
"""打印 ONNX 模型的 opset、输入输出和算子清单（只读，不执行模型）。

用法：python3 -I inspect_onnx.py <model.onnx> [...]
"""
from __future__ import print_function

import collections
import sys


def main(paths):
    import onnx
    from onnx import shape_inference

    for path in paths:
        model = onnx.load(path)
        graph = model.graph
        opsets = [(o.domain or "ai.onnx", o.version) for o in model.opset_import]
        print("=" * 70)
        print(path)
        print("ir_version=%s producer=%s opset=%s" % (
            model.ir_version, model.producer_name, opsets))
        print("nodes=%d initializers=%d" % (len(graph.node), len(graph.initializer)))

        def desc(value_info):
            t = value_info.type.tensor_type
            dims = []
            for d in t.shape.dim:
                dims.append(d.dim_value if d.HasField("dim_value") else d.dim_param)
            return "%s %s%s" % (
                value_info.name, onnx.TensorProto.DataType.Name(t.elem_type), dims)

        print("inputs : %s" % [desc(v) for v in graph.input])
        print("outputs: %s" % [desc(v) for v in graph.output])

        ops = collections.Counter(n.op_type for n in graph.node)
        print("ops    : %s" % ", ".join("%s x%d" % kv for kv in sorted(ops.items())))

        try:
            inferred = shape_inference.infer_shapes(model, strict_mode=False)
            outs = [desc(v) for v in inferred.graph.value_info]
            print("intermediate tensors with shape: %d / %d" % (len(outs), len(graph.value_info)))
        except Exception as exc:  # noqa: BLE001 只做诊断，推断失败不算错误
            print("shape inference failed: %r" % (exc,))

        # TensorRT 8.2 可能不支持的算子，单独点名方便看
        watch = {"Resize", "Upsample", "Range", "Expand", "ScatterND", "GatherND",
                 "NonMaxSuppression", "TopK", "Slice", "ReduceMean", "Softmax",
                 "Where", "Clip", "Pad", "ConstantOfShape", "Einsum"}
        flagged = {}
        for n in graph.node:
            if n.op_type in watch:
                info = [i for i in n.input]
                attrs = {}
                for a in n.attribute:
                    attrs[a.name] = onnx.helper.get_attribute_value(a)
                flagged.setdefault(n.op_type, []).append((n.name, info[:3], attrs))
        for op, items in sorted(flagged.items()):
            for name, ins, attrs in items[:2]:
                print("  watch %-14s %-28s in=%s attrs=%s" % (op, name, ins, attrs))
            if len(items) > 2:
                print("  watch %-14s ... 共 %d 处" % (op, len(items)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
