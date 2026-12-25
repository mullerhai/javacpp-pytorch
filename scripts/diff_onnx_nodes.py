#!/usr/bin/env python3
"""逐算子对比 ONNX Runtime 与 PyTorch 参考实现，定位数值偏差根因。

用法:
    python3 scripts/diff_onnx_nodes.py <model.onnx> <input.npz> <ref.npz>

<ref.npz> 里每个 key 是图内节点的输出名，value 是参考实现算出的 numpy 数组。
脚本会把图内所有中间节点暴露成图输出，跑 ORT，逐个比对。
"""
import sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, shape_inference


def expose_all(model):
    """把图内所有节点输出暴露成图输出（类型用 shape inference 推断）。"""
    try:
        inferred = shape_inference.infer_shapes(model)
        vi = {v.name: v for v in inferred.graph.value_info}
    except Exception:
        vi = {}

    g = model.graph
    existing = {o.name for o in g.output}
    added = []
    for n in g.node:
        for o in n.output:
            if o in existing:
                continue
            if o in vi:
                g.output.append(helper.make_tensor_value_info(
                    o, vi[o].type.tensor_type.elem_type, None))
            else:
                g.output.append(helper.make_tensor_value_info(
                    o, onnx.TensorProto.FLOAT, None))
            existing.add(o)
            added.append(o)
    return added


def main():
    onnx_path, inp_npz, ref_npz = sys.argv[1:4]

    model = onnx.load(onnx_path)
    data = np.load(inp_npz)
    feeds = {k: data[k] for k in data.files}

    expose_all(model)
    tmp = onnx_path + ".probe.onnx"
    onnx.save(model, tmp)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(tmp, so, providers=['CPUExecutionProvider'])
    vals = sess.run(None, feeds)
    onames = [o.name for o in sess.get_outputs()]
    ortvals = dict(zip(onames, vals))

    ref = np.load(ref_npz)
    print("=== 逐节点对比（参考=PyTorch 实现, 对比=ONNX Runtime）===")
    worst = []
    for k in ref.files:
        if k not in ortvals:
            print(f"  {k}: 图输出里没有")
            continue
        a = np.asarray(ref[k], dtype=np.float64)
        b = np.asarray(ortvals[k], dtype=np.float64)
        if a.shape != b.shape:
            print(f"  {k}: 形状不同 {a.shape} vs {b.shape}")
            continue
        d = float(np.abs(a - b).max())
        worst.append((d, k))
        print(f"  {k}: maxdiff = {d:.6e}")
    print("\n=== 偏差最大的 3 个节点 ===")
    for d, k in sorted(worst, reverse=True)[:3]:
        print(f"  {k}: {d:.6e}")


if __name__ == '__main__':
    main()
