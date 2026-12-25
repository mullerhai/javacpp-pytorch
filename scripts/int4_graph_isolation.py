#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""决定性实验：把 int4 模型里的 MatMulNBits 换回普通 MatMul。

如果换回普通 MatMul 后，int4 模型的 logits 和 fp32 模型一致
-> 说明**图结构正确**，问题在 ORT 消费 B_q 的方式。
如果不一致
-> 说明 **int4 导出的图结构和 fp32 导出不一样**（导出路径有 bug）。

同时统计两个图里所有中间张量的 dtype，检查 fp16/fp32 混用。

用法
----
    python3 scripts/int4_graph_isolation.py <int4.onnx> <fp32.onnx>
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


def deq(B_q, scales, K, N, block, bits=4):
    k_blocks = K // block
    blob = block * bits // 8
    w = np.zeros((K, N), dtype=np.float32)
    for n in range(N):
        for b in range(k_blocks):
            sc = scales[n * k_blocks + b]
            for k in range(block):
                byte = int(B_q[n, b, k // 2])
                vi = (byte >> (4 * (k % 2))) & 0x0F
                w[b * block + k, n] = (vi - 8) * sc
    return w


def dtype_survey(graph, label):
    """统计图里所有 Cast 节点的 to 属性 + 输入输出 dtype。"""
    casts = {}
    for n in graph.node:
        if n.op_type == "Cast":
            to = None
            for a in n.attribute:
                if a.name == "to":
                    to = a.i
            casts[to] = casts.get(to, 0) + 1
    print(f"  [{label}] Cast 目标类型统计:")
    for t, c in sorted(casts.items(), key=lambda x: -x[1]):
        print(f"      -> {TensorProto.DataType.Name(t)}: {c}")
    return casts


def main():
    int4_path, fp32_path = sys.argv[1], sys.argv[2]

    print("=" * 72)
    print("int4 图结构隔离实验")
    print("=" * 72)

    # ---- 1. dtype 调查 --------------------------------------------------
    m4 = onnx.load(int4_path, load_external_data=False)
    mf = onnx.load(fp32_path, load_external_data=False)
    dtype_survey(m4.graph, "int4")
    dtype_survey(mf.graph, "fp32")

    # ---- 2. 把 MatMulNBits 换成 MatMul（用反量化权重）--------------------
    m4b = onnx.load(int4_path, load_external_data=True)
    g = m4b.graph
    inits = {i.name: i for i in g.initializer}

    new_nodes = []
    n_conv = 0
    for node in g.node:
        if node.op_type != "MatMulNBits":
            new_nodes.append(node)
            continue
        attrs = {a.name: a.i for a in node.attribute
                 if a.type == onnx.AttributeProto.INT}
        K, N, block, bits = attrs["K"], attrs["N"], attrs["block_size"], attrs["bits"]

        B_q = numpy_helper.to_array(inits[node.input[1]])
        scales = numpy_helper.to_array(inits[node.input[2]])
        w = deq(B_q, scales, K, N, block, bits)

        wname = f"{node.name}_deq_w"
        new_nodes.append(helper.make_node(
            "MatMul", [node.input[0], wname], [node.output[0]],
            name=f"{node.name}_MatMul"))
        # 新增 initializer
        g.initializer.append(numpy_helper.from_array(w, wname))
        n_conv += 1

    del g.node[:]
    g.node.extend(new_nodes)
    print(f"\n  已把 {n_conv} 个 MatMulNBits 换成 MatMul（反量化权重）")

    tmp_path = int4_path.replace(".onnx", "_graphisotest.onnx")
    onnx.save(m4b, tmp_path, save_as_external_data=False)

    # ---- 3. 跑三个模型对比 ----------------------------------------------
    ids = np.zeros((1, 7), dtype=np.int64)
    ids[0] = 1

    so = ort.SessionOptions()
    so.log_severity_level = 3

    print("\n  运行中 ...")
    outs = {}
    for label, path in (("fp32", fp32_path), ("int4(原样)", int4_path),
                        ("int4(换回MatMul)", tmp_path)):
        try:
            s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            inp = s.get_inputs()[0].name
            out = s.get_outputs()[0].name
            y = s.run([out], {inp: ids})[0]
            outs[label] = y
            print(f"    {label:20s} argmax={y[0, -1].argmax():6d}  "
                  f"max|y|={np.abs(y).max():.3f}")
        except Exception as e:
            print(f"    {label:20s} 失败: {str(e)[:120]}")

    if "fp32" in outs and "int4(换回MatMul)" in outs:
        d = np.abs(outs["fp32"] - outs["int4(换回MatMul)"]).max()
        same = np.array_equal(outs["fp32"].argmax(-1),
                              outs["int4(换回MatMul)"].argmax(-1))
        print(f"\n  fp32 vs int4(换回MatMul): maxAbsDiff={d:.6f}  argmax一致={same}")
        if d < 1e-2:
            print("  => 图结构正确 ✅  问题在 ORT 消费 B_q 的方式")
        else:
            print("  => 图结构有差异 ❌  问题在 int4 导出路径")

    if "fp32" in outs and "int4(原样)" in outs:
        d = np.abs(outs["fp32"] - outs["int4(原样)"]).max()
        print(f"  fp32 vs int4(原样):     maxAbsDiff={d:.6f}")


if __name__ == "__main__":
    main()
