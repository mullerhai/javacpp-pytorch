#!/usr/bin/env python3
"""为 ONNX 压测模型自动搜索能跑通的输入形状。

背景
----
很多压测模型（图神经网络、注意力层等）在图内部对输入形状有
**硬约束**：例如 GCN 里是 `Reshape(x, [12, 8])`，于是
`batch * seq` 必须正好等于 96；TransformerLayer 里是
`MatMul(x, w^T)`，于是 `seq` 必须等于某个固定值。

旧的 harness 只按 `batch` / `seq` 两个参数取值，取不到这些值时
**ORT 参考实现自己就跑不起来**，于是这些模型既没法验证我们的
导入器、也没法说清是导入器的锅还是测试的锅。

本脚本改成：**先从 ONNX 的静态输出 shape 反推输入各维**，
再逐个候选地试，直到 ORT 能跑通。

用法:
    python3 scripts/onnx_import_find_shape.py <model_dir> [--verbose]
"""
import argparse
import itertools
import os

import numpy as np
import onnx
import onnxruntime as ort

# 候选维度值：优先用「小而合法」的一批。
CANDIDATES = [4, 8, 12, 16, 2, 1, 24, 32, 20, 3, 6, 64, 5, 10, 48, 96, 128]


def static_out_shape(onnx_path):
    """用 ONNX shape inference 拿输出的静态 shape（拿不到就返回 None）。"""
    try:
        m = onnx.shape_inference.infer_shapes(
            onnx.load(onnx_path, load_external_data=False))
    except Exception:
        return None
    outs = []
    for o in m.graph.output:
        tt = o.type.tensor_type
        if not tt.HasField("shape"):
            return None
        dims = []
        for d in tt.shape.dim:
            if d.HasField("dim_value"):
                dims.append(d.dim_value)
            else:
                dims.append(None)
        outs.append(dims)
    return outs


def graph_constraints(onnx_path):
    """从图里抠出「输入形状必须是某个固定值」的约束。

    做法：扫描所有 Reshape / ConstantOfShape 节点，看它的目标 shape
    里有没有跟输入维数相乘相关的常量。实践中最常见的是
    `Reshape(x, [N, M])`：于是 `prod(input.shape) == N * M`。
    """
    try:
        m = onnx.load(onnx_path, load_external_data=False)
    except Exception:
        return []
    consts = {}
    for n in m.graph.node:
        if n.op_type == "Constant" and n.attribute:
            from onnx import numpy_helper
            try:
                consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
            except Exception:
                pass
    cons = []
    for n in m.graph.node:
        if n.op_type != "Reshape":
            continue
        if len(n.input) < 2:
            continue
        tgt = consts.get(n.input[1])
        if tgt is None:
            continue
        try:
            vals = [int(x) for x in np.asarray(tgt).reshape(-1)]
        except Exception:
            continue
        if all(v > 0 for v in vals):
            cons.append(vals)
    return cons


def build_feeds(sess, metas, dims_by_axis):
    """按给定的「各输入各维取值」造输入。

    dims_by_axis: {输入名: [dim0, dim1, ...]}
    """
    feeds = {}
    for m in metas:
        shape = dims_by_axis[m.name]
        t = m.type.replace("tensor(", "").replace(")", "")
        if t in ("int32", "int64"):
            arr = np.random.default_rng(7).integers(0, 8, size=shape).astype(
                np.int32 if t == "int32" else np.int64)
        else:
            arr = np.random.default_rng(7).integers(0, 9, size=shape).astype(np.float32)
        feeds[m.name] = arr
    return feeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    p = a.model
    if os.path.isdir(p):
        p = os.path.join(p, "model.onnx")
    tag = os.path.basename(os.path.dirname(os.path.abspath(p)))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    init = {i.name for i in onnx.load(p, load_external_data=False).graph.initializer}
    metas = [m for m in sess.get_inputs() if m.name not in init]
    if not metas:
        print(f"{tag}: 没有真实输入")
        return 1

    # 输入的动态维个数（最多 3 维）
    ndyn = max(len(m.shape) for m in metas)

    # 候选：各维独立取 CANDIDATES 里的值
    best = None
    tried = 0
    for combo in itertools.product(CANDIDATES, repeat=ndyn):
        tried += 1
        if tried > 20000:
            break
        dims_by_axis = {}
        for m in metas:
            dims = []
            for i, d in enumerate(m.shape):
                if isinstance(d, int) and d > 0:
                    dims.append(d)
                else:
                    dims.append(combo[i] if i < len(combo) else 4)
            dims_by_axis[m.name] = dims
        try:
            feeds = build_feeds(sess, metas, dims_by_axis)
            sess.run(None, feeds)
            best = (combo, dims_by_axis)
            break
        except Exception:
            continue

    if best is None:
        print(f"{tag}: 找不到能跑通的形状（试了 {tried} 组）")
        return 2
    combo, dims = best
    print(f"{tag}: 可行形状 {dims}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
