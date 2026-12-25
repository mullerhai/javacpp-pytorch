#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Python 的 ONNX Runtime 加载并推理 INT4 (MatMulNBits) 导出的模型。

用途
----
Java 侧的 ORT 与 Python 侧的 ORT 是**两个不同的实现**（不同版本、不同
provider）。任何「图本身有问题」的错误（算子不支持、布局不对、量化
参数不对），都应该在 Python 侧先暴露出来 —— 这样能把「导出器的错」
和「Java 胶水层的错」分开。

本脚本做三件事：
  1. 静态检查：图里有没有 MatMulNBits、opset 是不是 21、权重布局对不对；
  2. 动态推理：变长 prompt 跑一遍，验证 dynamic axes 真的生效；
  3. 数值比对：和 fp32 导出模型比 logits（int4 有量化误差，看量级 + argmax）。

用法
----
    python3 scripts/verify_onnx_int4.py \
        --model models/Qwen__Qwen2.5-0.5B-Instruct/export/onnx/qwen2_5_0_5b_int4.onnx \
        --ref   models/Qwen__Qwen2.5-0.5B-Instruct/export/onnx/qwen2_5_0_5b_fp32.onnx
"""

import argparse
import os
import sys

import numpy as np

try:
    import onnx
except ImportError:
    print("!! 需要 onnx：pip install onnx")
    sys.exit(2)

try:
    import onnxruntime as ort
except ImportError:
    print("!! 需要 onnxruntime：pip install onnxruntime")
    sys.exit(2)


def log(msg):
    print(msg, flush=True)


def inspect_graph(path):
    """静态检查：算子分布 + MatMulNBits 的参数与权重形状。"""
    log("=== 1. 静态检查（图结构） ===")
    log(f"  文件: {path}")
    log(f"  大小: {os.path.getsize(path) / 1024 / 1024:.1f} MB")

    m = onnx.load(path, load_external_data=False)
    g = m.graph

    opsets = {o.domain or "": o.version for o in m.opset_import}
    log(f"  opset: {opsets}")
    log(f"  ir_version: {m.ir_version}")

    from collections import Counter
    counts = Counter(n.op_type for n in g.node)
    total = sum(counts.values())
    log(f"  节点总数: {total}")
    log(f"  MatMulNBits: {counts.get('MatMulNBits', 0)}")
    log(f"  MatMul:      {counts.get('MatMul', 0)}")
    log(f"  Cast:        {counts.get('Cast', 0)}")
    log(f"  Transpose:   {counts.get('Transpose', 0)}")

    # MatMulNBits 的输入 / 属性
    inits = {i.name: i for i in g.initializer}
    nb = [n for n in g.node if n.op_type == "MatMulNBits"]
    if nb:
        n = nb[0]
        attrs = {a.name: a.i for a in n.attribute if a.type == onnx.AttributeProto.INT}
        log(f"  示例 MatMulNBits: {n.name}")
        log(f"    属性: {attrs}")
        for inp in n.input:
            if inp in inits:
                init = inits[inp]
                log(f"    权重 {inp}: dims={list(init.dims)} dtype={init.data_type}"
                    f" external={bool(init.external_data)}")
            else:
                log(f"    输入 {inp}: (非 initializer)")

    # 动态轴检查
    log("  图输入/输出:")
    for vi in list(g.input) + list(g.output):
        tt = vi.type.tensor_type
        dims = []
        for d in tt.shape.dim:
            dims.append(d.dim_param if d.HasField("dim_param") else d.dim_value)
        log(f"    {vi.name}: {dims}")

    return counts.get("MatMulNBits", 0), counts.get("MatMul", 0)


def run_inference(path, lengths=(7, 15, 31)):
    """动态推理：变长 prompt，验证 dynamic axes 真的生效。"""
    log("")
    log("=== 2. 动态推理（变长 prompt） ===")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    log(f"  输入: {in_name}  输出: {out_name}")

    results = {}
    for T in lengths:
        ids = np.zeros((1, T), dtype=np.int64)
        ids[0] = 1
        try:
            out = sess.run([out_name], {in_name: ids})[0]
            log(f"  T={T:3d} -> shape={out.shape} dtype={out.dtype}  OK")
            results[T] = out
        except Exception as e:
            log(f"  T={T:3d} -> 失败: {type(e).__name__}: {str(e)[:200]}")
            results[T] = None
    return sess, results


def compare(ref_path, int4_path, seq_len=7):
    """和 fp32 导出模型比 logits（int4 有量化误差，看量级 + argmax）。"""
    log("")
    log(f"=== 3. 数值比对（int4 vs fp32，seq={seq_len}） ===")
    if not ref_path or not os.path.exists(ref_path):
        log(f"  跳过（参考模型不存在: {ref_path}）")
        return

    ids = np.zeros((1, seq_len), dtype=np.int64)
    ids[0] = 1

    s_ref = ort.InferenceSession(ref_path, providers=["CPUExecutionProvider"])
    s_q = ort.InferenceSession(int4_path, providers=["CPUExecutionProvider"])

    a = s_ref.run(None, {s_ref.get_inputs()[0].name: ids})[0].astype(np.float32)
    b = s_q.run(None, {s_q.get_inputs()[0].name: ids})[0].astype(np.float32)

    log(f"  fp32 shape={a.shape}  int4 shape={b.shape}")
    if a.shape != b.shape:
        log("  !! shape 不一致，跳过比对")
        return

    last = a.shape[1] - 1
    va = a[0, last]
    vb = b[0, last]

    diff = np.abs(va - vb)
    log(f"  maxAbsDiff = {diff.max():.6f}")
    log(f"  meanAbsDiff = {diff.mean():.6f}")
    log(f"  相对误差 = {diff.max() / (np.abs(va).max() + 1e-9):.6%}")

    ia = int(np.argmax(va))
    ib = int(np.argmax(vb))
    log(f"  argmax: fp32={ia} int4={ib}  {'一致' if ia == ib else '不一致'}")
    log(f"  top5 fp32: {np.argsort(-va)[:5].tolist()}")
    log(f"  top5 int4: {np.argsort(-vb)[:5].tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="int4 ONNX 模型路径")
    ap.add_argument("--ref", default="", help="fp32 参考模型路径（可选）")
    ap.add_argument("--seq-len", type=int, default=7)
    ap.add_argument("--lengths", default="7,15,31")
    args = ap.parse_args()

    nbits, nmatmul = inspect_graph(args.model)

    if nbits == 0:
        log("")
        log("!! 图里没有 MatMulNBits —— 说明量化分支没有生效，"
            "这个文件其实是 fp32 图的伪装。")
        return 1

    lengths = tuple(int(x) for x in args.lengths.split(","))
    run_inference(args.model, lengths)
    compare(args.ref, args.model, args.seq_len)

    log("")
    log("=== 完成 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
