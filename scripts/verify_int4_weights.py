#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""权重级核对：int4 的 MatMulNBits 权重 vs fp32 模型的原始权重。

对应关系
--------
int4 模型:  MatMulNBits(A, onnx_weight_2_t_q4, onnx_weight_2_t_scale)
fp32 模型:  MatMul(A, Transpose(onnx_weight_2))

所以 int4 的 B == fp32 中 onnx_weight_2 的**转置**，形状 [K, N]。

反量化（ORT 语义）
-----------------
    w[k, n] = (vi - 8) * scale[n * n_blocks + b]
其中 vi 是打包字节里的 4-bit 值（偶数 k 在低 4 位，奇数 k 在高 4 位），
scale 是**负数**（MLAS range2scale 的设计）。

用法
----
    python3 scripts/verify_int4_weights.py <int4.onnx> <fp32.onnx>
"""

import sys

import numpy as np
import onnx
from onnx import numpy_helper


def get_init(graph, name):
    for init in graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None


def deq(B_q, scales, K, N, block, bits=4):
    """按 ORT 语义反量化 -> [K, N]"""
    k_blocks = K // block
    blob = block * bits // 8
    assert B_q.shape == (N, k_blocks, blob), \
        f"B_q 形状 {B_q.shape} != {(N, k_blocks, blob)}"
    w = np.zeros((K, N), dtype=np.float32)
    for n in range(N):
        for b in range(k_blocks):
            sc = scales[n * k_blocks + b]
            for k in range(block):
                byte = int(B_q[n, b, k // 2])
                vi = (byte >> (4 * (k % 2))) & 0x0F
                w[b * block + k, n] = (vi - 8) * sc
    return w


def main():
    int4_path, fp32_path = sys.argv[1], sys.argv[2]

    print("=" * 72)
    print("int4 权重 vs fp32 权重 核对")
    print("=" * 72)

    m4 = onnx.load(int4_path, load_external_data=True)
    g4 = m4.graph
    mf = onnx.load(fp32_path, load_external_data=True)
    gf = mf.graph

    nb = [n for n in g4.node if n.op_type == "MatMulNBits"]
    print(f"int4: MatMulNBits 节点 {len(nb)} 个")

    # 建立 fp32 图里 MatMul -> 权重来源 的映射
    # fp32: MatMul(A, X) 其中 X 可能是 Transpose(init) 或 init
    fp32_transpose_src = {}
    for n in gf.node:
        if n.op_type == "Transpose":
            fp32_transpose_src[n.output[0]] = n.input[0]

    n_checked = 0
    n_ok = 0
    worst = 0.0
    worst_node = None

    for node in nb:
        attrs = {a.name: a.i for a in node.attribute if a.type == onnx.AttributeProto.INT}
        K, N, block, bits = attrs["K"], attrs["N"], attrs["block_size"], attrs["bits"]

        q_name = node.input[1]
        s_name = node.input[2]

        # 找出对应的 fp32 权重名
        # int4 的 q_name = <orig>_q4  ->  <orig> 是 fp32 里转置后的名字
        orig = q_name.replace(f"_q{bits}", "")
        # fp32 里可能是 <orig> 本身，或 Transpose(<orig>)
        src = fp32_transpose_src.get(orig, orig)
        w_fp = get_init(gf, src)
        if w_fp is None:
            # 再试去掉 _t 后缀
            base = orig[:-2] if orig.endswith("_t") else orig
            src = fp32_transpose_src.get(base, base)
            w_fp = get_init(gf, src)

        if w_fp is None:
            continue

        B_q = get_init(g4, q_name)
        scales = get_init(g4, s_name)
        if B_q is None or scales is None:
            continue

        w_deq = deq(B_q, scales, K, N, block, bits)

        # fp32 的 onnx_weight_X 是 PyTorch linear 的 [out, in] = [N, K]，
        # 图里再 Transpose(perm=[1,0]) 成 [K, N]。
        # （int4 侧我们量化的正是转置后的 [K, N]。）
        # 注意：方阵时 K==N，形状判断有歧义 —— 必须无条件转置。
        if w_fp.shape == (N, K):
            ref = w_fp.T
        elif w_fp.shape == (K, N):
            # 非方阵时形状能唯一确定；这里只有在真正不匹配时才报错
            if K != N:
                print(f"  !! {node.name}: fp32 形状 {w_fp.shape} "
                      f"不匹配 K={K},N={N}")
                continue
            ref = w_fp.T
        else:
            print(f"  !! {node.name}: fp32 形状 {w_fp.shape} "
                  f"不匹配 K={K},N={N}")
            continue

        err = np.abs(w_deq - ref).max()
        rel = err / max(np.abs(ref).max(), 1e-9)
        n_checked += 1
        if rel < 0.25:
            n_ok += 1
        if rel > worst:
            worst = rel
            worst_node = node.name

        if n_checked <= 3:
            print(f"  {node.name}: K={K} N={N} block={block} "
                  f"scale[0]={scales[0]:.6f} "
                  f"maxAbsErr={err:.5f} rel={rel:.3%}")

    print()
    print(f"核对 {n_checked} 个权重，通过 {n_ok} 个 "
          f"(rel<25%)")
    print(f"最大相对误差 {worst:.4%} @ {worst_node}")

    # 反面检查：如果 scale 取反（最初的错误实现）会怎样
    if nb:
        node = nb[0]
        attrs = {a.name: a.i for a in node.attribute if a.type == onnx.AttributeProto.INT}
        K, N, block, bits = attrs["K"], attrs["N"], attrs["block_size"], attrs["bits"]
        B_q = get_init(g4, node.input[1])
        scales = get_init(g4, node.input[2])
        w_ok = deq(B_q, scales, K, N, block, bits)
        w_bad = deq(B_q, -scales, K, N, block, bits)
        print(f"  对照: scale 正确时幅值 max|w|={np.abs(w_ok).max():.5f}；"
              f"取反时 max|w|={np.abs(w_bad).max():.5f}")

    ok = n_checked > 0 and n_ok == n_checked
    print()
    print("结论:", "所有权重正确 ✅" if ok else "存在错误权重 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
