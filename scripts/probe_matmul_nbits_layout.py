#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 ORT 官方的 quantize_matmul_4bits 反推 MatMulNBits 的精确数据格式。

目的
----
我们的 C++ 导出器自己实现了 int4 打包，但必须和 ONNX Runtime 的期望
**逐比特一致**，否则权重会错。ORT 官方把量化函数暴露在 Python 里：

    from onnxruntime.capi import _pybind_state
    _pybind_state.quantize_matmul_4bits(packed, weights, scales, zero_points,
                                         block_size, cols, rows, is_symmetric)

本脚本喂给它一组**已知**的权重，反解出：
  1. 4-bit 的 nibble 顺序（高位在前还是低位在前）；
  2. 量化值域（对称时是 [-8,7] 还是 [0,15]）；
  3. scale 的计算方式；
  4. B 的内存布局（行优先 / 列优先，block 沿哪个维）。

用法
----
    python3 scripts/probe_matmul_nbits_layout.py
"""

import numpy as np
from onnxruntime.capi import _pybind_state as ps


def probe():
    print("=" * 68)
    print("ORT 官方 quantize_matmul_4bits 格式反推")
    print("=" * 68)

    # 一个刻意设计的小矩阵：每行数值互不相同，方便定位 nibble 顺序。
    # rows = K（输入特征数），cols = N（输出特征数）
    K, N = 4, 2
    block = 4  # 整行一个 block，方便观察 block 划分

    # 权重 W 是 [K, N]（PyTorch linear 的 weight 布局）。
    W = np.array([
        [1.0, 10.0],
        [2.0, 20.0],
        [3.0, 30.0],
        [4.0, 40.0],
    ], dtype=np.float32)

    n_blocks = (K + block - 1) // block
    blob = block // 2  # 4-bit：2 个值 / 字节

    packed = np.zeros((N, n_blocks, blob), dtype=np.uint8)
    scales = np.zeros(N * n_blocks, dtype=np.float32)
    zeros = np.zeros(N * n_blocks, dtype=np.uint8)

    # 参数顺序（从 python 工具链的调用看）：
    #   quantize_matmul_4bits(packed, fp32weight, scales, zero_point,
    #                        block_size, cols, rows, is_symmetric)
    # 其中 cols=N, rows=K。
    ps.quantize_matmul_4bits(packed, W, scales, zeros,
                             block, N, K, True)

    print(f"\n输入权重 W（[K={K}, N={N}]，block_size={block}）:")
    print(W)

    print(f"\n输出 packed（shape={packed.shape}，dtype={packed.dtype}）:")
    for n in range(N):
        for b in range(n_blocks):
            print(f"  N={n} block={b}: {packed[n, b].tolist()}"
                  f"   (bin: {[format(x, '08b') for x in packed[n, b]]})")
    print(f"\nscales（shape={scales.shape}）: {scales.tolist()}")
    print(f"zero_points: {zeros.tolist()}")

    # ---- 反推 nibble 顺序 ------------------------------------------------
    print("\n---- 反推 nibble 顺序 ----")
    for n in range(N):
        b = packed[n, 0]
        # 第 0 行 W[0, n] 的量化值
        amax = np.abs(W[:, n]).max()
        scale = amax / 7.0 if amax > 0 else 1.0
        q = [int(round(W[k, n] / scale)) for k in range(block)]
        print(f"  N={n}: scale={scale:.6f} 期望量化值={q}")
        print(f"        byte0={b[0]:#04x}  低4位={b[0] & 0x0F}  高4位={b[0] >> 4}")
        # 有符号解释
        lo = b[0] & 0x0F
        hi = b[0] >> 4
        lo_s = lo - 16 if lo >= 8 else lo
        hi_s = hi - 16 if hi >= 8 else hi
        print(f"        低位有符号={lo_s}  高位有符号={hi_s}")

    # ---- 反推 scales 布局 ------------------------------------------------
    print("\n---- 反推 scales 布局 ----")
    for n in range(N):
        amax = np.abs(W[:, n]).max()
        expect = amax / 7.0 if amax > 0 else 1.0
        print(f"  N={n}: scales[{n}]={scales[n]:.6f}  期望 amax/7={expect:.6f}"
              f"  {'MATCH' if abs(scales[n] - expect) < 1e-5 else 'DIFF'}")

    print("\n---- 结论 ----")
    print("  packed[N, block, byte]  -> B 是 [N][n_blocks][blob_size]，")
    print("  即 **列优先**（每个输出通道 N 一段），block 沿 K 维分块。")
    print("  这与 ORT 文档 '[N][n_blocks_per_col][blob_size]' 一致。")
    return packed, scales, zeros


def probe_scenario():
    """再测一组：block_size < K，验证 block 沿哪一维切、以及 nibble 顺序。"""
    print()
    print("=" * 68)
    print("场景 2：K=8, N=1, block_size=4（block 沿 K 维切两段）")
    print("=" * 68)

    K, N, block = 8, 1, 4
    W = np.arange(1, 9, dtype=np.float32).reshape(K, N)  # 1..8

    n_blocks = (K + block - 1) // block
    packed = np.zeros((N, n_blocks, block // 2), dtype=np.uint8)
    scales = np.zeros(N * n_blocks, dtype=np.float32)
    zeros = np.zeros(N * n_blocks, dtype=np.uint8)

    ps.quantize_matmul_4bits(packed, W, scales, zeros, block, N, K, True)

    print(f"W = {W.ravel().tolist()}")
    print(f"packed = {packed[0].tolist()}   (每行一个 block 的字节)")
    print(f"scales = {scales.tolist()}")
    for b in range(n_blocks):
        seg = W[b * block:(b + 1) * block, 0]
        amax = np.abs(seg).max()
        print(f"  block {b}: 段={seg.tolist()} amax={amax} "
              f"scale={scales[b]:.6f} (amax/7={amax/7:.6f})")


if __name__ == "__main__":
    probe()
    probe_scenario()
