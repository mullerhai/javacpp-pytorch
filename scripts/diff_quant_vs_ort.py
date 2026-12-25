#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐比特对比「我们的 C++ 量化」与「ORT 官方量化」。

方法
----
1. 用 ORT 官方的 ``quantize_matmul_4bits`` 生成参考 packed / scales；
2. 用我们 C++ 端同样的算法（Python 复刻）生成 ours；
3. 逐字节比对，定位差异（nibble 顺序 / scale 符号 / 舍入）。

用法
----
    python3 scripts/diff_quant_vs_ort.py
"""

import numpy as np
from onnxruntime.capi import _pybind_state as ps

RNG = np.random.default_rng(1234)


def ort_quant(W, K, N, block, symmetric=True):
    """ORT 官方量化。W 是 [K, N] 行主序。"""
    n_blocks = (K + block - 1) // block
    blob = block // 2
    packed = np.zeros((N, n_blocks, blob), dtype=np.uint8)
    scales = np.zeros(N * n_blocks, dtype=np.float32)
    zeros = np.zeros(N * n_blocks, dtype=np.uint8)
    ps.quantize_matmul_4bits(packed, W, scales, zeros, block, N, K, symmetric)
    return packed, scales, zeros


def ours_quant(W, K, N, block, bits=4):
    """复刻我们 C++ 端 (onnx_aten_converter.h) 的实现。"""
    n_blocks = K // block
    blob = block * bits // 8
    qW = np.zeros((N, n_blocks, blob), dtype=np.uint8)
    scales = np.zeros(N * n_blocks, dtype=np.float32)
    half_range = 8.0 if bits == 4 else 128.0
    qmax = 15 if bits == 4 else 255
    for n in range(N):
        for b in range(n_blocks):
            vmin = np.float32(np.finfo(np.float32).max)
            vmax = np.float32(-np.finfo(np.float32).max)
            for k in range(block):
                v = W[b * block + k, n]
                vmin = min(vmin, v)
                vmax = max(vmax, v)
            endpoint = vmax if abs(vmax) > abs(vmin) else vmin
            scale = np.float32(-endpoint / half_range)
            scales[n * n_blocks + b] = scale
            inv = np.float32(1.0 / scale) if scale != 0 else np.float32(0.0)
            for k in range(block):
                qf = np.round(W[b * block + k, n] * inv + half_range)
                q = int(max(0, min(qmax, qf)))
                if bits == 4:
                    qW[n, b, k // 2] |= (q & 0x0F) << (4 * (k % 2))
                else:
                    qW[n, b, k] = q
    return qW, scales


def compare(K=64, N=4, block=32, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((K, N)).astype(np.float32)

    p_ort, s_ort, _ = ort_quant(W, K, N, block)
    p_our, s_our = ours_quant(W, K, N, block)

    print("=" * 70)
    print(f"对比 K={K} N={N} block={block}")
    print("=" * 70)

    same_p = np.array_equal(p_ort, p_our)
    same_s = np.allclose(s_ort, s_our, rtol=1e-5, atol=1e-7)
    print(f"packed 逐字节相同: {same_p}")
    print(f"scales 相同:       {same_s}")

    if not same_s:
        d = np.abs(s_ort - s_our)
        idx = np.argmax(d)
        print(f"  最大 scale 差异: {d.max():.8g}  at {idx}")
        print(f"    ort={s_ort[idx]!r}")
        print(f"    our={s_our[idx]!r}")
        print(f"  ratio (ort/our) = {s_ort[idx] / s_our[idx] if s_our[idx] else float('nan')}")

    if not same_p:
        diff = (p_ort.astype(np.int16) != p_our.astype(np.int16))
        n_diff = diff.sum()
        print(f"  packed 不同字节数: {n_diff} / {p_ort.size}")
        idxs = np.argwhere(diff)[:6]
        for (n, b, byte) in idxs:
            print(f"    N={n} blk={b} byte={byte}: "
                  f"ort={p_ort[n,b,byte]:#04x} our={p_our[n,b,byte]:#04x}")
        # 试着把我们的低/高 nibble 交换后再比
        sw = p_our.copy()
        lo = sw & 0x0F
        hi = (sw >> 4) & 0x0F
        swapped = (lo << 4) | hi
        print(f"  交换 nibble 后相同: {np.array_equal(p_ort, swapped)}")
        print(f"  交换 nibble + 取反 scale 后 scales 相同: "
              f"{np.allclose(s_ort, -s_our, rtol=1e-5)}")
    return same_p and same_s


def decode_and_compare(K=64, N=4, block=32, seed=0):
    """反量化后比较数值 —— 这才是最终对不对的标准。"""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((K, N)).astype(np.float32)
    n_blocks = K // block
    blob = block // 2

    p_ort, s_ort, _ = ort_quant(W, K, N, block)
    p_our, s_our = ours_quant(W, K, N, block)

    def deq(packed, scales):
        # ORT 语义：v = (vi - 8) * scale，scale 是负数
        out = np.zeros((N, K), dtype=np.float32)
        for n in range(N):
            for b in range(n_blocks):
                sc = scales[n * n_blocks + b]
                for k in range(block):
                    byte = packed[n, b, k // 2]
                    vi = (byte >> (4 * (k % 2))) & 0x0F
                    out[n, b * block + k] = (vi - 8) * sc
        return out

    d_ort = deq(p_ort, s_ort)
    d_our = deq(p_our, s_our)
    print()
    print("=" * 70)
    print("反量化后与原始权重的误差")
    print("=" * 70)
    for name, d in (("ORT官方", d_ort), ("我们的", d_our)):
        err = np.abs(d.T - W)
        print(f"  {name}: maxAbsErr={err.max():.6f}  "
              f"meanAbsErr={err.mean():.6f}  rel={err.max()/np.abs(W).max():.4%}")


if __name__ == "__main__":
    ok = compare()
    decode_and_compare()
    print()
    print("结论:", "完全一致 ✅" if ok else "仍有差异 ❌")
