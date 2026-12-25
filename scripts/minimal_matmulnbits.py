#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MatMulNBits 最小可复现测试：验证 ORT 对这个算子的确切语义。

用 ORT 官方的 quantize_matmul_4bits 生成权重，构造一个只有
MatMulNBits 的小模型，跑 ORT，和 numpy 的精确 matmul 比对。

这样能把「算子语义理解错了」和「我们的导出图接错了」彻底分开。

用法
----
    python3 scripts/minimal_matmulnbits.py
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnxruntime.capi import _pybind_state as ps
import onnxruntime as ort


def build_and_run(K=64, N=8, block=32, symmetric=True, seed=7):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((K, N)).astype(np.float32)   # [K, N]
    A = rng.standard_normal((1, K)).astype(np.float32)   # [M=1, K]

    n_blocks = (K + block - 1) // block
    blob = block // 2
    packed = np.zeros((N, n_blocks, blob), dtype=np.uint8)
    scales = np.zeros(N * n_blocks, dtype=np.float32)
    zeros = np.zeros(N * n_blocks, dtype=np.uint8)
    ps.quantize_matmul_4bits(packed, W, scales, zeros, block, N, K, symmetric)

    print("=" * 70)
    print(f"最小模型 K={K} N={N} block={block} symmetric={symmetric}")
    print("=" * 70)
    print(f"  scales[:4] = {scales[:4]}")

    # 构造图：A -> MatMulNBits(A, packed, scales) -> Y
    node = helper.make_node(
        "MatMulNBits", ["A", "B_q", "scales"], ["Y"],
        name="MatMulNBits_0", domain="com.microsoft",
        K=K, N=N, bits=4, block_size=block, accuracy_level=0)
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, N])],
        [numpy_helper.from_array(packed, "B_q"),
         numpy_helper.from_array(scales, "scales")])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21),
                              helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(),
                                so, providers=["CPUExecutionProvider"])
    y = sess.run(["Y"], {"A": A})[0]

    # numpy 参考：反量化后做精确 matmul
    w_deq = np.zeros((K, N), dtype=np.float32)
    for n in range(N):
        for b in range(n_blocks):
            sc = scales[n * n_blocks + b]
            for k in range(block):
                byte = int(packed[n, b, k // 2])
                vi = (byte >> (4 * (k % 2))) & 0x0F
                w_deq[b * block + k, n] = (vi - 8) * sc
    ref = A @ w_deq

    err = np.abs(y - ref)
    print(f"  ORT 输出 shape={y.shape}")
    print(f"  ORT vs (反量化后精确 matmul): maxAbsErr={err.max():.6f}")
    print(f"  ORT 输出[:3] = {y[0, :3]}")
    print(f"  参考值[:3]   = {ref[0, :3]}")

    # 也和原始 fp32 权重比（量化误差）
    err2 = np.abs(y - (A @ W))
    print(f"  ORT vs (原始 fp32 权重):        maxAbsErr={err2.max():.6f}"
          f"  rel={err2.max() / np.abs(A @ W).max():.4%}")

    return err.max(), err2.max()


def build_and_run_3d(K=64, N=8, block=32):
    """3-D 激活 [B, S, K]，和真实模型一样。"""
    rng = np.random.default_rng(11)
    W = rng.standard_normal((K, N)).astype(np.float32)
    A = rng.standard_normal((2, 5, K)).astype(np.float32)

    n_blocks = (K + block - 1) // block
    blob = block // 2
    packed = np.zeros((N, n_blocks, blob), dtype=np.uint8)
    scales = np.zeros(N * n_blocks, dtype=np.float32)
    zeros = np.zeros(N * n_blocks, dtype=np.uint8)
    ps.quantize_matmul_4bits(packed, W, scales, zeros, block, N, K, True)

    node = helper.make_node(
        "MatMulNBits", ["A", "B_q", "scales"], ["Y"],
        name="MatMulNBits_0", domain="com.microsoft",
        K=K, N=N, bits=4, block_size=block, accuracy_level=0)
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 5, K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 5, N])],
        [numpy_helper.from_array(packed, "B_q"),
         numpy_helper.from_array(scales, "scales")])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21),
                              helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(),
                                so, providers=["CPUExecutionProvider"])
    y = sess.run(["Y"], {"A": A})[0]

    w_deq = np.zeros((K, N), dtype=np.float32)
    for n in range(N):
        for b in range(n_blocks):
            sc = scales[n * n_blocks + b]
            for k in range(block):
                byte = int(packed[n, b, k // 2])
                vi = (byte >> (4 * (k % 2))) & 0x0F
                w_deq[b * block + k, n] = (vi - 8) * sc
    ref = A @ w_deq
    err = np.abs(y - ref)
    print(f"\n3-D 激活 [2,5,{K}] -> Y shape={y.shape}")
    print(f"  ORT vs 参考: maxAbsErr={err.max():.6f}")
    return err.max()


if __name__ == "__main__":
    e1, e2 = build_and_run()
    print()
    e3 = build_and_run_3d()
    print()
    print("语义结论:",
          "反量化语义正确 ✅" if e1 < 1e-3 else "语义理解有误 ❌")
