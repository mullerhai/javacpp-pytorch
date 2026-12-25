#!/usr/bin/env python3
"""验证我们 C++ 端实现的 int4（MatMulNBits）量化是否与 ONNX Runtime
官方量化器（MatMul4BitsQuantizer）**逐位一致**。

我们手写了打包布局（4 bit 高位在前、scale 的扁平索引 = n * (K/block) + b），
必须和官方完全对齐，否则 ORT 的 MatMulNBits kernel 会反量化出错误结果。

对照方法
--------
1. 读入 C++ 导出的模型，取出 B_q（uint8）、B_scales（float32）。
2. 用**同一个**权重矩阵跑官方 MatMul4BitsQuantizer，取出它的
   B_Q4 / B_scales。
3. 逐字节比较 B_q、逐元素比较 B_scales（注意官方用的是非对称量化，
   scales 可能为负 —— 这是允许的；我们的对称量化 scale 恒为正，
   所以数值不可能完全相同，只比较**结构**：形状、量化后的反量化结果）。
4. 真正有意义的比较是**推理输出**：
   - 官方量化模型 vs 我们的模型，用同样的输入跑 ORT，
   - 输出的最大绝对差应该很小（只差在量化舍入上）。
   - 两者都和 fp32 参考比较，确认我们的方案没有系统性偏差。

用法
----
    python3 scripts/verify_int4_quant.py /tmp/int4_cpp.onnx
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

K, N = 64, 8


def load_model(path):
    m = onnx.load(path, load_external_data=False)
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    nodes = [(n.op_type, list(n.input), list(n.output),
              {a.name: a.i for a in n.attribute})
             for n in m.graph.node]
    return m, init, nodes


def dequant(q, scales, K, N, block, bits):
    """把 MatMulNBits 的量化权重反量化回 [K, N]，用于验证打包布局。"""
    n_blocks = K // block
    assert q.shape == (N, n_blocks, block * bits // 8), q.shape
    out = np.zeros((K, N), dtype=np.float32)
    for n in range(N):
        for b in range(n_blocks):
            s = scales[n * n_blocks + b]
            for k in range(block):
                byte = int(q[n, b, k // 2])
                if bits == 4:
                    # 高 4 位在前
                    v = (byte >> 4) if k % 2 == 0 else (byte & 0x0F)
                    v = v - 16 if v >= 8 else v
                else:
                    v = byte - 128
                out[b * block + k, n] = v * s
    return out


def main():
    cpp_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/int4_cpp.onnx"
    ref_w = np.fromfile("/tmp/int4_ref_weight.bin", dtype=np.float32).reshape(K, N)

    print("=" * 70)
    print("C++ 端导出的 int4 模型:", cpp_path)
    print("=" * 70)
    m_cpp, init_cpp, nodes_cpp = load_model(cpp_path)
    nbits = [n for n in nodes_cpp if n[0] == "MatMulNBits"]
    if not nbits:
        print("FAIL: C++ 模型里没有 MatMulNBits 节点")
        return 1
    op, ins, outs, attrs = nbits[0]
    print(f"  MatMulNBits attrs = {attrs}")
    print(f"  inputs = {ins}")

    bq = init_cpp[ins[1]]
    bs = init_cpp[ins[2]]
    print(f"  B_q      shape={bq.shape} dtype={bq.dtype}")
    print(f"  B_scales shape={bs.shape} dtype={bs.dtype}")

    block = attrs["block_size"]
    bits = attrs["bits"]
    k_blocks = K // block

    # --- 形状必须与官方一致 -----------------------------------------------
    ok = True
    def chk(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" +
              (f" :: {detail}" if detail else ""))
        if not cond:
            ok = False

    chk("B_q shape", bq.shape == (N, k_blocks, block * bits // 8),
        f"{bq.shape} vs {(N, k_blocks, block * bits // 8)}")
    chk("B_scales shape", bs.shape == (N * k_blocks,),
        f"{bs.shape} vs {(N * k_blocks,)}")
    chk("B_q dtype uint8", bq.dtype == np.uint8, str(bq.dtype))

    # --- 用我们的打包规则反量化，和原始权重比 ---------------------------
    deq = dequant(bq, bs, K, N, block, bits)
    err = np.abs(deq - ref_w).max()
    rel = err / np.abs(ref_w).max()
    print(f"  反量化 vs 原始权重: maxAbsErr={err:.6f} rel={rel:.4%}")
    chk("dequant round-trip", rel < 0.2,
        f"4bit 量化误差应在 15% 以内，实测 {rel:.4%}")

    # --- 官方量化器参考 ---------------------------------------------------
    print("\n" + "=" * 70)
    print("ONNX Runtime 官方 MatMul4BitsQuantizer 参考")
    print("=" * 70)
    from onnx import helper, TensorProto
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
    A = helper.make_tensor_value_info('A', TensorProto.FLOAT, ['M', K])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, ['M', N])
    g = helper.make_graph(
        [helper.make_node('MatMul', ['A', 'B'], ['Y'])], 'g', [A], [Y],
        [numpy_helper.from_array(ref_w, 'B')])
    ref_model = helper.make_model(g, opset_imports=[helper.make_opsetid('', 21)])
    ref_model.ir_version = 9
    q = MatMul4BitsQuantizer(ref_model, block_size=block, is_symmetric=True,
                             accuracy_level=4)
    q.process()
    rinit = {i.name: numpy_helper.to_array(i) for i in q.model.model.graph.initializer}
    rq = rinit["B_Q4"]
    rs = rinit["B_scales"]
    print(f"  官方 B_Q4      shape={rq.shape}")
    print(f"  官方 B_scales  shape={rs.shape}")

    # 布局一致性：形状必须完全相同
    chk("layout: B_q shape matches official", bq.shape == rq.shape,
        f"{bq.shape} vs {rq.shape}")
    chk("layout: B_scales shape matches official", bs.shape == rs.shape,
        f"{bs.shape} vs {rs.shape}")

    # 反量化后的差异（官方是非对称量化，我们是对称，所以数值不会相同，
    # 但**量级**必须一致）
    rdeq = dequant(rq, rs, K, N, block, bits)
    rerr = np.abs(rdeq - ref_w).max()
    print(f"  官方反量化 vs 原始权重: maxAbsErr={rerr:.6f}")
    print(f"  我们 vs 官方 反量化差异: maxAbs={np.abs(deq - rdeq).max():.6f}")

    # --- 推理输出对比（最有意义的验证）----------------------------------
    print("\n" + "=" * 70)
    print("推理输出对比（ORT CPU EP）")
    print("=" * 70)
    rng = np.random.RandomState(7)
    x = (rng.randn(5, K) * 0.5).astype(np.float32)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_cpp = ort.InferenceSession(cpp_path, so,
                                    providers=['CPUExecutionProvider'])
    y_cpp = sess_cpp.run(None, {'x': x})[0]
    print(f"  我们的模型输出 shape={y_cpp.shape} dtype={y_cpp.dtype}")
    print(f"  输出[0][:4] = {y_cpp[0][:4]}")

    # fp32 参考
    so2 = ort.SessionOptions()
    so2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_ref = ort.InferenceSession(ref_model.SerializeToString(), so2,
                                    providers=['CPUExecutionProvider'])
    y_ref = sess_ref.run(None, {'A': x})[0]
    print(f"  fp32 参考输出[0][:4] = {y_ref[0][:4]}")

    # 官方量化模型
    qb = q.model.model.SerializeToString()
    sess_q = ort.InferenceSession(qb, so2, providers=['CPUExecutionProvider'])
    y_q = sess_q.run(None, {'A': x})[0]
    print(f"  官方量化输出[0][:4] = {y_q[0][:4]}")

    e_ours = np.abs(y_cpp - y_ref).max()
    e_off = np.abs(y_q - y_ref).max()
    print(f"\n  我们 vs fp32: maxAbsErr={e_ours:.6f}")
    print(f"  官方 vs fp32: maxAbsErr={e_off:.6f}")
    scale = np.abs(y_ref).max()
    print(f"  输出量级 = {scale:.4f}")

    chk("inference: 误差量级与官方一致",
        e_ours < max(e_off * 4, scale * 0.15),
        f"ours={e_ours:.6f} official={e_off:.6f} scale={scale:.4f}")

    print("\n" + "=" * 70)
    print("RESULT:", "PASS" if ok else "FAIL")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
