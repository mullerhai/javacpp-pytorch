"""决定性实验：钉死 ORT MatMulNBits 的位布局与反量化语义。

实验 1：ORT 自己的量化产物，跑 ORT 推理，与 fp32 参考比较。
        -> 验证「nibble 是无符号 0..15，隐含 zp=8，w=(q-8)*scale」
实验 2：按我推导的公式自己量化，与 ORT 的 quantize_matmul_4bits 逐字节比对。
        -> 验证公式正确（可直接照抄进 C++）
"""
import numpy as np
from onnxruntime.capi import _pybind_state as ps
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort
import tempfile, os

K, N, block_size = 64, 8, 32
k_blocks = K // block_size
blob = block_size // 2

rng = np.random.RandomState(7)
W = rng.randn(K, N).astype(np.float32)

# ---------------- 实验 2：复刻公式 ----------------
def my_quant(W, bits=4):
    K_, N_ = W.shape
    kb = K_ // block_size
    packed = np.zeros((N_, kb, block_size * bits // 8), dtype=np.uint8)
    scales = np.zeros(N_ * kb, dtype=np.float32)
    Wblk = W.reshape(kb, block_size, N_)
    for n in range(N_):
        for b in range(kb):
            blk = Wblk[b, :, n]
            lo, hi = blk.min(), blk.max()
            ext = hi if abs(hi) >= abs(lo) else lo
            scale = -ext / 8.0            # 关键：带符号
            scales[n * kb + b] = scale
            q = np.clip(np.round(blk / scale) + 8, 0, 15).astype(np.uint8)
            if bits == 4:
                for k in range(0, block_size, 2):
                    packed[n, b, k // 2] = (q[k + 1] << 4) | q[k]
    return packed, scales

packed_mine, scales_mine = my_quant(W)
packed_ort, scales_ort, zp_ort = (np.zeros((N, k_blocks, blob), dtype=np.uint8),
                                  np.zeros(N * k_blocks, dtype=np.float32),
                                  np.zeros(N * ((k_blocks + 1) // 2), dtype=np.uint8))
ps.quantize_matmul_4bits(packed_ort, W.astype(np.float32), scales_ort, zp_ort,
                          block_size, N, K, True)

print("=== 实验 2：我的公式 vs ORT ===")
print("scales 完全一致:", np.array_equal(scales_mine, scales_ort))
if not np.array_equal(scales_mine, scales_ort):
    print("  mine:", scales_mine[:6])
    print("  ort :", scales_ort[:6])
print("packed 完全一致:", np.array_equal(packed_mine, packed_ort))
if not np.array_equal(packed_mine, packed_ort):
    bad = np.argwhere(packed_mine != packed_ort)[:8]
    for idx in bad:
        n, b, c = idx
        print(f"  at {idx}: mine=0x{packed_mine[n,b,c]:02x} ort=0x{packed_ort[n,b,c]:02x}")

# ---------------- 实验 1：ORT 产物跑 ORT 推理 ----------------
print("\n=== 实验 1：ORT 量化产物推理 ===")
with tempfile.TemporaryDirectory() as d:
    def build(path, packed, scales, adtype=TensorProto.FLOAT):
        x = helper.make_tensor_value_info("x", adtype, [3, K])
        y = helper.make_tensor_value_info("y", adtype, [3, N])
        g = helper.make_graph(
            [helper.make_node("MatMulNBits", ["x", "wq", "ws"], ["y"],
                              domain="com.microsoft", K=K, N=N, bits=4,
                              block_size=block_size, accuracy_level=4)],
            "g", [x], [y],
            initializer=[numpy_helper.from_array(packed, name="wq"),
                         numpy_helper.from_array(scales, name="ws")])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17),
                                                 helper.make_opsetid("com.microsoft", 1)])
        m.ir_version = 9
        onnx.save(m, path)
        return path

    xin = rng.randn(3, K).astype(np.float32)
    ref = xin @ W

    p = build(os.path.join(d, "ort.onnx"), packed_ort, scales_ort)
    out = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": xin})[0]
    print("ORT 产物  maxerr =", np.abs(out - ref).max(),
          " rel =", np.abs(out - ref).max() / np.abs(ref).max())

    p = build(os.path.join(d, "mine.onnx"), packed_mine, scales_mine)
    out2 = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": xin})[0]
    print("我的产物  maxerr =", np.abs(out2 - ref).max(),
          " rel =", np.abs(out2 - ref).max() / np.abs(ref).max())

    # numpy 反量化验证（三种解释）
    def deq(packed, scales, mode):
        kb = K // block_size
        out = np.zeros((K, N), dtype=np.float32)
        for n in range(N):
            for b in range(kb):
                s = scales[n * kb + b]
                for k in range(block_size):
                    byte = packed[n, b, k // 2]
                    v = (byte >> 4) if (k % 2 == 0) else (byte & 0x0F)
                    if mode == "u8":
                        q = v - 8
                    elif mode == "s4":
                        q = v - 16 if v >= 8 else v
                    else:
                        q = v
                    out[b * block_size + k, n] = q * s
        return out
    for mode, label in (("u8", "(v-8)*s"), ("s4", "signed4*s"), ("v", "v*s")):
        dq = deq(packed_ort, scales_ort, mode)
        print(f"  numpy 反量化 {label:12s} maxerr = {np.abs(dq - W).max():.6f}")
