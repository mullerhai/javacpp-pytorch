"""数值反解 ORT 官方 MatMulNBits 的精确布局。

目标：确定
  (a) scales 的 flat index 规则
  (b) scale 的取值公式（含符号）
  (c) packed nibble 与权重元素的对应关系、nibble 高低位顺序
  (d) 反量化公式
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
import tempfile, os

K, N, M, block_size = 64, 8, 3, 32
np.random.seed(0)
W = np.random.RandomState(1).randn(K, N).astype(np.float32)

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [M, K])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])
g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")],
                       "g", [x], [y], initializer=[numpy_helper.from_array(W, name="w")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 9

with tempfile.TemporaryDirectory() as d:
    src = os.path.join(d, "m.onnx"); onnx.save(m, src)
    q = MatMul4BitsQuantizer(src, block_size=block_size, is_symmetric=True, accuracy_level=4)
    q.process()
    dst = os.path.join(d, "q.onnx"); q.model.save_model_to_file(dst, True)
    mm = onnx.load(dst)

inits = {i.name: numpy_helper.to_array(i) for i in mm.graph.initializer}
packed, scales = inits["w_Q4"], inits["w_scales"]
k_blocks = K // block_size
Wblk = W.reshape(k_blocks, block_size, N)     # [b, k, n]

# ---- (a) scales flat index: 逐个 amax/8 反查 ----
print("=== (a) scales flat index ===")
cand = {}
for b in range(k_blocks):
    for n in range(N):
        amax = np.abs(Wblk[b, :, n]).max()
        cand[round(amax / 8, 6)] = (b, n)
for i, s in enumerate(scales):
    key = round(abs(s), 6)
    print(f"  scales[{i:2d}] = {s:+.8f}   |s|*8 = {abs(s)*8:.5f}  -> block/col "
          f"{cand.get(key, '??')}  sign={'neg' if s < 0 else 'pos'}")

# ---- (b)(c)(d) 数值反解：对每个 (b,n) 暴力搜 nibble<->k 的映射 ----
print("\n=== (b)(c)(d) 反解 nibble 布局 ===")
nib_all = {}
for n in range(N):
    for b in range(k_blocks):
        arr = []
        for byte in packed[n, b]:
            arr.append(byte >> 4)
            arr.append(byte & 0x0F)
        nib_all[(n, b)] = arr

for n in (0, 1):
    for b in (0, 1):
        vals = nib_all[(n, b)]
        w = Wblk[b, :, n]
        print(f"-- n={n} b={b} nibbles={vals[:8]}...")
        # 试各种候选公式
        for scale_idx_name, scale_idx in (("b*N+n", b * N + n), ("n*k+b", n * k_blocks + b)):
            s = scales[scale_idx]
            for off in (0, 8):
                for lohi in ("hi_first", "lo_first"):
                    q = []
                    for k in range(block_size):
                        byte = packed[n, b, k // 2]
                        v = (byte >> 4) if ((k % 2 == 0) == (lohi == "hi_first")) else (byte & 0x0F)
                        q.append(v)
                    # 反量化候选 1: (q - off) * s
                    for cand_name, deq in (
                        ("(q-off)*s", lambda q, s, off: [(v - off) * s for v in q]),
                        ("(q-off)*|s|", lambda q, s, off: [(v - off) * abs(s) for v in q]),
                        ("q*s", lambda q, s, off: [v * s for v in q]),
                    ):
                        dq = deq(q, s, off)
                        err = max(abs(dq[k] - w[k]) for k in range(block_size))
                        if err < 0.6:
                            print(f"   MATCH scale_idx={scale_idx_name} off={off} "
                                  f"lohi={lohi} {cand_name} maxerr={err:.4f}")
