"""钉死剩余事实：
  F1) MatMulNBits 的 A 输入支持 fp32 / fp16？
  F2) com.microsoft 域节点在 libtorch export_onnx 里怎么表达？
  F3) 不带 zero_points 输入时，ORT 的反量化语义
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort
from onnxruntime.capi import _pybind_state as ps
import tempfile, os

K, N, block_size = 64, 8, 32
kb = K // block_size
rng = np.random.RandomState(7)
W = rng.randn(K, N).astype(np.float32)
packed = np.zeros((N, kb, block_size // 2), dtype=np.uint8)
scales = np.zeros(N * kb, dtype=np.float32)
zp = np.zeros(N * ((kb + 1) // 2), dtype=np.uint8)
ps.quantize_matmul_4bits(packed, W.astype(np.float32), scales, zp, block_size, N, K, True)

xin = rng.randn(3, K).astype(np.float32)
ref = xin @ W

with tempfile.TemporaryDirectory() as d:
    print("=== F1: A dtype ===")
    for adt, tag in ((TensorProto.FLOAT, "fp32"), (TensorProto.FLOAT16, "fp16"),
                     (TensorProto.BFLOAT16, "bf16")):
        try:
            xv = helper.make_tensor_value_info("x", adt, [3, K])
            yv = helper.make_tensor_value_info("y", adt, [3, N])
            g = helper.make_graph(
                [helper.make_node("MatMulNBits", ["x", "wq", "ws"], ["y"],
                                  domain="com.microsoft", K=K, N=N, bits=4,
                                  block_size=block_size, accuracy_level=4)],
                "g", [xv], [yv],
                initializer=[numpy_helper.from_array(packed, name="wq"),
                             numpy_helper.from_array(scales, name="ws")])
            m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17),
                                                     helper.make_opsetid("com.microsoft", 1)])
            m.ir_version = 9
            p = os.path.join(d, f"{tag}.onnx"); onnx.save(m, p)
            s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
            xi = xin if adt != TensorProto.FLOAT16 else xin.astype(np.float16)
            out = s.run(None, {"x": xi})[0]
            print(f"  {tag}: OK out={out.shape} maxerr={np.abs(out.astype(np.float32)-ref).max():.4f}")
        except Exception as e:
            print(f"  {tag}: FAILED {type(e).__name__}: {str(e)[:180]}")

    print("\n=== F2: 默认域（ai.onnx）能否加载 MatMulNBits ===")
    try:
        xv = helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, K])
        yv = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, N])
        g = helper.make_graph(
            [helper.make_node("MatMulNBits", ["x", "wq", "ws"], ["y"],
                              K=K, N=N, bits=4, block_size=block_size)],
            "g", [xv], [yv],
            initializer=[numpy_helper.from_array(packed, name="wq"),
                         numpy_helper.from_array(scales, name="ws")])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        p = os.path.join(d, "default.onnx"); onnx.save(m, p)
        ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        print("  默认域: 竟然能加载（不意外地）")
    except Exception as e:
        print(f"  默认域: FAILED {type(e).__name__}: {str(e)[:250]}")

    print("\n=== F3: 加 com.microsoft opset 但节点在默认域 ===")
    try:
        xv = helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, K])
        yv = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, N])
        g = helper.make_graph(
            [helper.make_node("MatMulNBits", ["x", "wq", "ws"], ["y"],
                              K=K, N=N, bits=4, block_size=block_size)],
            "g", [xv], [yv],
            initializer=[numpy_helper.from_array(packed, name="wq"),
                         numpy_helper.from_array(scales, name="ws")])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17),
                                                 helper.make_opsetid("com.microsoft", 1)])
        m.ir_version = 9
        p = os.path.join(d, "d2.onnx"); onnx.save(m, p)
        ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        print("  仍能加载")
    except Exception as e:
        print(f"  FAILED {type(e).__name__}: {str(e)[:250]}")

    print("\n=== F4: accuracy_level 缺省 ===")
    for al in (None, 0, 4):
        kw = {} if al is None else {"accuracy_level": al}
        xv = helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, K])
        yv = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, N])
        g = helper.make_graph(
            [helper.make_node("MatMulNBits", ["x", "wq", "ws"], ["y"],
                              domain="com.microsoft", K=K, N=N, bits=4,
                              block_size=block_size, **kw)],
            "g", [xv], [yv],
            initializer=[numpy_helper.from_array(packed, name="wq"),
                         numpy_helper.from_array(scales, name="ws")])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17),
                                                 helper.make_opsetid("com.microsoft", 1)])
        m.ir_version = 9
        p = os.path.join(d, f"al{al}.onnx"); onnx.save(m, p)
        try:
            out = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": xin})[0]
            print(f"  al={al}: maxerr={np.abs(out-ref).max():.4f}")
        except Exception as e:
            print(f"  al={al}: FAILED {str(e)[:150]}")
