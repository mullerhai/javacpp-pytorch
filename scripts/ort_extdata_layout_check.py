"""验证 ORT 对 external data 布局的容忍度：
  A) 单文件 + offset/length（Python 标准 save_as_external_data 布局）
  B) 多文件、只有 location 没有 offset/length（libtorch use_external_data_format 布局）
"""
import os
import tempfile
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

K, N, M = 64, 8, 3
W = np.random.RandomState(1).randn(K, N).astype(np.float32)
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [M, K])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])

def build(path):
    g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")],
                           "g", [x], [y], initializer=[numpy_helper.from_array(W, name="w")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, path)
    return m

with tempfile.TemporaryDirectory() as d:
    # ---- A) 标准单文件 ----
    a = os.path.join(d, "a.onnx")
    m = build(a)
    onnx.save_model(m, a, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="a.onnx.data", size_threshold=1024)
    print("A) files:", sorted(os.listdir(d)))
    sess = ort.InferenceSession(a, providers=["CPUExecutionProvider"])
    xin = np.random.RandomState(2).randn(M, K).astype(np.float32)
    out = sess.run(None, {"x": xin})[0]
    print("A) single-file+offset OK", out.shape, "maxerr",
          np.abs(out - xin @ W).max())

    # ---- B) libtorch 布局：每个张量一个文件，location 只有名字 ----
    b = os.path.join(d, "b.onnx")
    m = build(b)
    t = m.graph.initializer[0]
    t.ClearField("raw_data")
    t.data_location = TensorProto.EXTERNAL
    e = t.external_data.add()
    e.key, e.value = "location", "b_w"
    with open(os.path.join(d, "b_w"), "wb") as f:
        f.write(W.tobytes())
    onnx.save(m, b)
    print("B) files:", sorted(os.listdir(d)))
    try:
        sess = ort.InferenceSession(b, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"x": xin})[0]
        print("B) location-only OK", out.shape, "maxerr", np.abs(out - xin @ W).max())
    except Exception as ex:
        print("B) location-only FAILED:", type(ex).__name__, str(ex)[:400])
