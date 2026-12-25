"""基线检查：用 Python ORT 打开已经导出的三份 ONNX，看看到底哪一份能跑。"""
import sys, os, time
import numpy as np
import onnxruntime as ort

d = sys.argv[1] if len(sys.argv) > 1 else "models/Qwen__Qwen2.5-0.5B-Instruct/export/onnx"

for tag in ("fp32", "fp16", "bf16"):
    p = os.path.join(d, f"qwen2_5_0_5b_{tag}.onnx")
    if not os.path.exists(p):
        p2 = os.path.join(d, "qwen2_5_0_5b.onnx")
        if tag == "fp32" and os.path.exists(p2):
            p = p2
        else:
            print(f"[{tag}] 文件不存在: {p}")
            continue
    print(f"===== {tag}: {p}  ({os.path.getsize(p)/1024/1024:.0f} MB)")
    try:
        t0 = time.time()
        sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        print(f"  加载 OK  ({time.time()-t0:.1f}s)")
        for i in sess.get_inputs():
            print(f"  in  {i.name}: {i.type} {i.shape}")
        for o in sess.get_outputs():
            print(f"  out {o.name}: {o.type} {o.shape}")
        x = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
        t0 = time.time()
        out = sess.run(None, {sess.get_inputs()[0].name: x})
        print(f"  推理 OK  ({time.time()-t0:.1f}s)  out0 shape={out[0].shape} dtype={out[0].dtype}")
        print(f"  finite={np.isfinite(out[0]).all()}")
    except Exception as e:
        msg = str(e).replace("\n", " | ")
        print(f"  失败: {msg[:600]}")
    print()
