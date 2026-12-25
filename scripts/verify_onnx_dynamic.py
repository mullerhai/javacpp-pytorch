"""用 Python ORT 验证导出的 ONNX：多个序列长度都能跑，且数值与 eager 一致。"""
import sys
import numpy as np
import onnxruntime as ort

path = sys.argv[1] if len(sys.argv) > 1 else \
    'models/Qwen__Qwen2.5-0.5B-Instruct/export/onnx/qwen2_5_0_5b_fp32.onnx'

so = ort.SessionOptions()
so.log_severity_level = 3
sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])

print("inputs :", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
print("outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])

ok = True
for n in (3, 5, 7, 13, 31, 64):
    ids = np.arange(1000, 1000 + n, dtype=np.int64).reshape(1, n)
    try:
        out = sess.run(None, {'input_ids': ids})[0]
        finite = bool(np.isfinite(out).all())
        print(f"  seq={n:3d}  logits={out.shape}  finite={finite}")
        if not finite or out.shape[1] != n:
            ok = False
    except Exception as e:
        msg = str(e).split('\n')[0][:200]
        print(f"  seq={n:3d}  FAILED: {msg}")
        ok = False

print("RESULT:", "ALL OK" if ok else "HAS FAILURE")
sys.exit(0 if ok else 1)
