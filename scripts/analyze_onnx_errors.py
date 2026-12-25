"""分析所有导出失败模型的 ONNX 错误模式。"""
import glob
import os
import sys
from collections import Counter

import onnx
from onnx import shape_inference

root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mf_iso"

errs = Counter()
details = {}
for d in sorted(glob.glob(os.path.join(root, "*"))):
    f = os.path.join(d, "model.onnx")
    if not os.path.exists(f):
        continue
    name = os.path.basename(d)
    try:
        m = onnx.load(f)
        shape_inference.infer_shapes(m, strict_mode=True)
        errs["OK"] += 1
    except Exception as e:
        msg = str(e)
        # 归类
        if "Can't merge shape info" in msg:
            key = "Can't merge shape info"
        elif "expected to have type but instead is null" in msg:
            key = "Input expected to have type but is null"
        elif "Field 'shape' of 'value_info' is missing" in msg:
            key = "value_info 缺 shape"
        else:
            key = msg[:90]
        errs[key] += 1
        details.setdefault(key, []).append((name, msg[:200]))

print("=== 错误模式统计 ===")
for k, v in errs.most_common():
    print(f"  {k}: {v}")

print()
for k, v in details.items():
    print(f"--- {k} ---")
    for name, msg in v:
        print(f"  {name}: {msg}")
    print()
