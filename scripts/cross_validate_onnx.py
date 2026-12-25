#!/usr/bin/env python3
"""交叉验证：导出的 ONNX（Java 侧导出）vs PyTorch 原生 eager。

证明「图结构 + 权重」与 Python 参考实现**数值等幂**，而不只是「能跑」。

用法:
    python3 scripts/cross_validate_onnx.py <model.onnx> <model_dir> [seq_len]
"""
import sys

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

onnx_path = sys.argv[1]
model_dir = sys.argv[2] if len(sys.argv) > 2 else \
    'models/Qwen__Qwen2.5-0.5B-Instruct'
seq_len = int(sys.argv[3]) if len(sys.argv) > 3 else 7

tok = AutoTokenizer.from_pretrained(model_dir)

# ---- PyTorch 参考（eager, fp32）------------------------------------
model = AutoModelForCausalLM.from_pretrained(
    model_dir, torch_dtype=torch.float32, low_cpu_mem_usage=True)
model.eval()

ids = tok("你好，请用一句话介绍你自己。",
          return_tensors='pt')['input_ids'][:, :seq_len]

with torch.no_grad():
    ref = model(ids).logits.numpy()
print(f"[参考] PyTorch eager logits = {ref.shape} dtype={ref.dtype}")

# ---- ONNX 推理 ------------------------------------------------------
so = ort.SessionOptions()
so.log_severity_level = 3
sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
got = sess.run(None, {'input_ids': ids.numpy().astype(np.int64)})[0]

print(f"[ONNX] ORT       logits = {got.shape} dtype={got.dtype}")

# ---- 比较 ------------------------------------------------------------
assert ref.shape == got.shape, f"形状不一致: {ref.shape} vs {got.shape}"

diff = np.abs(ref - got)
max_abs = float(diff.max())
rel = float(diff.max() / (np.abs(ref).max() + 1e-9))
# argmax 一致性（生成结果是否一致）
ref_arg = ref[0].argmax(axis=-1)
got_arg = got[0].argmax(axis=-1)
agree = float((ref_arg == got_arg).mean())

print()
print("=" * 70)
print(f"maxAbsDiff      = {max_abs:.3e}")
print(f"相对误差        = {rel:.3e}")
print(f"argmax 一致率   = {agree * 100:.2f}%")
print(f"ref  argmax     = {ref_arg.tolist()}")
print(f"onnx argmax     = {got_arg.tolist()}")
print("=" * 70)

ok = max_abs < 1e-3 and agree > 0.99
print("RESULT:", "数值等幂（PASS）" if ok else "存在偏差（FAIL）")
sys.exit(0 if ok else 1)
