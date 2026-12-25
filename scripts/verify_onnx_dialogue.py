#!/usr/bin/env python3
"""用 Python ORT + 真实 tokenizer 跑 N 轮对话，验证导出的 ONNX。

用法:
    python3 scripts/verify_onnx_dialogue.py <model.onnx> [model_dir] [rounds]
"""
import sys
import time

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

onnx_path = sys.argv[1]
model_dir = sys.argv[2] if len(sys.argv) > 2 else \
    'models/Qwen__Qwen2.5-0.5B-Instruct'
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 10

tok = AutoTokenizer.from_pretrained(model_dir)

so = ort.SessionOptions()
so.log_severity_level = 3
sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])

print("=" * 78)
print("ONNX:", onnx_path)
print("inputs :", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
print("outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])
print("=" * 78)

PROMPTS = [
    "你好，请用一句话介绍你自己。",
    "用一句话解释什么是神经网络。",
    "中国的首都是哪里？",
    "1 + 1 等于几？",
    "写一句关于秋天的诗句。",
    "法国的首都是哪里？请只回答城市名。",
    "用三个词描述海洋。",
    "太阳系有几颗行星？",
    "把「猫在睡觉」翻译成英文。",
    "介绍一下你自己会做哪些事情。",
]


def chat_ids(user_text):
    """构造 Qwen2.5 的 chat 模板 输入。"""
    msgs = [{"role": "user", "content": user_text}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors='np')['input_ids']
    return ids.astype(np.int64), text


def greedy(sess, ids, max_new=64):
    """贪心解码（无 KV cache，每步整段重跑；模型小、CPU 够快）。"""
    cur = ids
    out_tokens = []
    for _ in range(max_new):
        logits = sess.run(None, {'input_ids': cur})[0]
        # 取最后一个位置的 logits
        nxt = int(np.argmax(logits[0, -1, :]))
        if nxt == tok.eos_token_id:
            break
        out_tokens.append(nxt)
        cur = np.concatenate([cur, np.array([[nxt]], dtype=np.int64)], axis=1)
    return out_tokens


ok_count = 0
for i, p in enumerate(PROMPTS[:rounds], 1):
    ids, text = chat_ids(p)
    t0 = time.time()
    try:
        out_tokens = greedy(sess, ids)
        dt = time.time() - t0
        ans = tok.decode(out_tokens, skip_special_tokens=True)
        # 数值健全性检查
        logits = sess.run(None, {'input_ids': ids})[0]
        finite = bool(np.isfinite(logits).all())
        status = "PASS" if (finite and len(ans) > 0) else "FAIL"
        if status == "PASS":
            ok_count += 1
        print(f"[{status}] q{i:02d}  prompt={len(ids[0])}tok  "
              f"生成={len(out_tokens)}tok  {dt:.1f}s")
        print(f"        用户: {p}")
        print(f"        助手: {ans}")
    except Exception as e:
        msg = str(e).split('\n')[0][:160]
        print(f"[FAIL] q{i:02d}  prompt={len(ids[0])}tok  {msg}")
        print(f"        用户: {p}")

print("=" * 78)
print(f"结果: {ok_count}/{min(rounds, len(PROMPTS))} 轮成功")
sys.exit(0 if ok_count == min(rounds, len(PROMPTS)) else 1)
