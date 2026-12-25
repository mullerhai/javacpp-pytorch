#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""INT4 ONNX 模型的真实对话验证（带 tokenizer）。

流程
----
1. 用 HuggingFace tokenizer 编码真实 prompt（带 chat template）；
2. int4 模型和 fp32 模型各跑一遍，取最后一个位置的 logits；
3. 比对 argmax / top-k / 数值差异；
4. 贪心解码几步，看两边的输出是否一致。

用法
----
    python3 scripts/verify_int4_dialogue.py \
        --int4 <int4.onnx> --fp32 <fp32.onnx> \
        --model models/Qwen__Qwen2.5-0.5B-Instruct
"""

import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
import onnx

PROMPTS = [
    "你好，请用一句话介绍你自己。",
    "What is the capital of France?",
    "请解释什么是量子计算。",
    "Write a Python function that reverses a string.",
    "1 + 1 等于几？只回答数字。",
    "List three colors.",
    "太阳系有几颗行星？",
    "Translate 'good morning' to Spanish.",
    "用一句话说清楚什么是机器学习。",
    "What is 2 + 2?",
]


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    return tok


def encode(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       return_tensors="np")
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return np.asarray(ids, dtype=np.int64)
    except Exception:
        # 没有 chat template 就直接编码
        return np.asarray([tok.encode(prompt)], dtype=np.int64)


def make_session(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 4
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def logits_at_last(sess, ids):
    inp = sess.get_inputs()[0].name
    out = sess.get_outputs()[0].name
    y = sess.run([out], {inp: ids})[0]
    return y[0, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int4", required=True)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new", type=int, default=12)
    args = ap.parse_args()

    tok = load_tokenizer(args.model)

    print("=" * 74)
    print("INT4 ONNX 真实对话验证")
    print("=" * 74)

    s4 = make_session(args.int4)
    s3 = make_session(args.fp32)
    print(f"int4 输入: {s4.get_inputs()[0].name}  输出: {s4.get_outputs()[0].name}")
    print(f"fp32 输入: {s3.get_inputs()[0].name}  输出: {s3.get_outputs()[0].name}")

    n_same = 0
    n_total = 0
    max_rel = 0.0

    for i, p in enumerate(PROMPTS):
        ids = encode(tok, p)
        n_total += 1

        l4 = logits_at_last(s4, ids)
        l3 = logits_at_last(s3, ids)

        a4 = int(l4.argmax())
        a3 = int(l3.argmax())
        same = (a4 == a3)
        n_same += same

        denom = max(float(np.abs(l3).max()), 1e-6)
        rel = float(np.abs(l4 - l3).max()) / denom
        max_rel = max(max_rel, rel)

        t4 = tok.decode([a4])
        t3 = tok.decode([a3])

        print(f"\n[{i+1:2d}] {p}")
        print(f"     seq={ids.shape[1]:3d}  argmax int4={a4:6d} fp32={a3:6d} "
              f"{'一致 ✅' if same else '不一致 ❌'}")
        print(f"     top1 int4='{t4}'   fp32='{t3}'")
        print(f"     maxAbsDiff={np.abs(l4 - l3).max():.4f}  相对={rel:.2%}")
        # top-5 重合度
        t5a = set(np.argsort(-l4)[:5].tolist())
        t5b = set(np.argsort(-l3)[:5].tolist())
        print(f"     top5 重合 {len(t5a & t5b)}/5")

    print()
    print("=" * 74)
    print(f"argmax 一致: {n_same}/{n_total}   最大相对误差: {max_rel:.2%}")
    print("=" * 74)

    # ---- 贪心解码对比 ---------------------------------------------------
    print()
    print("=" * 74)
    print("贪心解码对比（每条生成 %d token）" % args.max_new)
    print("=" * 74)
    for i, p in enumerate(PROMPTS[:5]):
        ids = encode(tok, p)
        out4 = greedy(s4, tok, ids, args.max_new)
        out3 = greedy(s3, tok, ids, args.max_new)
        mark = "✅" if out4 == out3 else "❌"
        print(f"\n[{i+1}] {p}")
        print(f"  int4: {out4!r}")
        print(f"  fp32: {out3!r}   {mark}")


def greedy(sess, tok, ids, max_new):
    inp = sess.get_inputs()[0].name
    out = sess.get_outputs()[0].name
    cur = ids
    produced = []
    for _ in range(max_new):
        y = sess.run([out], {inp: cur})[0]
        nxt = int(y[0, -1].argmax())
        produced.append(nxt)
        cur = np.concatenate(
            [cur, np.asarray([[nxt]], dtype=np.int64)], axis=1)
    return tok.decode(produced)


if __name__ == "__main__":
    sys.exit(main())
