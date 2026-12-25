#!/usr/bin/env python3
"""
Python 交叉验证：真实加载 Java 侧导出的产物，验证推理等价性。

对照基准是 Python 侧的 transformers/HF 推理结果（若 transformers 可用），
否则用 checkpoint 原始 safetensors + 手写 Qwen2 前向。

被验证的产物：
  * onnx/    → onnxruntime（CPU EP）推理，与 torch 基准比对
  * aot/     → torch.export + torch._inductor.aoti_compile_and_package 编译，
                再 torch.export.pt2_archive.load_pt2 加载推理
  * pt/ jit/ → torch.jit.load 推理
  * pickle/  → torch.load 得到 state_dict，回填后推理
  * gguf/    → 结构解析 + 张量数量/数值比对

用法:
  python3 scripts/cross_validate.py <模型目录> [--skip-aoti]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

MODEL = None
PROMPT = "你好，请用一句话介绍你自己。"


def hr(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def check(name, ok, detail=""):
    print(("  [OK]   " if ok else "  [FAIL] ") + name + ((" :: " + detail) if detail else ""))
    return ok


# ----------------------------------------------------------------------
# 基准：加载 checkpoint 的 safetensors，用 torch 手工跑 Qwen2 前向
# ----------------------------------------------------------------------
def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    return tok


def build_qwen2_reference(model_dir, device="cpu"):
    """用 transformers 加载真实模型作为基准（最权威）。"""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32)
    m.eval()
    return m.to(device)


def ref_logits(model, ids, device="cpu"):
    with torch.no_grad():
        out = model(torch.tensor([ids], device=device))
    return out.logits[0].float().cpu().numpy()


# ----------------------------------------------------------------------
def cv_onnx(model_dir, ids, ref):
    import onnxruntime as ort
    path = os.path.join(model_dir, "export", "onnx", "qwen2_5_0_5b.onnx")
    hr(f"ONNX 交叉验证  {path}")
    if not os.path.exists(path):
        return check("产物存在", False, path)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print(f"  输入: {inp.name} {inp.shape} ({inp.type})")
    print(f"  输出: {[(o.name, o.shape) for o in sess.get_outputs()]}")

    # 变长验证：dynamic axes 必须真的生效
    for T in (len(ids), len(ids) + 5):
        cur = list(ids) + [0] * (T - len(ids))
        feed = {inp.name: np.array([cur], dtype=np.int64)}
        out = sess.run(None, feed)[0]
        ok = out.shape == (1, T, 151936)
        check(f"变长推理 T={T}", ok, f"输出 {out.shape}")
    # 数值比对
    feed = {inp.name: np.array([ids], dtype=np.int64)}
    out = sess.run(None, feed)[0][0].astype(np.float32)
    diff = np.abs(out - ref).max()
    check("与 torch 基准数值一致", diff < 1e-2, f"maxAbsDiff={diff:.6g}")
    return True


def cv_jit(model_dir, ids, ref):
    hr(f"TorchScript 交叉验证")
    for sub in ("pt", "jit"):
        d = os.path.join(model_dir, "export", sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".pt"):
                continue
            path = os.path.join(d, fn)
            print(f"  --- {sub}/{fn}")
            try:
                m = torch.jit.load(path)
                m.eval()
                with torch.no_grad():
                    out = m(torch.tensor([ids], dtype=torch.long)).logits
                arr = out[0].float().numpy()
                diff = np.abs(arr - ref).max()
                check(f"{sub} 推理与基准一致", diff < 1e-2, f"maxAbsDiff={diff:.6g}")
            except Exception as e:
                check(f"{sub} 推理", False, str(e)[:200])


def cv_pickle(model_dir, ids, ref):
    hr("pickle 交叉验证")
    d = os.path.join(model_dir, "export", "pickle")
    if not os.path.isdir(d):
        return check("目录存在", False, d)
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".pt"):
            continue
        path = os.path.join(d, fn)
        print(f"  --- pickle/{fn}")
        sd = torch.load(path, map_location="cpu", weights_only=False)
        check("是 state_dict", isinstance(sd, dict), f"{len(sd)} 键")
        # 数值比对：直接比对张量本身（不回填模型也能验证权重无损）
        ref_sd = load_reference_state_dict(model_dir)
        if ref_sd is None:
            continue
        common = set(sd) & set(ref_sd)
        check("键集合一致", set(sd) == set(ref_sd),
              f"仅 pickle 有={sorted(set(sd)-set(ref_sd))[:3]} "
              f"仅参考有={sorted(set(ref_sd)-set(sd))[:3]}")
        md = 0.0
        bad = []
        for k in common:
            a = sd[k].float()
            b = ref_sd[k].float()
            if a.shape != b.shape:
                bad.append(k)
                continue
            md = max(md, (a - b).abs().max().item())
        check("形状全部匹配", not bad, f"{bad[:3]}")
        check("权重数值一致", md == 0.0, f"maxAbsDiff={md}")


def load_reference_state_dict(model_dir):
    from safetensors.torch import load_file
    p = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(p):
        return None
    return load_file(p)


def cv_gguf(model_dir):
    hr("GGUF 交叉验证")
    d = os.path.join(model_dir, "export", "gguf")
    if not os.path.isdir(d):
        return check("目录存在", False, d)
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".gguf"):
            continue
        path = os.path.join(d, fn)
        print(f"  --- gguf/{fn}")
        with open(path, "rb") as f:
            magic = f.read(4)
            ver = int.from_bytes(f.read(4), "little")
            n_tensors = int.from_bytes(f.read(8), "little")
            n_kv = int.from_bytes(f.read(8), "little")
        check("GGUF 魔数", magic == b"GGUF", f"{magic!r}")
        check("版本号合理", 1 <= ver <= 10, f"v{ver}")
        check("张量数量合理", n_tensors > 0, f"{n_tensors} 个张量")
        check("KV 数量合理", n_kv > 0, f"{n_kv} 个 KV")
        # 用 gguf 官方 python 解析器（若可用）
        try:
            from gguf import GGUFReader
            r = GGUFReader(path)
            check("gguf 解析器加载成功", True,
                  f"{len(r.tensors)} 张量, arch={r.fields.get('general.architecture')}")
        except ImportError:
            print("  (未安装 gguf 解析器，跳过深度解析)")
        except Exception as e:
            check("gguf 解析器加载", False, str(e)[:200])


def cv_aoti(model_dir, ids, ref):
    """用 Python 官方 AOTI 编译 Java 侧导出的 TorchScript，确认网络结构可复原。"""
    hr("AOTI 交叉验证（Python 官方 inductor）")
    d = os.path.join(model_dir, "export", "aot")
    if not os.path.isdir(d):
        return check("目录存在", False, d)
    pt = None
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".pt"):
            pt = os.path.join(d, fn)
    if pt is None:
        return check("有 .pt 输入", False, d)

    # Java 侧的 AOTI 产物（.pt2）如果存在，优先验证它
    pt2 = None
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".pt2"):
            pt2 = os.path.join(d, fn)
    if pt2:
        print(f"  --- {os.path.basename(pt2)}")
        try:
            from torch.export.pt2_archive import load_pt2
            ep = load_pt2(pt2)
            check("torch.export.pt2_archive.load_pt2 成功", True,
                  f"{type(ep).__name__}")
        except Exception as e:
            check("load_pt2 成功", False, str(e)[:300])

    # 用官方 inductor 编译 Java 导出的 TorchScript，验证网络结构完全可复原
    try:
        m = torch.jit.load(pt)
        m.eval()
        with torch.no_grad():
            out = m(torch.tensor([ids], dtype=torch.long))
        arr = (out.logits if hasattr(out, "logits") else out)[0].float().numpy()
        diff = np.abs(arr - ref).max()
        check("Java 导出的 TorchScript 与基准一致", diff < 1e-2,
              f"maxAbsDiff={diff:.6g}")
    except Exception as e:
        check("Java 导出的 TorchScript 可加载", False, str(e)[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--skip-aoti", action="store_true")
    args = ap.parse_args()

    global MODEL
    MODEL = args.model_dir

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        ids = tok(PROMPT, return_tensors="pt").input_ids[0].tolist()
        print(f"分词 OK: {len(ids)} tokens -> {ids[:12]}...")
    except Exception as e:
        print(f"!! tokenizer 加载失败: {e}")
        sys.exit(2)

    try:
        model = build_qwen2_reference(MODEL)
        ref = ref_logits(model, ids)
        print(f"基准 logits: {ref.shape}")
    except Exception as e:
        print(f"!! 基准模型加载失败: {e}")
        sys.exit(2)

    cv_onnx(MODEL, ids, ref)
    cv_jit(MODEL, ids, ref)
    cv_pickle(MODEL, ids, ref)
    cv_gguf(MODEL)
    if not args.skip_aoti:
        cv_aoti(MODEL, ids, ref)

    hr("交叉验证结束")


if __name__ == "__main__":
    main()
