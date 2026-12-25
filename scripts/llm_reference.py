#!/usr/bin/env python3
"""
Produce golden reference outputs for the Java pytorch bindings to match.

For every causal LM under models/, this script runs the *reference* PyTorch
implementation and dumps:

  * the exact token id prompt used
  * the greedy-decoded continuation token ids
  * the logits of the last prompt position (float32, saved as .npy)
  * the logits of the first generated position

The Java side (ModelLoader / transformers / vllm) replays the same prompt and
compares against these tensors, which is the cross-validation contract.

Usage:
  python3 scripts/llm_reference.py --model-dir models/Qwen__Qwen2.5-0.5B-Instruct
  python3 scripts/llm_reference.py --all --out-dir models/_reference
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def log(msg: str) -> None:
    print(f"[llm_reference] {msg}", flush=True)


def build_model(model_dir: Path, device: str = "cpu"):
    """Load the model with the reference transformers implementation."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"loading {model_dir}")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.float32
    )
    model.eval()
    model.to(device)
    log(f"loaded: {type(model).__name__} params={sum(p.numel() for p in model.parameters())}")
    return model, tok


@torch.no_grad()
def run(model, tok, prompt: str, max_new_tokens: int, device: str):
    """Greedy decode; return (prompt_ids, gen_ids, logits_last, logits_first_gen)."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model(ids, use_cache=True)

    # logits of the last prompt position -> [1, V]
    logits_last = out.logits[0, -1, :].float().cpu().numpy()

    # greedy decode
    gen_ids: list[int] = []
    cur = ids
    past = None
    logits_first_gen = None
    for _ in range(max_new_tokens):
        if past is None:
            o = model(cur, use_cache=True, past_key_values=past)
        else:
            o = model(cur, use_cache=True, past_key_values=past)
        past = o.past_key_values
        nxt = int(o.logits[0, -1, :].argmax().item())
        if logits_first_gen is None:
            logits_first_gen = o.logits[0, -1, :].float().cpu().numpy()
        gen_ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
        cur = torch.tensor([[nxt]], device=device)

    return (
        ids[0].cpu().numpy().astype(np.int64),
        np.array(gen_ids, dtype=np.int64),
        logits_last,
        logits_first_gen,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--models-root", type=Path, default=Path("models"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompt", type=str,
                    default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    if args.all:
        dirs = sorted(
            d for d in args.models_root.iterdir()
            if d.is_dir() and (d / "config.json").exists()
        )
    elif args.model_dir:
        dirs = [args.model_dir]
    else:
        ap.error("need --model-dir or --all")

    for d in dirs:
        out_dir = (args.out_dir or (d / "_reference"))
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            model, tok = build_model(d, args.device)
        except Exception as e:  # noqa: BLE001
            log(f"SKIP {d.name}: {type(e).__name__}: {e}")
            continue

        try:
            p_ids, g_ids, logits_last, logits_first = run(
                model, tok, args.prompt, args.max_new_tokens, args.device
            )
        except Exception as e:  # noqa: BLE001
            log(f"FAIL {d.name}: {type(e).__name__}: {e}")
            continue

        np.save(out_dir / "prompt_ids.npy", p_ids)
        np.save(out_dir / "generated_ids.npy", g_ids)
        np.save(out_dir / "logits_last_prompt.npy", logits_last)
        np.save(out_dir / "logits_first_generated.npy", logits_first)

        meta = {
            "model_dir": str(d),
            "model_type": model.config.model_type,
            "architectures": getattr(model.config, "architectures", None),
            "prompt": args.prompt,
            "vocab_size": int(logits_last.shape[0]),
            "hidden_size": int(model.config.hidden_size),
            "num_hidden_layers": int(model.config.num_hidden_layers),
            "num_attention_heads": int(model.config.num_attention_heads),
            "num_key_value_heads": int(
                getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
            ),
            "tie_word_embeddings": bool(
                getattr(model.config, "tie_word_embeddings", False)
            ),
            "prompt_ids": p_ids.tolist(),
            "generated_ids": g_ids.tolist(),
            "generated_text": tok.decode(g_ids.tolist()),
            "logits_last_prompt_head": [round(float(x), 6) for x in logits_last[:8]],
            "logits_last_prompt_sum": float(logits_last.sum()),
            "logits_last_prompt_argmax": int(logits_last.argmax()),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

        log(f"OK {d.name}")
        log(f"   prompt_ids   = {p_ids.tolist()}")
        log(f"   generated    = {g_ids.tolist()}")
        log(f"   generated txt= {meta['generated_text']!r}")
        log(f"   logits[:8]   = {meta['logits_last_prompt_head']}")
        log(f"   logits sum   = {meta['logits_last_prompt_sum']:.4f}")
        log(f"   -> {out_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
