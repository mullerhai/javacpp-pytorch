#!/usr/bin/env python3
"""Build a small synthetic Qwen2-VL checkpoint for end-to-end Java verification.

The checkpoint uses the exact HF key layout so the Java loader must bind
every tensor without renaming:

    model.language_model.embed_tokens.weight
    model.language_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    model.language_model.layers.{i}.mlp.{gate,up,down}_proj.weight
    model.language_model.layers.{i}.{input,post_attention}_layernorm.weight
    model.language_model.norm.weight
    model.visual.patch_embed.proj.weight
    model.visual.pos_embed.weight
    model.visual.blocks.{i}.{norm1,norm2}.{weight,bias}
    model.visual.blocks.{i}.attn.{qkv,proj}.{weight,bias}
    model.visual.blocks.{i}.mlp.linear_fc{1,2}.{weight,bias}
    model.visual.merger.ln_q.{weight,bias}
    model.visual.merger.mlp.0.{weight,bias}
    model.visual.merger.mlp.2.{weight,bias}
    lm_head.weight
"""
import json
import math
import os
import sys

import torch
from safetensors.torch import save_file

OUT = sys.argv[1] if len(sys.argv) > 1 else "models/_synthetic_qwen2vl"

VOCAB = 512
HIDDEN = 64
LAYERS = 2
HEADS = 4
HEAD_DIM = HIDDEN // HEADS
INTER = 128
KV_HEADS = 2

# vision tower
V_HIDDEN = 32
V_DEPTH = 2
V_HEADS = 2
V_INTER = 64
PATCH = 14
T_PATCH = 2
MERGE = 2
NUM_POS = 64  # 8x8 position grid


def rand(*shape, scale=0.05):
    return (torch.randn(*shape) * scale).to(torch.float32)


def rms_norm(w):
    return torch.ones(w)


def build_text():
    sd = {}
    sd["model.language_model.embed_tokens.weight"] = rand(VOCAB, HIDDEN, scale=0.1)
    for i in range(LAYERS):
        p = f"model.language_model.layers.{i}."
        sd[p + "self_attn.q_proj.weight"] = rand(HIDDEN, HIDDEN)
        sd[p + "self_attn.k_proj.weight"] = rand(KV_HEADS * HEAD_DIM, HIDDEN)
        sd[p + "self_attn.v_proj.weight"] = rand(KV_HEADS * HEAD_DIM, HIDDEN)
        sd[p + "self_attn.o_proj.weight"] = rand(HIDDEN, HIDDEN)
        sd[p + "mlp.gate_proj.weight"] = rand(INTER, HIDDEN)
        sd[p + "mlp.up_proj.weight"] = rand(INTER, HIDDEN)
        sd[p + "mlp.down_proj.weight"] = rand(HIDDEN, INTER)
        sd[p + "input_layernorm.weight"] = rms_norm(HIDDEN)
        sd[p + "post_attention_layernorm.weight"] = rms_norm(HIDDEN)
    sd["model.language_model.norm.weight"] = rms_norm(HIDDEN)
    sd["lm_head.weight"] = rand(VOCAB, HIDDEN, scale=0.1)
    return sd


def build_vision():
    sd = {}
    sd["model.visual.patch_embed.proj.weight"] = rand(V_HIDDEN, 3, T_PATCH, PATCH, PATCH)
    sd["model.visual.pos_embed.weight"] = rand(NUM_POS, V_HIDDEN)
    for i in range(V_DEPTH):
        p = f"model.visual.blocks.{i}."
        sd[p + "norm1.weight"] = rms_norm(V_HIDDEN)
        sd[p + "norm1.bias"] = torch.zeros(V_HIDDEN)
        sd[p + "norm2.weight"] = rms_norm(V_HIDDEN)
        sd[p + "norm2.bias"] = torch.zeros(V_HIDDEN)
        sd[p + "attn.qkv.weight"] = rand(3 * V_HIDDEN, V_HIDDEN)
        sd[p + "attn.qkv.bias"] = torch.zeros(3 * V_HIDDEN)
        sd[p + "attn.proj.weight"] = rand(V_HIDDEN, V_HIDDEN)
        sd[p + "attn.proj.bias"] = torch.zeros(V_HIDDEN)
        sd[p + "mlp.linear_fc1.weight"] = rand(V_INTER, V_HIDDEN)
        sd[p + "mlp.linear_fc1.bias"] = torch.zeros(V_INTER)
        sd[p + "mlp.linear_fc2.weight"] = rand(V_HIDDEN, V_INTER)
        sd[p + "mlp.linear_fc2.bias"] = torch.zeros(V_HIDDEN)
    merged = V_HIDDEN * MERGE * MERGE
    sd["model.visual.merger.ln_q.weight"] = rms_norm(V_HIDDEN)
    sd["model.visual.merger.ln_q.bias"] = torch.zeros(V_HIDDEN)
    sd["model.visual.merger.mlp.0.weight"] = rand(merged, merged)
    sd["model.visual.merger.mlp.0.bias"] = torch.zeros(merged)
    sd["model.visual.merger.mlp.2.weight"] = rand(HIDDEN, merged)
    sd["model.visual.merger.mlp.2.bias"] = torch.zeros(HIDDEN)
    return sd


def main():
    os.makedirs(OUT, exist_ok=True)
    sd = {}
    sd.update(build_text())
    sd.update(build_vision())
    save_file(sd, os.path.join(OUT, "model.safetensors"),
              metadata={"format": "pt"})

    config = {
        "architectures": ["Qwen2VLForConditionalGeneration"],
        "model_type": "qwen2_vl",
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "torch_dtype": "float32",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen2",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
            "use_sliding_window": False,
            "attention_dropout": 0.0,
        },
        "vision_config": {
            "depth": V_DEPTH,
            "hidden_size": V_HIDDEN,
            "intermediate_size": V_INTER,
            "num_heads": V_HEADS,
            "out_hidden_size": HIDDEN,
            "patch_size": PATCH,
            "spatial_merge_size": MERGE,
            "temporal_patch_size": T_PATCH,
            "in_chans": 3,
            "num_position_embeddings": NUM_POS,
        },
    }
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    pp = {
        "processor_class": "Qwen2VLProcessor",
        "model_type": "qwen2_vl",
        "patch_size": PATCH,
        "merge_size": MERGE,
        "temporal_patch_size": T_PATCH,
        "min_pixels": 4 * 28 * 28,
        "max_pixels": 16384 * 28 * 28,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    with open(os.path.join(OUT, "preprocessor_config.json"), "w") as f:
        json.dump(pp, f, indent=2)

    print(f"wrote {len(sd)} tensors to {OUT}")


if __name__ == "__main__":
    main()
