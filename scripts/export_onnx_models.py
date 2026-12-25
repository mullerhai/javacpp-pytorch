#!/usr/bin/env python3
"""
Export models to ONNX with the *reference* PyTorch stack, for the Java side to
load and cross-validate.

The Java bindings implement their own ONNX importer (pure C++ protobuf reader,
no Python / onnxruntime dependency). To prove it works, we generate ONNX files
here with the official Python `torch.onnx.export`, then load them in Java via
`ModelLoader.loadOnnx` / `ModelLoader.loadOnnxAsModule` and compare the forward
output against the reference.

Outputs (under --out-dir):
  <name>.onnx            the exported model
  <name>.npz             reference input/output tensors for the Java check
  <name>.json            metadata (input names, shapes, dtype, expected output)

Usage:
  python3 scripts/export_onnx_models.py --out-dir models/_onnx
  python3 scripts/export_onnx_models.py --out-dir models/_onnx --only qwen
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def log(msg: str) -> None:
    print(f"[export_onnx] {msg}", flush=True)


# ---------------------------------------------------------------------------
# A handful of structurally diverse modules. These are deliberately NOT the
# recommendation models (those live in Java); they exist to exercise every
# ONNX op family the Java importer has to handle:
#   * MatMul / Gemm / Add / Mul / Relu / Tanh / Sigmoid / Softmax
#   * Transpose / Reshape / Concat / Slice / Unsqueeze / Squeeze / Expand
#   * BatchNormalization / LayerNormalization / GroupNormalization
#   * Conv2d / MaxPool2d / AvgPool2d / AdaptiveAvgPool2d
#   * ReduceMean / ReduceSum / ArgMax / Gather
#   * MultiHeadAttention (attention)
#   * Embedding / one-hot / cross-entropy style ops
# ---------------------------------------------------------------------------


class TinyMLP(nn.Module):
    def __init__(self, d_in=64, d_hidden=128, d_out=32):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        h = self.act(self.fc1(x))
        h = self.norm(h)
        return self.fc2(h)


class ConvBlock(nn.Module):
    def __init__(self, c_in=3, c_out=8, k=3):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, padding=1)
        self.bn = nn.BatchNorm2d(c_out)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(c_out * 8 * 8, 10)

    def forward(self, x):
        h = self.pool(torch.relu(self.bn(self.conv(x))))
        return self.fc(h.flatten(1))


class AttentionBlock(nn.Module):
    def __init__(self, d=64, h=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.ln1(x + a)
        return self.ln2(x + self.ff(x))


class EmbeddingNet(nn.Module):
    def __init__(self, vocab=256, d=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.fc = nn.Linear(d, vocab)

    def forward(self, ids):
        e = self.emb(ids)
        out, _ = self.gru(e)
        return self.fc(out)


class ReductionNet(nn.Module):
    """Exercises Reduce*/ArgMax/Gather/Softmax/Concat."""

    def __init__(self, d=64):
        super().__init__()
        self.fc = nn.Linear(d, d)
        self.head = nn.Linear(2 * d, 10)

    def forward(self, x):
        h = torch.tanh(self.fc(x))
        pooled = h.mean(dim=1)
        mx = h.max(dim=1).values
        cat = torch.cat([pooled, mx], dim=-1)
        return self.head(cat)


class NormalizationNet(nn.Module):
    """GroupNorm / InstanceNorm-ish / softplus / silu chains."""

    def __init__(self, c=16, g=4):
        super().__init__()
        self.gn = nn.GroupNorm(g, c)
        self.conv = nn.Conv2d(c, c, 1)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        h = self.gn(x)
        h = torch.nn.functional.silu(self.conv(h))
        return self.out(h)


class SmallTransformer(nn.Module):
    """Encoder layer stack — the closest thing to an LLM in ONNX."""

    def __init__(self, d=64, h=4, layers=2, vocab=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, 16, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=h, dim_feedforward=4 * d,
            batch_first=True, dropout=0.0, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.lm = nn.Linear(d, vocab)

    def forward(self, ids):
        x = self.emb(ids) + self.pos[:, : ids.shape[1], :]
        h = self.enc(x)
        return self.lm(h)


class LoopNet(nn.Module):
    """Static unrolled loop — exercises shape-stable control flow."""

    def __init__(self, d=32):
        super().__init__()
        self.f = nn.Linear(d, d)
        self.g = nn.Linear(d, d)

    def forward(self, x):
        h = x
        for _ in range(3):
            h = torch.sigmoid(self.f(h)) + h
        return self.g(h)


MODELS = {
    "tiny_mlp": (TinyMLP, (2, 64), (2, 32)),
    "conv_block": (ConvBlock, (2, 3, 16, 16), (2, 10)),
    "attention": (AttentionBlock, (2, 5, 64), (2, 5, 64)),
    "embedding_gru": (EmbeddingNet, (2, 6), (2, 6, 256)),
    "reduction": (ReductionNet, (2, 7, 64), (2, 10)),
    "normalization": (NormalizationNet, (2, 16, 8, 8), (2, 16, 8, 8)),
    "small_transformer": (SmallTransformer, (2, 6), (2, 6, 128)),
    "unrolled_loop": (LoopNet, (2, 32), (2, 32)),
}

# Models whose input is an index tensor (Embedding / one-hot style) rather than
# a float feature tensor. Their inputs must be int64.
INT_INPUT_MODELS = {"embedding_gru", "small_transformer"}
# Upper bound for the random integer ids (must stay inside the embedding table).
INT_INPUT_MAX = {"embedding_gru": 256, "small_transformer": 128}


def export_one(name, cls, in_shape, out_shape, out_dir: Path, opset: int) -> bool:
    torch.manual_seed(1234)
    model = cls().eval()

    if name in INT_INPUT_MODELS:
        x = torch.randint(0, INT_INPUT_MAX[name], in_shape, dtype=torch.long)
    else:
        x = torch.randn(*in_shape)
    with torch.no_grad():
        ref_out = model(x)

    path = out_dir / f"{name}.onnx"
    try:
        torch.onnx.export(
            model,
            (x,),
            str(path),
            input_names=["input"],
            output_names=["output"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    except Exception as e:  # noqa: BLE001
        log(f"FAIL export {name}: {type(e).__name__}: {e}")
        return False

    # Reference tensors for the Java-side comparison.
    np.savez(out_dir / f"{name}.npz", input=x.numpy(), output=ref_out.numpy())

    # Raw little-endian dumps so the Java side can read them without numpy.
    x.contiguous().cpu().numpy().astype(
        np.int64 if x.dtype == torch.int64 else np.float32
    ).tofile(out_dir / f"{name}.input.bin")
    ref_out.contiguous().cpu().numpy().astype(np.float32).tofile(
        out_dir / f"{name}.output.bin")

    meta = {
        "name": name,
        "onnx": path.name,
        "opset": opset,
        "input_name": "input",
        "input_shape": list(in_shape),
        "output_name": "output",
        "output_shape": list(ref_out.shape),
        "dtype": str(x.dtype),
        "input_dtype": "int64" if x.dtype == torch.int64 else "float32",
        "input_checksum": float(x.double().sum()),
        "output_checksum": float(ref_out.double().sum()),
        "output_head": [round(float(v), 6) for v in ref_out.flatten()[:8]],
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
    log(f"OK {name}: {path.name} in={in_shape} out={list(ref_out.shape)}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("models/_onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    total = 0
    for name, (cls, in_shape, _out) in MODELS.items():
        if args.only and args.only not in name:
            continue
        total += 1
        if export_one(name, cls, in_shape, _out, args.out_dir, args.opset):
            ok += 1
    log(f"exported {ok}/{total} models to {args.out_dir}")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
