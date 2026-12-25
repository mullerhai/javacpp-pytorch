#!/usr/bin/env python3
"""用 PyTorch 官方 aoti_load_package 加载 Java 导出的 .pt2 并做真实推理。

这是对 AOTI 产物最权威的检验：
  * Python 官方的包解析器必须能读懂 archive_format / serialization_id 等；
  * dlopen 出来的 .wrapper.so 必须能被 Python 官方 runtime 成功调用；
  * 推理结果必须和 HF transformers 的 eager 结果一致。
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path


def inspect_package(pt2: Path) -> dict:
    """列出 .pt2 包内结构，确认是真正的 AOTInductor 包。

    官方布局（见 torch/export/pt2_archive/_package.py）：
        <root>/archive_format          -> b"pt2"
        <root>/archive_version         -> b"0"
        <root>/.data/version           ->  zip 格式版本
        <root>/byteorder               -> b"little"
        <root>/.data/serialization_id
        <root>/data/aotinductor/<model>/<model>.wrapper.so
        <root>/data/aotinductor/<model>/<model>.wrapper_metadata.json
    其中 <root> 是包内第一个条目的第一级目录名（通常就是模型名）。
    """
    info = {}
    with zipfile.ZipFile(pt2) as z:
        names = z.namelist()
        root = names[0].split("/")[0] if names else ""
        info["root"] = root
        info["entries"] = names
        info["has_so"] = any(n.endswith(".wrapper.so") for n in names)
        info["has_metadata_json"] = any(n.endswith(".wrapper_metadata.json") for n in names)

        def read(rel: str):
            full = f"{root}/{rel}"
            if full in names:
                return z.read(full).decode().strip()
            return None

        info["archive_format"] = read("archive_format")
        info["archive_version"] = read("archive_version")
        info["byteorder"] = read("byteorder")
        info["serialization_id"] = read(".data/serialization_id")
        info["zip_version"] = read(".data/version")

        # 抽出 metadata.json 内容
        for n in names:
            if n.endswith(".wrapper_metadata.json"):
                info["metadata"] = json.loads(z.read(n).decode())
                break
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt2", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--model-name", default=None,
                    help="包内 data/aotinductor/<model>/ 的目录名，默认取 .pt2 文件名")
    ap.add_argument("--prompt", default="用一句话介绍一下你自己。")
    args = ap.parse_args()

    import torch

    print("=" * 70)
    print("A. .pt2 包结构检查")
    print("=" * 70)
    info = inspect_package(args.pt2)
    for k, v in info.items():
        if k == "entries":
            print(f"  entries ({len(v)}):")
            for n in v:
                print(f"    - {n}")
        else:
            print(f"  {k} = {v}")
    if not info["has_so"]:
        print("  [FAIL] 缺少 .wrapper.so —— 这不是真正的 AOTI 包")
        return 1
    if not info["has_metadata_json"]:
        print("  [FAIL] 缺少 .wrapper_metadata.json")
        return 1
    if info.get("archive_format") != "pt2":
        print(f"  [FAIL] archive_format={info.get('archive_format')} != pt2")
        return 1
    print("  [PASS] 是真正的 AOTInductor .pt2 包")

    print()
    print("=" * 70)
    print("B. PyTorch 官方 aoti_load_package 加载 + 推理")
    print("=" * 70)
    model_name = args.model_name or args.pt2.stem
    print(f"  model_name = {model_name}")
    package = torch._inductor.aoti_load_package(str(args.pt2), model_name)
    print(f"  [PASS] aoti_load_package 成功 -> {type(package)}")

    # 官方 loader 返回一个 callable，签名与导出时的 example inputs 一致。
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    ids = tok(args.prompt, return_tensors="pt").input_ids
    print(f"  prompt tokens = {ids.shape[1]}")

    dev = args.device
    ids_dev = ids.to(dev)

    # package 可能需要 (input_ids) 或 (input_ids, ...) 的元组。
    try:
        out = package(ids_dev)
    except TypeError:
        out = package((ids_dev,))
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = out.to("cpu")
    print(f"  [PASS] AOTI 推理成功 -> logits {tuple(out.shape)}")

    print()
    print("=" * 70)
    print("C. 与 HF transformers eager 对比")
    print("=" * 70)
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), torch_dtype=torch.float32
    ).eval()
    with torch.no_grad():
        ref = hf(ids).logits.float()

    diff = (out.float() - ref).abs().max().item()
    scale = ref.abs().max().item()
    print(f"  ref  logits max|s| = {scale:.4f}")
    print(f"  aoti vs hf maxAbsDiff = {diff:.6f}")
    rel = diff / max(scale, 1e-9)
    print(f"  相对误差 = {rel:.6%}")

    same_top1 = out.argmax(-1).eq(ref.argmax(-1)).all().item()
    print(f"  argmax 全部一致 = {same_top1}")

    ok = rel < 0.05
    print(f"  [{'PASS' if ok else 'FAIL'}] 数值等价性（相对误差 < 5%）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
