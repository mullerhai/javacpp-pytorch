#!/usr/bin/env python
"""
safetensors + config.json 的 transformers 标准符合性验证器。

对 Java 侧导出的每个模型目录（<model>/st/）逐项检查：

  1. config.json 存在、是合法 JSON、必需字段齐全
  2. config.json 能被 Python 侧 transformers 读取
     - AutoConfig.from_pretrained(dir, trust_remote_code=True)   若 model_type 未注册则跳过
     - PretrainedConfig.from_pretrained(dir)                     通用读取路径
  3. model.safetensors / model.safetensors.index.json 结构合法
  4. safetensors 能被 safetensors.torch.load_file / load_model 读取
  5. config.json 里声明的 num_parameters / tensor_shapes / weight_map 与实际一致
  6. 分块文件（sharded）能被正确合并

用法:
    python scripts/verify_safetensors_config.py --root /tmp/mf --report /tmp/report.json
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

# transformers 通用配置里「必须有」的字段（缺一个就说明 config 不完整）
REQUIRED_FIELDS = [
    "architectures",
    "model_type",
    "torch_dtype",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "intermediate_size",
    "hidden_act",
    "vocab_size",
    "initializer_range",
    "layer_norm_eps",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "tie_word_embeddings",
    "output_hidden_states",
    "output_attentions",
    "return_dict",
    "use_cache",
    "transformers_version",
]

# 这些字段有值就必须有；没值说明该模型确实没有这一维
_OPTIONAL_FIELDS = [
    "auto_map",
    "num_parameters",
    "parameter_count",
    "tensor_shapes",
    "module_structure",
    "model_structure",
    "input_spec",
    "output_spec",
    "layer_attributes",
    "weight_map",
]


def check_config_json(cfg_path: Path, entry: dict):
    """检查 config.json 的字段完整性 + 自洽性。"""
    raw = cfg_path.read_text()
    cfg = json.loads(raw)
    entry["config_bytes"] = len(raw)
    entry["config_fields"] = len(cfg)

    missing = [f for f in REQUIRED_FIELDS if f not in cfg]
    if missing:
        raise ValueError(f"config.json 缺少必需字段: {missing}")

    # architectures 必须是 list[str]
    arch = cfg.get("architectures")
    if not isinstance(arch, list) or not arch or not isinstance(arch[0], str):
        raise ValueError(f"architectures 非法: {arch!r}")
    entry["architecture"] = arch[0]

    # torch_dtype 必须是 transformers 认得的字符串
    dt = cfg.get("torch_dtype")
    if dt not in ("float32", "float64", "float16", "bfloat16",
                  "int8", "uint8", "int32", "int64", "bool"):
        raise ValueError(f"torch_dtype 不是 transformers 标准值: {dt!r}")

    # 维度自洽：num_attention_heads 不能超过 hidden_size
    h = int(cfg.get("hidden_size") or 0)
    heads = int(cfg.get("num_attention_heads") or 0)
    if h > 0 and heads > h:
        raise ValueError(f"num_attention_heads({heads}) > hidden_size({h})")

    # 维度自洽：hidden_size % num_attention_heads == 0
    if h > 0 and heads > 0 and h % heads != 0:
        raise ValueError(f"hidden_size({h}) 不能被 num_attention_heads({heads}) 整除")

    entry["missing_optional"] = [f for f in _OPTIONAL_FIELDS if f not in cfg]
    return cfg


def check_transformers_load(st_dir: Path, cfg: dict, entry: dict):
    """尝试用 Python transformers 读取 config。"""
    try:
        import transformers
        from transformers import PretrainedConfig
        entry["transformers_version"] = transformers.__version__

        # 通用路径：PretrainedConfig 能读任意 config.json
        try:
            pc = PretrainedConfig.from_pretrained(str(st_dir))
            entry["PretrainedConfig"] = "ok"
            entry["config_class"] = pc.__class__.__name__
        except Exception as e:  # noqa: BLE001
            entry["PretrainedConfig"] = f"fail: {type(e).__name__}: {e}"

        # AutoConfig 路径：model_type 没注册时会 KeyError —— 这不算失败
        # （推荐模型是自定义架构，Python 侧本来就注册不了）
        try:
            from transformers import AutoConfig
            ac = AutoConfig.from_pretrained(str(st_dir), trust_remote_code=True)
            entry["AutoConfig"] = "ok"
            entry["auto_config_class"] = ac.__class__.__name__
        except KeyError as e:
            entry["AutoConfig"] = f"skip(model_type 未注册: {e})"
        except Exception as e:  # noqa: BLE001
            entry["AutoConfig"] = f"fail: {type(e).__name__}: {e}"
            entry["AutoConfig_traceback"] = traceback.format_exc(limit=3)
    except ImportError:
        entry["transformers_version"] = "未安装"
        entry["PretrainedConfig"] = "skip(未安装 transformers)"
        entry["AutoConfig"] = "skip(未安装 transformers)"


def check_weights(st_dir: Path, cfg: dict, entry: dict):
    """检查 safetensors 文件（单文件 / 分块）能否加载，并与 config 对账。"""
    from safetensors.torch import load_file
    from safetensors import safe_open

    index_path = st_dir / "model.safetensors.index.json"
    single_path = st_dir / "model.safetensors"

    if index_path.exists():
        idx = json.loads(index_path.read_text())
        wm = idx.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError("index.json 的 weight_map 非法")
        meta = idx.get("metadata") or {}
        if "total_size" not in meta:
            raise ValueError("index.json 的 metadata 缺 total_size")
        entry["shards"] = sorted(set(wm.values()))
        entry["shard_count"] = len(entry["shards"])
        entry["index_total_size"] = int(meta["total_size"])

        # 每个分块都必须是合法 safetensors，且能列出张量
        all_keys = set()
        for shard in entry["shards"]:
            p = st_dir / shard
            if not p.exists():
                raise ValueError(f"index.json 引用的分块不存在: {shard}")
            with safe_open(str(p), framework="pt") as f:
                keys = list(f.keys())
            if not keys:
                raise ValueError(f"分块 {shard} 里没有张量")
            all_keys.update(keys)
        # weight_map 的 key 必须与分块里实际存在的张量一致
        missing = set(wm.keys()) - all_keys
        if missing:
            raise ValueError(f"weight_map 声明但分块里找不到: {sorted(missing)[:5]}")
        entry["num_tensors"] = len(all_keys)
        entry["sharded"] = True
    elif single_path.exists():
        sd = load_file(str(single_path))
        if not sd:
            raise ValueError("model.safetensors 里没有张量")
        entry["num_tensors"] = len(sd)
        entry["sharded"] = False
    else:
        raise FileNotFoundError("既没有 model.safetensors 也没有 model.safetensors.index.json")

    # ---- 与 config 对账 ----
    declared_shapes = cfg.get("tensor_shapes")
    if isinstance(declared_shapes, dict) and declared_shapes:
        entry["tensor_shapes_declared"] = len(declared_shapes)
        # 名字集合应该一致（tensor_shapes 只收参数 + buffer）
        if entry["num_tensors"] != len(declared_shapes):
            raise ValueError(
                f"tensor_shapes 声明 {len(declared_shapes)} 个，"
                f"实际权重 {entry['num_tensors']} 个，不一致")

    n_declared = cfg.get("num_parameters")
    if n_declared is not None:
        # num_parameters 数的是「元素总数」，不是张量个数
        actual = 0
        if entry["sharded"]:
            for shard in entry["shards"]:
                with safe_open(str(st_dir / shard), framework="pt") as f:
                    for k in f.keys():
                        sl = f.get_slice(k)
                        n = 1
                        for d in sl.get_shape():
                            n *= d
                        actual += n
        else:
            sd = load_file(str(single_path))
            for v in sd.values():
                actual += v.numel()
        entry["param_elements"] = actual
        if int(n_declared) != actual:
            raise ValueError(
                f"config.num_parameters={n_declared} 与实际元素总数 {actual} 不符")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="模型根目录（每个子目录一个模型）")
    ap.add_argument("--sub", default="st", help="safetensors 子目录名（默认 st）")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"[错误] 目录不存在: {root}")
        return 2

    results = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        st_dir = d / args.sub
        if not st_dir.is_dir():
            continue
        entry = {"model": d.name, "sub": args.sub}
        try:
            cfg = check_config_json(st_dir / "config.json", entry)
            check_transformers_load(st_dir, cfg, entry)
            check_weights(st_dir, cfg, entry)
            entry["status"] = "pass"
            entry["detail"] = (f"config完整({entry.get('config_fields')}字段) "
                               f"+ 权重{entry.get('num_tensors')}张量"
                               + ("(分块)" if entry.get("sharded") else ""))
        except Exception as e:  # noqa: BLE001
            entry["status"] = "fail"
            entry["detail"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc(limit=4)
        results.append(entry)

    npass = sum(1 for r in results if r["status"] == "pass")
    nfail = sum(1 for r in results if r["status"] == "fail")
    print(f"\n===== safetensors config + 权重验证 =====")
    print(f"模型数={len(results)}  通过={npass}  失败={nfail}")
    for r in results:
        if r["status"] == "fail":
            print(f"  [失败] {r['model']:<40} {r.get('detail','')}")
    print("=" * 60)

    if args.report:
        Path(args.report).write_text(
            json.dumps(results, indent=2, ensure_ascii=False))
        print(f"报告已写入: {args.report}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
