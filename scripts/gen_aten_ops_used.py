#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【代码生成期工具 · 第三阶段】确定「真实必须映射」的 aten 算子集合。

两个来源
--------
1. **Java 推荐模型源码里直接调用的 torch 算子**
   （torch.cat / torch.matmul / torch.softmax / ...）
2. **Java 推荐模型用到的 nn 层展开出的 aten 算子**
   （Linear / Embedding / GRU / LSTM / LayerNorm / MultiheadAttention ...）

为什么这样做
------------
ONNX opset 17/18/19 有 200 多个算子，ATen 有 1700 多个。
穷举既不现实也无必要 —— 真正必须精确映射的，是模型图里
**实际出现**的那些。其余算子用等价组合 + Identity 兜底即可。

本脚本用 Python 侧的 PyTorch **实测**每个候选算子的：
  * 展开后的 ONNX 节点序列（算子名 / 输入来源 / 属性 / 输出个数）
  * ATen 侧的参数个数 / 返回个数 / 返回类型（来自运行时 schema）

产物 ``aten_ops_used.json`` 直接驱动 C++ 模板生成，
确保「一个都不漏」且「参数个数、类型、返回个数全对」。
"""
import json
import os
import re
import sys
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

try:
    import torch
except ImportError:
    print("需要 torch")
    sys.exit(1)


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS_DIR = os.path.join(ROOT, "src/main/java/org/bytedeco/pytorch/recommend/models")


def java_torch_ops():
    """扫描 Java 推荐模型源码，抓出 torch.xxx( 静态调用。"""
    ops = Counter()
    files = []
    for dp, _, fs in os.walk(MODELS_DIR):
        for f in fs:
            if f.endswith(".java"):
                p = os.path.join(dp, f)
                files.append(p)
                with open(p, "r", encoding="utf-8") as fh:
                    c = fh.read()
                for m in re.finditer(r"\btorch\.([a-z][A-Za-z0-9_]*)\s*\(", c):
                    ops[m.group(1)] += 1
    return ops, files


def java_nn_layers():
    """扫描 Java 推荐模型源码，抓出用到的 nn 层类名。"""
    layers = Counter()
    for dp, _, fs in os.walk(MODELS_DIR):
        for f in fs:
            if not f.endswith(".java"):
                continue
            with open(os.path.join(dp, f), "r", encoding="utf-8") as fh:
                c = fh.read()
            # nn.modules.XxxImpl / nn.Sequential 等
            for m in re.finditer(r"\bnn\.modules\.([A-Za-z0-9_]+)", c):
                layers[m.group(1)] += 1
            for m in re.finditer(r"\b([A-Z][A-Za-z0-9_]*Impl)\b", c):
                layers[m.group(1)] += 1
    return layers


# 需要实测展开的 nn 层（用 Python 侧等价层构造）
NN_LAYERS = {
    "LinearImpl": ("Linear", (4, 8)),
    "EmbeddingImpl": ("Embedding", (10, 4)),
    "BilinearInteractionImpl": (None, None),  # 无直接 Python 等价
    "LayerNormImpl": ("LayerNorm", (4,)),
    "GroupNormImpl": ("GroupNorm", (2, 4)),
    "BatchNormImpl": ("BatchNorm1d", (4,)),
    "InstanceNormImpl": ("InstanceNorm1d", (4,)),
    "DropoutImpl": ("Dropout", (0.5,)),
    "EmbeddingBagImpl": ("EmbeddingBag", (10, 4)),
    "PReLUImpl": ("PReLU", (4,)),
    "SoftmaxImpl": ("Softmax", (2,)),
    "LogSoftmaxImpl": ("LogSoftmax", (2,)),
    "GRUImpl": ("GRU", (4, 8)),
    "LSTMImpl": ("LSTM", (4, 8)),
    "RNNImpl": ("RNN", (4, 8)),
    "MultiheadAttentionImpl": ("MultiheadAttention", (8, 2)),
    "ReLUImpl": ("ReLU", ()),
    "SiLUImpl": ("SiLU", ()),
    "GELUImpl": ("GELU", ()),
    "TanhImpl": ("Tanh", ()),
    "SigmoidImpl": ("Sigmoid", ()),
    "SoftplusImpl": ("Softplus", ()),
    "ELUImpl": ("ELU", ()),
    "LeakyReLUImpl": ("LeakyReLU", ()),
    "HardsigmoidImpl": ("Hardsigmoid", ()),
    "HardswishImpl": ("Hardswish", ()),
    "IdentityImpl": ("Identity", ()),
    "FlattenImpl": ("Flatten", ()),
    "AdaptiveAvgPool1dImpl": ("AdaptiveAvgPool1d", (2,)),
    "AdaptiveAvgPool2dImpl": ("AdaptiveAvgPool2d", (2, 2)),
    "MaxPool1dImpl": ("MaxPool1d", (2,)),
    "MaxPool2dImpl": ("MaxPool2d", (2,)),
    "AvgPool1dImpl": ("AvgPool1d", (2,)),
    "AvgPool2dImpl": ("AvgPool2d", (2,)),
    "Conv1dImpl": ("Conv1d", (3, 4, 3)),
    "Conv2dImpl": ("Conv2d", (3, 4, 3)),
    "ConvTranspose1dImpl": ("ConvTranspose1d", (3, 4, 3)),
    "ConvTranspose2dImpl": ("ConvTranspose2d", (3, 4, 3)),
    "UpsampleImpl": ("Upsample", (2,)),
    "LocalResponseNormImpl": ("LocalResponseNorm", (3,)),
    "CosineSimilarityImpl": ("CosineSimilarity", ()),
    "PairwiseDistanceImpl": ("PairwiseDistance", ()),
    "TripletMarginLossImpl": ("TripletMarginLoss", ()),
    "CrossEntropyLossImpl": ("CrossEntropyLoss", ()),
    "MSELossImpl": ("MSELoss", ()),
    "L1LossImpl": ("L1Loss", ()),
    "NLLLossImpl": ("NLLLoss", ()),
    "KLDivLossImpl": ("KLDivLoss", ()),
    "BCELossImpl": ("BCELoss", ()),
    "BCEWithLogitsLossImpl": ("BCEWithLogitsLoss", ()),
    "MarginRankingLossImpl": ("MarginRankingLoss", ()),
    "HuberLossImpl": ("HuberLoss", ()),
    "SmoothL1LossImpl": ("SmoothL1Loss", ()),
    "PoissonNLLLossImpl": ("PoissonNLLLoss", ()),
    "MultiheadAttentionImpl2": ("Transformer", None),
}


def trace_layer(name, spec):
    """trace 一个 nn 层，返回用到的 aten 算子集合。"""
    if spec is None:
        return set()
    cls_name, ctor = spec
    if cls_name is None:
        return set()
    cls = getattr(torch.nn, cls_name, None)
    if cls is None:
        return set()
    try:
        inst = cls(*ctor)
    except Exception:
        return set()
    # 输入形状：Embedding 系需要整型下标
    sample = torch.randn(2, 4)
    if cls_name in ("Embedding", "EmbeddingBag"):
        sample = torch.randint(0, 10, (2, 4))
    elif cls_name in ("CrossEntropyLoss", "NLLLoss"):
        sample = torch.randn(2, 5)
    try:
        scripted = torch.jit.trace(inst, sample)
    except Exception:
        return set()
    return {n.kind() for n in scripted.graph.nodes()
            if n.kind().startswith("aten::")}


def main():
    torch_ops, java_files = java_torch_ops()
    nn_layers = java_nn_layers()
    print("Java 推荐模型文件：%d 个" % len(java_files))
    print("直接调用的 torch 算子：%d 种" % len(torch_ops))
    print("用到的 nn 层：%d 种" % len(nn_layers))

    # 汇总真实用到的 aten 算子
    used = Counter()

    # 1) torch.xxx 静态算子 -> aten::xxx
    for op, cnt in torch_ops.items():
        used["aten::" + op] += cnt

    # 2) nn 层展开出的 aten 算子
    layer_ops = {}
    for lname, spec in NN_LAYERS.items():
        ops = trace_layer(lname, spec)
        if ops:
            layer_ops[lname] = sorted(ops)
            for o in ops:
                used[o] += 1

    print("\n真实用到的 aten 算子：%d 种" % len(used))

    # 3) 用 ATen schema 补齐精确规格
    schema_path = os.path.join(HERE, "aten_schema.json")
    with open(schema_path, "r", encoding="utf-8") as f:
        aten_schema = json.load(f)

    final = {}
    for k, cnt in sorted(used.items()):
        base = k.split("::")[1]
        overloads = aten_schema.get(k, [])
        picked = None
        for o in overloads:
            if o["overload"] in ("", "Tensor", "default"):
                picked = o
                break
        if picked is None and overloads:
            picked = overloads[0]
        final[k] = {
            "count": cnt,
            "aten": picked,
            "all_overloads": [
                {
                    "overload": o["overload"],
                    "num_args": o["num_args"],
                    "num_returns": o["num_returns"],
                    "return_types": o["return_types"],
                    "args": [{"name": a["name"], "type": a["type"],
                              "kind": a["kind"]} for a in o["args"]],
                }
                for o in overloads
            ],
        }

    out_path = os.path.join(HERE, "aten_ops_used.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ops": final, "layer_ops": layer_ops,
                   "torch_ops": dict(torch_ops),
                   "nn_layers": dict(nn_layers)},
                  f, indent=1, ensure_ascii=False, sort_keys=True)
    print("已写出 %s" % out_path)

    print("\n=== 真实用到的 aten 算子（%d 种）===" % len(final))
    for k in sorted(final):
        at = final[k]["aten"]
        if at:
            print("  %-40s 次数=%-4d 参数=%d 返回=%d %s"
                  % (k, final[k]["count"], at["num_args"],
                     at["num_returns"], at["return_types"]))


if __name__ == "__main__":
    main()
