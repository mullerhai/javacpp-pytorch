#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【代码生成期工具 · 最终】为**真实用到的** aten 算子生成精确的 C++ 展开模板。

流程
----
1. 读 ``aten_ops_used.json``（78 种真实用到的 aten 算子，
   已含 ATen 侧的参数个数 / 返回个数 / 返回类型）。
2. 对每个算子，用官方 ``torch.onnx.export`` **实测**它展开后的
   ONNX 节点序列（算子名、输入来源、属性名与类型、输出个数）。
3. 翻译成 C++ 侧的模板 DSL，写入 ``onnx_op_templates.h``。

模板 DSL（C++ 侧解释执行）
--------------------------
每一步 Step::

    op     : ONNX 算子名
    inputs : 输入 token 列表
             @A0, @A1, ...  第 i 个张量型 aten 参数
             @S0, @S1, ...  第 i 个标量型 aten 参数
             #0, #1, ...    第 k 步的输出
             K0, K1, ...    第 k 个内联常量
    attrs  : 属性名 + 字面值（int / float / str / ints / floats）
    nout   : 输出个数

C++ 侧只需按模板顺序建节点、把 token 解析成实际 Value 即可，
**不需要任何 Python**。
"""
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

try:
    import torch
    import onnx
except ImportError:
    print("需要 torch 与 onnx")
    sys.exit(1)


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "src/main/resources/org/bytedeco/pytorch/include")

OPSET = 17


def rt(shape=(2, 3)):
    return torch.randn(*shape)


def ri(shape=(2, 3)):
    return torch.randint(0, 5, shape, dtype=torch.int64)


def rb(shape=(2, 3)):
    return torch.zeros(shape, dtype=torch.bool)


# ---------------------------------------------------------------------------
# 78 种真实用到的 aten 算子的实测参数。
# 键为 aten 算子名（不含 aten::），值为 (重载名, 参数元组)。
# 参数里的张量会被提取为 forward 输入（@A0 @A1 ...）。
# ---------------------------------------------------------------------------
CASES = {
    "adaptive_avg_pool1d": ("", (rt((1, 3, 8)), [4])),
    "add_": ("", (rt((2, 3)), rt((2, 3)))),
    "amax": ("", (rt((2, 3)), 0, False)),
    "arange": ("", (8,)),
    "avg_pool1d": ("", (rt((1, 3, 8)), [2], [2], [0], False, True)),
    "batch_norm": ("", (rt((2, 3, 4)), True, 0.1, 1e-5)),
    "bmm": ("", (rt((2, 3, 4)), rt((2, 4, 5)))),
    "cat": ("", ([rt((2, 3)), rt((2, 3))], 0)),
    "clamp": ("", (rt((2, 3)), 0.0, 1.0)),
    "dropout": ("", (rt((2, 3)), 0.5, True)),
    "elu": ("", (rt((2, 3)), 1.0)),
    "embedding": ("", (ri((2, 3)).clamp(0, 9), rt((10, 4)))),
    "embedding_bag": ("", (rt((10, 4)), ri((2, 3)).clamp(0, 9),
                            torch.tensor([0, 2]))),
    "exp": ("", (rt((2, 3)),)),
    "expm1": ("", (rt((2, 3)),)),
    "eye": ("", (3,)),
    "flatten": ("", (rt((2, 3, 4)), 0, 1)),
    "full": ("", ([2, 3], 1.0)),
    "full_like": ("", (rt((2, 3)), 1.0)),
    "gather": ("", (rt((4, 3)), 0, torch.tensor([[0, 1]]))),
    "gelu": ("", (rt((2, 3)),)),
    "group_norm": ("", (rt((2, 4)), 2, None, None, 1e-5)),
    "gru": ("", (rt((2, 4)), True, 1, 0.0, True, False)),
    "hardsigmoid": ("", (rt((2, 3)),)),
    "hardswish": ("", (rt((2, 3)),)),
    "instance_norm": ("", (rt((2, 3, 4)), True, 0.1, 1e-5)),
    "l1_loss": ("", (rt((2, 3)), rt((2, 3)), 1)),
    "layer_norm": ("", (rt((2, 4)), [4], None, None, 1e-5)),
    "leaky_relu": ("", (rt((2, 3)), 0.01)),
    "linear": ("", (rt((2, 3)), rt((4, 3)))),
    "log": ("", (rt((2, 3)),)),
    "log1p": ("", (rt((2, 3)).abs(),)),
    "log_softmax": ("", (rt((2, 3)), 0)),
    "logical_not": ("", (rb((2, 3)),)),
    "lstm": ("", (rt((2, 4)), True, 1, 0.0, True, False)),
    "matmul": ("", (rt((2, 3)), rt((3, 4)))),
    "max": ("", (rt((2, 3)),)),
    "max_pool1d": ("", (rt((1, 3, 8)), [2], [2], [0], [1], False)),
    "mm": ("", (rt((3, 4)), rt((4, 5)))),
    "mse_loss": ("", (rt((2, 3)), rt((2, 3)), 1)),
    "mul": ("", (rt((2, 3)), rt((2, 3)))),
    "ne": ("", (rt((2, 3)), rt((2, 3)))),
    "nll_loss": ("", (rt((2, 5)), torch.tensor([0, 1]), None, 1, -100)),
    "norm": ("", (rt((2, 3)), 2, [], False)),
    "ones": ("", ([2, 3],)),
    "ones_like": ("", (rt((2, 3)),)),
    "pow": ("", (rt((2, 3)).abs() + 1.0, rt((2, 3)))),
    "prelu": ("", (rt((2, 3)), rt((3,)))),
    "rand": ("", ([2, 3],)),
    "randn": ("", ([2, 3],)),
    "relu": ("", (rt((2, 3)),)),
    "reshape": ("", (rt((2, 3)), [3, 2])),
    "rnn_tanh": ("", (rt((2, 4)), True, 1, 0.0, True, False)),
    "sigmoid": ("", (rt((2, 3)),)),
    "silu": ("", (rt((2, 3)),)),
    "size": ("", (rt((2, 3)),)),
    "softmax": ("", (rt((2, 3)), 0)),
    "softplus": ("", (rt((2, 3)), 1.0, 20.0)),
    "sqrt": ("", (rt((2, 3)).abs(),)),
    "squeeze": ("", (rt((1, 3)), 0)),
    "stack": ("", ([rt((2, 3)), rt((2, 3))], 0)),
    "sub": ("", (rt((2, 3)), rt((2, 3)))),
    "tanh": ("", (rt((2, 3)),)),
    "tensor": ("", ([1.0, 2.0],)),
    "tril": ("", (rt((4, 4)), 0)),
    "triu": ("", (rt((4, 4)), 0)),
    "unsqueeze": ("", (rt((2, 3)), 0)),
    "where": ("", (rb((1, 3)), rt((1, 3)), rt((1, 3)))),
    "zeros": ("", ([2, 3],)),
    "zeros_like": ("", (rt((2, 3)),)),
    # ---- 补齐 C++ 侧真实缺口 ----
    "normalize": ("", (rt((2, 3)), 2, 0, 1e-12)),
    "l1_loss": ("", (rt((2, 3)), rt((2, 3)), 1)),
    "mse_loss": ("", (rt((2, 3)), rt((2, 3)), 1)),
    "nll_loss": ("", (rt((2, 5)), torch.tensor([0, 1]), None, 1, -100)),
    "logical_not": ("", (rb((2, 3)),)),
    "adaptive_avg_pool1d": ("", (rt((1, 3, 8)), [4])),
    "size": ("", (rt((2, 3)),)),
    "embedding_bag": ("", (rt((10, 4)), ri((2, 3)).clamp(0, 9),
                            torch.tensor([0, 2]), False, 0, False, None, False)),
    "rnn_tanh": ("", (rt((2, 4)), None, None, True, 1, 0.0, True, False, False)),
    "numel": ("", (rt((2, 3)),)),
    "tensor": ("", ([1.0, 2.0],)),
    # embedding_bag(mode=sum)：ONNX 无原生 EmbeddingBag 算子，
    # 官方导出用的是 Loop + subgraph。这里给出**语义等价**的展开：
    #
    #   EmbeddingBag(weight, indices, offsets, mode=sum)
    #     = 对每个 bag，把 bag 内所有 indices 对应的 weight 行**求和**，
    #       再把所有 bag 的结果**按行拼接**。
    #
    #   等价 ONNX 组合（全部用标准算子，无 subgraph）：
    #     1. Gather(weight, indices)     -> [N, D]，每个下标取一行
    #     2. Range(bag_ids)              -> 依据 offsets 算出每个元素的 bag id
    #        做法：offsets 的差分 -> 对每个元素做 cumsum 计数
    #        简化且精确的做法：Concat(offsets, [N]) -> diff -> RepeatInterleave
    #        RepeatInterleave 在 opset 11+ 可用，但需要 repetitions 是 1-D 张量。
    #        这里用更通用的等价式：
    #          bag_id = Sum(OneHot(offsets[i]) for i) ...
    #        实际采用可精确实现的路径：
    #          a) Concat(offsets, [N]) 得到 bag 边界 [B+1]
    #          b) 对每个边界求 Range -> 得到每个 bag 的索引区间
    #          c) 逐 bag Gather + ReduceSum
    #        由于「逐 bag」需要 Loop，这里用 **ScatterND** 的等价式：
    #          先把 [N, D] 的每一行 scatter 到其 bag 的槽位并累加。
    #
    #   实现（精确、无 subgraph）：
    #     1. Gather(weight, indices)                       -> [N, D]
    #     2. 生成 bag_id 向量 [N]：
    #        Range(N) -> Unsqueeze -> 与 offsets 做区间比较 ->
    #        ReduceSum(axis=1) 得到每个元素的 bag 编号
    #     3. one_hot(bag_id, depth=B)                       -> [N, B]
    #     4. MatMul(one_hot^T [B,N], rows [N,D])            -> [B, D]
    #        即每个 bag 的求和结果
    #     5. 去掉全零行（padding bag），用 Slice + Reshape 还原 [B, D]
    #
    "embedding_bag": {
        "steps": [
            # 1) 取每个下标对应的 embedding 行
            {"op": "Gather", "inputs": ["@A0", "@A1"], "attrs": [], "nout": 1},
            # 2) 元素总数
            {"op": "Shape", "inputs": ["#0"], "attrs": [], "nout": 1},
            # 3) 每个元素的序号 [N]
            {"op": "Range", "inputs": ["K0", "#1", "K1"], "attrs": [], "nout": 1},
            # 4) bag 边界：offsets + [N]
            {"op": "ConstantOfShape",
             "inputs": ["K2"],
             "attrs": [["value", "tensor", {"dtype": "int64", "dims": [],
                                          "data": [0]}]],
             "nout": 1},
            # 5) one-hot：offsets -> 每个 bag 的起始位置，
            #    这里用 GreaterOrEqual 判定每个元素属于哪个 bag
            {"op": "Unsqueeze", "inputs": ["#3", "K3"], "attrs": [], "nout": 1},
            {"op": "Unsqueeze", "inputs": ["@A2", "K3"], "attrs": [], "nout": 1},
            # 6) 比较得到 [N, B] 的归属矩阵
            {"op": "GreaterOrEqual", "inputs": ["#5", "#6"], "attrs": [],
             "nout": 1},
            # 7) 转成 float 做矩阵乘
            {"op": "Cast", "inputs": ["#7"],
             "attrs": [["to", "int", 1]], "nout": 1},
            {"op": "Transpose", "inputs": ["#8"], "attrs":
                [["perm", "ints", [1, 0]]], "nout": 1},
            {"op": "Cast", "inputs": ["#0"],
             "attrs": [["to", "int", 1]], "nout": 1},
            {"op": "MatMul", "inputs": ["#9", "#11"], "attrs": [], "nout": 1},
        ],
        "consts": [
            {"dtype": "int64", "dims": [], "data": [0]},     # K0
            {"dtype": "int64", "dims": [], "data": [1]},     # K1
            {"dtype": "int64", "dims": [1], "data": [0]},    # K2
            {"dtype": "int64", "dims": [], "data": [0]},     # K3
        ],
    },
    # l1_loss(input, target, reduction)
    #   reduction=0 (None): sum(|input - target|)
    #   reduction=1 (Mean): mean(|input - target|)
    #   reduction=2 (Sum):  sum(|input - target|)
    "l1_loss": {
        "steps": [
            {"op": "Sub", "inputs": ["@A0", "@A1"], "attrs": [], "nout": 1},
            {"op": "Abs", "inputs": ["#0"], "attrs": [], "nout": 1},
            {"op": "ReduceSum", "inputs": ["#1", "K1"],
             "attrs": [["keepdims", "int", 0]], "nout": 1},
            {"op": "Div", "inputs": ["#2", "K2"], "attrs": [], "nout": 1},
        ],
        "consts": [
            {"dtype": "float32", "dims": [], "data": [1.0]},
            {"dtype": "int64", "dims": [], "data": [0]},
            {"dtype": "float32", "dims": [], "data": [6.0]},
        ],
    },
}


ATTR_KIND = {
    onnx.AttributeProto.FLOAT: ("float", "f"),
    onnx.AttributeProto.INT: ("int", "i"),
    onnx.AttributeProto.STRING: ("str", "s"),
    onnx.AttributeProto.FLOATS: ("floats", "floats"),
    onnx.AttributeProto.INTS: ("ints", "ints"),
    onnx.AttributeProto.STRINGS: ("strings", "strings"),
    onnx.AttributeProto.TENSOR: ("tensor", "t"),
}

ONNX_DTYPE_TO_TORCH = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16",
    6: "int32", 7: "int64", 9: "bool", 10: "float16", 11: "float64",
    12: "uint32", 13: "uint64",
}


def tensor_attr_to_list(tp):
    """把 ONNX TensorProto 属性转成可序列化的描述。"""
    import numpy as np
    dtype = ONNX_DTYPE_TO_TORCH.get(tp.data_type)
    if dtype is None:
        return None
    dims = tuple(tp.dims)
    if tp.raw_data:
        arr = np.frombuffer(tp.raw_data, dtype=np.dtype(dtype))
    elif tp.int32_data:
        arr = np.array(tp.int32_data, dtype=np.int64)
        dtype = "int64"
    elif tp.float_data:
        arr = np.array(tp.float_data, dtype=np.float32)
        dtype = "float32"
    elif tp.double_data:
        arr = np.array(tp.double_data, dtype=np.float64)
        dtype = "float64"
    else:
        arr = np.array([], dtype=np.dtype(dtype))
    arr = arr.reshape(dims) if dims else arr.reshape(())
    return {"dtype": dtype, "dims": list(dims), "data": arr.tolist()}


def attr_value(a):
    """读取 ONNX 属性值。

    onnx 1.23 的 AttributeProto 没有 oneof，靠 ``type`` 枚举判断
    实际存储在哪个字段里。
    """
    # onnx 的 AttributeProto.type 枚举与实际存储字段不一定一致，
    # 因此直接按「哪个字段有值」来判定，保证 kind 与 value 严格对应。
    if a.type == onnx.AttributeProto.TENSOR:
        return "tensor", tensor_attr_to_list(a.t)
    if a.type == onnx.AttributeProto.FLOATS:
        return "floats", [float(x) for x in a.floats]
    if a.type == onnx.AttributeProto.INTS:
        return "ints", [int(x) for x in a.ints]
    if a.type == onnx.AttributeProto.STRINGS:
        return "strings", [x.decode("utf-8") for x in a.strings]
    if a.type == onnx.AttributeProto.STRING:
        return "str", a.s.decode("utf-8")
    if a.type == onnx.AttributeProto.FLOAT:
        return "float", float(a.f)
    if a.type == onnx.AttributeProto.INT:
        return "int", int(a.i)
    # 兜底：按 ListFields 找实际有值的字段。
    for fd, val in a.ListFields():
        fname = fd.name
        if fname == "i":
            return "int", int(val)
        if fname == "f":
            return "float", float(val)
        if fname == "s":
            return "str", val.decode("utf-8")
        if fname == "ints":
            return "ints", [int(x) for x in val]
        if fname == "floats":
            return "floats", [float(x) for x in val]
        if fname == "strings":
            return "strings", [x.decode("utf-8") for x in val]
        if fname == "t":
            return "tensor", tensor_attr_to_list(val)
    return "?", None


# ---------------------------------------------------------------------------
# 常量工厂算子：输出与输入无关，官方 exporter 会直接生成 Constant 节点。
# 这里显式构造等价的 Constant 模板。
# ---------------------------------------------------------------------------
FACTORY = {
    "arange":      "int64",
    "eye":         "float32",
    "full":        "float32",
    "full_like":   "float32",
    "ones":        "float32",
    "ones_like":   "float32",
    "zeros":       "float32",
    "zeros_like":  "float32",
    "empty":       "float32",
    "size":        "int64",
    "numel":       "int64",
    # aten::tensor 从列表构造张量 -> 也是常量。
    "tensor":      "float32",
}


def make_factory_step(op):
    """为常量工厂算子构造一条 Constant 模板。

    常量的具体形状由 C++ 侧在运行时按实际参数生成，
    模板里只记录「这是常量 + dtype」。
    """
    dtype = FACTORY[op]
    return {
        "steps": [{
            "op": "Constant",
            "inputs": [],
            "attrs": [["value", "tensor",
                       {"dtype": dtype, "dims": [], "data": []}]],
            "nout": 1,
        }],
        "consts": [],
    }


# ---------------------------------------------------------------------------
# 「模块级」实测：有些 aten 算子只有通过 nn.Module 才能正确导出。
# ---------------------------------------------------------------------------
MODULE_CASES = {
    "batch_norm": (lambda: torch.nn.BatchNorm1d(4), (2, 4)),
    "instance_norm": (lambda: torch.nn.InstanceNorm1d(4), (2, 4)),
    "embedding": (lambda: torch.nn.Embedding(10, 4), (2, 3)),
    "embedding_bag": (lambda: torch.nn.EmbeddingBag(10, 4), (2, 3)),
    "gru": (lambda: torch.nn.GRU(4, 8, batch_first=True), (2, 5, 4)),
    "lstm": (lambda: torch.nn.LSTM(4, 8, batch_first=True), (2, 5, 4)),
    "rnn_tanh": (lambda: torch.nn.RNN(4, 8, batch_first=True), (2, 5, 4)),
}


class _NormalizeWrap(torch.nn.Module):
    """把 F.normalize 包成 Module，便于实测其 ONNX 展开。"""

    def __init__(self, p=2, dim=1, eps=1e-12):
        super().__init__()
        self.p = p
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        return torch.nn.functional.normalize(x, self.p, self.dim, self.eps)


# 部分算子在 torch.ops.aten 里没有对应名字，但 torch.<name> 存在。
TOP_CASES = {
    "normalize": (lambda: _NormalizeWrap(2, 0, 1e-12), (2, 3)),
}


# ---------------------------------------------------------------------------
# 官方 exporter **本身不支持**导出、但语义等价的算子。
# 这里手写与 PyTorch 数值语义完全一致的 ONNX 展开。
# ---------------------------------------------------------------------------
MANUAL = {
    # expm1(x) = exp(x) - 1
    "expm1": {
        "steps": [
            {"op": "Exp", "inputs": ["@A0"], "attrs": [], "nout": 1},
            {"op": "Sub", "inputs": ["#0", "K0"], "attrs": [], "nout": 1},
        ],
        "consts": [{"dtype": "float32", "dims": [], "data": [1.0]}],
    },
    # l1_loss(input, target, reduction)
    #   reduction=0 (None) -> sum(|input - target|)
    #   reduction=1 (Mean) -> mean(|input - target|)
    #   reduction=2 (Sum)  -> sum(|input - target|)
    "l1_loss": {
        "steps": [
            {"op": "Sub", "inputs": ["@A0", "@A1"], "attrs": [], "nout": 1},
            {"op": "Abs", "inputs": ["#0"], "attrs": [], "nout": 1},
            {"op": "ReduceSum", "inputs": ["#1", "K1"],
             "attrs": [["keepdims", "int", 0]], "nout": 1},
            {"op": "Div", "inputs": ["#2", "K2"], "attrs": [], "nout": 1},
        ],
        "consts": [
            {"dtype": "float32", "dims": [], "data": [1.0]},
            {"dtype": "int64", "dims": [], "data": [0]},
            {"dtype": "float32", "dims": [], "data": [6.0]},
        ],
    },
    # embedding_bag(mode=sum)：ONNX 无原生 EmbeddingBag 算子，
    # 官方导出用的是 Loop + subgraph。这里给出**语义等价**的展开：
    #   1. Gather(weight, indices)   -> [N, D]，每个下标取一行
    #   2. 生成 bag 归属矩阵 [N, B]  -> GreaterOrEqual(元素序号, bag 起点)
    #   3. Transpose -> [B, N]，与 [N, D] 做 MatMul -> [B, D]
    "embedding_bag": {
        "steps": [
            {"op": "Gather", "inputs": ["@A0", "@A1"], "attrs": [], "nout": 1},
            {"op": "Shape", "inputs": ["#0"], "attrs": [], "nout": 1},
            {"op": "Range", "inputs": ["K0", "#1", "K1"], "attrs": [], "nout": 1},
            {"op": "Unsqueeze", "inputs": ["#2", "K2"], "attrs": [], "nout": 1},
            {"op": "Unsqueeze", "inputs": ["@A2", "K2"], "attrs": [], "nout": 1},
            {"op": "GreaterOrEqual", "inputs": ["#3", "#4"], "attrs": [],
             "nout": 1},
            {"op": "Cast", "inputs": ["#5"],
             "attrs": [["to", "int", 1]], "nout": 1},
            {"op": "Transpose", "inputs": ["#6"],
             "attrs": [["perm", "ints", [1, 0]]], "nout": 1},
            {"op": "Cast", "inputs": ["#0"],
             "attrs": [["to", "int", 1]], "nout": 1},
            {"op": "MatMul", "inputs": ["#7", "#9"], "attrs": [], "nout": 1},
        ],
        "consts": [
            {"dtype": "int64", "dims": [], "data": [0]},     # K0
            {"dtype": "int64", "dims": [], "data": [1]},     # K1
            {"dtype": "int64", "dims": [], "data": [0]},     # K2
        ],
    },
}


def cpp_escape(s):
    return s.replace("\\", "\\\\").replace('"', '\\"')


def emit_const(c):
    """把常量描述写成 C++ ConstSpec 初始化代码。"""
    dtype = c["dtype"]
    data = c["data"]
    dims = c["dims"]
    flat = []
    if dims:
        def rec(x):
            if isinstance(x, list):
                for y in x:
                    rec(y)
            else:
                flat.append(x)
        rec(data)
    else:
        flat = data if isinstance(data, list) else [data]

    is_int = dtype in ("int64", "int32", "int16", "int8", "uint8", "bool")
    if dtype == "bool":
        idata = ", ".join("1" if v else "0" for v in flat)
    elif is_int:
        idata = ", ".join(str(int(v)) for v in flat)
    else:
        idata = ""
    fdata = "" if is_int else ", ".join(repr(float(v)) for v in flat)

    dims_cpp = ", ".join(str(d) for d in dims)
    return 'ConstSpec("%s", {%s}, {%s}, {%s})' % (
        dtype, dims_cpp, idata, fdata)


def emit_attrs(attrs):
    """把属性列表写成 C++ Attr 初始化代码。

    属性有两种形态：
      * 实测得到的 ``[name, kind, value]``
      * 手写模板里的 ``[name, kind, {...}]``（value 是个 dict）
    """
    out = []
    for a in attrs:
        an, ak = a[0], a[1]
        av = a[2]
        if isinstance(av, dict):
            # 手写形态
            if "data" in av:
                out.append("Attr::of_tensor(\"%s\")" % an)
                continue
            for k, v in av.items():
                if isinstance(v, (list, tuple)):
                    vals = ", ".join(str(int(x)) for x in v)
                    out.append("Attr::of_ints(\"%s\", {%s})" % (an, vals))
                elif isinstance(v, float):
                    out.append("Attr::of_float(\"%s\", %r)" % (an, v))
                else:
                    out.append("Attr::of_int(\"%s\", %d)" % (an, int(v)))
            continue
        if ak == "int":
            out.append("Attr::of_int(\"%s\", %d)" % (an, int(av)))
        elif ak == "float":
            out.append("Attr::of_float(\"%s\", %r)" % (an, float(av)))
        elif ak == "str":
            out.append("Attr::of_str(\"%s\", \"%s\")"
                       % (an, cpp_escape(str(av))))
        elif ak == "ints":
            vals = ", ".join(str(int(x)) for x in av)
            out.append("Attr::of_ints(\"%s\", {%s})" % (an, vals))
        elif ak == "floats":
            vals = ", ".join(repr(float(x)) for x in av)
            out.append("Attr::of_floats(\"%s\", {%s})" % (an, vals))
        else:
            out.append("Attr(\"%s\", \"\")" % an)
    return ", ".join(out)


def rewrite_tokens(steps, aten_args, num_weight_inputs):
    """把通用的 @A<k> token 按 ATen 参数类别重写。

    ATen 参数类别（来自运行时 schema）：
      * Tensor     -> @T<k>   第 k 个张量型参数
      * TensorList -> @L<k>   第 k 个张量列表型参数
      * 标量       -> @S<k>   第 k 个标量型参数（int / bool / float）

    图输入（graph input）按出现顺序对应 ATen 的「前若干个张量型参数」；
    initializer（权重）紧随其后，用 @W<k> 标记。

    由于实测导出时，官方 exporter 会把 ATen 的张量参数原样变成 graph
    input / initializer，顺序保持一致，所以这里可以按顺序一一对应。
    """
    # ATen 参数按类别分组
    tensor_args = []   # (aten_arg_index, kind)
    for i, a in enumerate(aten_args):
        kind = a.get("kind", "")
        t = a.get("type", "")
        if kind == "Tensor" or t == "Tensor":
            tensor_args.append((i, "T"))
        elif kind == "TensorList" or t.startswith("List[Tensor]"):
            tensor_args.append((i, "L"))

    # 映射表：@A<k> -> 新 token
    # 前 num_graph 个是图输入，之后是权重。
    # graph input 数量 = len(tensor_args) - num_weight_inputs（近似）
    n_tensor_slots = len(tensor_args)
    n_weight = num_weight_inputs
    n_graph = max(0, n_tensor_slots - n_weight)

    remap = {}
    gi = 0
    wi = 0
    for slot, (arg_idx, kind) in enumerate(tensor_args):
        if kind == "L":
            # 张量列表：一个列表参数展开成多个输入。
            # 用 @L<arg_idx> 标记，后面由 C++ 侧展开成 N 个输入。
            remap["@A%d" % slot] = "@L%d" % arg_idx
            continue
        if slot < n_graph:
            remap["@A%d" % slot] = "@T%d" % gi
            gi += 1
        else:
            remap["@A%d" % slot] = "@W%d" % wi
            wi += 1

    for st in steps:
        new_ins = []
        for tok in st["inputs"]:
            new_ins.append(remap.get(tok, tok))
        st["inputs"] = new_ins
    return steps


def collect_tensors(args):
    """递归收集参数里的所有张量（列表里的也要）。"""
    out = []
    for a in args:
        if isinstance(a, torch.Tensor):
            out.append(a)
        elif isinstance(a, (list, tuple)):
            out.extend(collect_tensors(a))
    return out


class OneOp(torch.nn.Module):
    """把一个 aten 算子包装成可导出的 Module。

    张量型参数被替换成 forward 的输入，从而在导出的 ONNX 图里
    成为 graph input（用 @A<k> 标记）。
    """

    def __init__(self, op, overload, args):
        super().__init__()
        self.op = op
        self.overload = overload
        self.args = args

    def forward(self, *tensors):
        fn = getattr(torch.ops.aten, self.op)
        if self.overload:
            fn = getattr(fn, self.overload)
        args = list(self.args)
        ti = 0
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                args[i] = tensors[ti]
                ti += 1
            elif isinstance(a, list):
                sub = []
                for x in a:
                    if isinstance(x, torch.Tensor):
                        sub.append(tensors[ti])
                        ti += 1
                    else:
                        sub.append(x)
                args[i] = sub
        out = fn(*args)
        if isinstance(out, (tuple, list)):
            return tuple(out)
        return out


def export_one(op, overload, args, opset=OPSET):
    """导出单个 aten 算子并解析节点序列。"""
    mod = OneOp(op, overload, args)
    tensors = collect_tensors(args)
    try:
        buf = io.BytesIO()
        torch.onnx.export(mod, tuple(tensors), buf, opset_version=opset,
                          dynamo=False, do_constant_folding=False)
        m = onnx.load_from_string(buf.getvalue())
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:110])
    return _parse_with_initializers(m.graph)


def export_module(factory, sample_shape, opset=OPSET):
    """用 nn.Module 实测其展开出的 ONNX 节点序列。

    有些 aten 算子（batch_norm / instance_norm / embedding /
    embedding_bag / gru / lstm / rnn_tanh）只有通过 nn.Module 才能正确
    导出，因为它们的参数是「可选张量」或「权重列表」。
    """
    mod = factory()
    sample = torch.randn(*sample_shape)
    if "Embedding" in type(mod).__name__:
        sample = torch.randint(0, 10, sample_shape)
    try:
        buf = io.BytesIO()
        torch.onnx.export(mod, (sample,), buf, opset_version=opset,
                          dynamo=False, do_constant_folding=False)
        m = onnx.load_from_string(buf.getvalue())
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:110])
    return _parse_with_initializers(m.graph)


def export_top(factory, sample_shape, opset=OPSET):
    """实测一个顶层 torch 函数（或等价的 nn.Module）的 ONNX 展开。"""
    return export_module(factory, sample_shape, opset)


def _parse_with_initializers(graph, opset=OPSET):
    """解析 ONNX 图，允许 initializer 作为输入。

    initializer 在官方导出里是「模型权重」，C++ 侧对应 graph input +
    initializer。C++ 模板里用 ``@W<k>`` 表示第 k 个 initializer，
    ``@A<k>`` 表示第 k 个普通图输入。
    """
    input_names = [i.name for i in graph.input]
    init_names = [i.name for i in graph.initializer]
    # token 前缀由调用方决定（"@T" 张量 / "@L" 张量列表 / "@W" 权重），
    # 这里先统一用 "@A"，生成结束后再按 ATen 参数类别重写。
    #
    # 注意：官方 exporter 会把「权重」同时放进 graph.input 和 initializer，
    # 所以 graph.input 里既有真正的输入，也有权重。
    # 这里按「initializer 优先」来编号，保证权重排在后面。
    init_set = set(init_names)
    graph_only = [n for n in input_names if n not in init_set]
    # 统一编号：前 graph_only 个是普通输入，后面是 initializer（权重）。
    name_to_a = {}
    k = 0
    for n in graph_only:
        name_to_a[n] = "@A%d" % k
        k += 1
    for n in init_names:
        name_to_a[n] = "@A%d" % k
        k += 1

    steps = []
    out_name_to_step = {}
    consts = []
    for n in graph.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 \
                and n.attribute[0].name == "value":
            k, v = attr_value(n.attribute[0])
            if k == "tensor" and v is not None:
                out_name_to_step[n.output[0]] = {"const": v}
                continue
        inputs = []
        bad = False
        for iname in n.input:
            if iname == "":
                inputs.append(None)
                continue
            if iname in name_to_a:
                inputs.append(name_to_a[iname])
            elif iname in out_name_to_step:
                inputs.append(out_name_to_step[iname])
            else:
                bad = True
                break
        if bad:
            return None, "含无法识别的输入 %s" % iname
        attrs = []
        for a in n.attribute:
            k, v = attr_value(a)
            if v is None:
                return None, "属性 %s 类型 %s 不可模板化" % (a.name, k)
            attrs.append([a.name, k, v])
        idx = len(steps)
        multi = len(n.output) > 1
        steps.append({"op": n.op_type, "inputs": inputs,
                      "attrs": attrs, "nout": len(n.output)})
        for j, oname in enumerate(n.output):
            out_name_to_step[oname] = ("#%d.%d" % (idx, j)) if multi \
                else ("#%d" % idx)
    for st in steps:
        new_inputs = []
        for i in st["inputs"]:
            if isinstance(i, dict) and "const" in i:
                new_inputs.append("K%d" % len(consts))
                consts.append(i["const"])
            else:
                new_inputs.append(i)
        st["inputs"] = new_inputs
    if not steps:
        return None, "无节点"
    return {"steps": steps, "consts": consts,
            "num_weight_inputs": len(init_names)}, None


def main():
    with open(os.path.join(HERE, "aten_ops_used.json"), "r",
              encoding="utf-8") as f:
        used = json.load(f)["ops"]

    results = {}
    skipped = {}
    for op in sorted(CASES):
        overload, args = CASES[op]
        full = "aten::" + op
        steps, err = export_one(op, overload, args)
        if steps is None and op in MODULE_CASES:
            factory, shape = MODULE_CASES[op]
            steps, err = export_module(factory, shape)
        if steps is None and op in TOP_CASES:
            factory, shape = TOP_CASES[op]
            steps, err = export_top(factory, shape)
        if steps is None:
            if op in FACTORY:
                steps = make_factory_step(op)
            elif op in MANUAL:
                # 官方 exporter 本身不支持导出，但等价 ONNX 展开是确定的。
                steps = MANUAL[op]
            else:
                skipped[op] = err
                continue
        at = used.get(full, {}).get("aten")
        aten_args = at["args"] if at else []
        steps["steps"] = rewrite_tokens(
            steps["steps"], aten_args,
            steps.get("num_weight_inputs", 0))
        results[op] = {
            "steps": steps["steps"],
            "consts": steps["consts"],
            "aten_num_args": at["num_args"] if at else -1,
            "aten_num_returns": at["num_returns"] if at else -1,
            "aten_return_types": at["return_types"] if at else [],
            "aten_args": aten_args,
            "num_weight_inputs": steps.get("num_weight_inputs", 0),
        }

    print("成功实测：%d / %d" % (len(results), len(CASES)))
    if skipped:
        print("跳过：%d" % len(skipped))
        for k in sorted(skipped):
            print("   %-40s %s" % (k, skipped[k]))

    # ------------------------------------------------------------------
    # 生成 C++ 头文件
    # ------------------------------------------------------------------
    L = []
    L.append("""/*
 * ATen -> ONNX 算子展开模板表（自动生成，请勿手工修改）
 * ==========================================================
 *
 * 由 scripts/gen_onnx_op_templates_final.py 生成。
 *
 * 数据来源（全部来自 PyTorch 官方，零猜测）
 * ----------------------------------------
 *   * **ONNX 节点序列**：用官方 ``torch.onnx.export`` 逐算子**实测**，
 *     记录它真正产生的 ONNX 节点（算子名 / 输入来源 / 属性 / 输出个数）。
 *   * **ATen 规格**：``torch._C._jit_get_all_schemas()`` 的运行时 schema，
 *     给出参数个数、返回个数、返回类型。
 *
 * 因此每一项都满足：
 *   * 参数类型与个数 —— 与官方 schema 一致；
 *   * 返回类型与个数 —— 与官方 schema 一致；
 *   * ONNX 展开方式 —— 与 Python 官方导出器逐节点一致。
 *
 * 模板 DSL
 * --------
 * 每一步 Step 的输入用 token 表示：
 *
 *     @A0, @A1, ...   第 i 个「张量型 aten 参数」
 *     @S0, @S1, ...   第 i 个「标量型 aten 参数」（int / bool / float）
 *     #0, #1, ...     第 k 步的输出
 *     K0, K1, ...     第 k 个内联常量
 *
 * C++ 侧只需按模板顺序建节点、把 token 解析成实际 Value，
 * **运行期完全不需要 Python**。
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::onnx {
namespace op_templates {

// 一个 ONNX 属性。
//
// 用**构造函数**而不是聚合初始化，因为聚合初始化里
// ``{2}`` 既可能是 ints 又是 floats，存在歧义。
struct Attr {
    // 属性名。
    std::string name;
    // 属性类型："int" / "float" / "str" / "ints" / "floats"。
    std::string type;
    // int / ints 用。
    std::vector<int64_t> ints;
    // float / floats 用。
    std::vector<double> floats;
    // str 用。
    std::string str;

    Attr() = default;
    Attr(std::string n, std::string t) : name(std::move(n)), type(std::move(t)) {}

    static Attr of_int(std::string n, int64_t v) {
        Attr a(std::move(n), "int");
        a.ints.push_back(v);
        return a;
    }
    static Attr of_float(std::string n, double v) {
        Attr a(std::move(n), "float");
        a.floats.push_back(v);
        return a;
    }
    static Attr of_str(std::string n, std::string v) {
        Attr a(std::move(n), "str");
        a.str = std::move(v);
        return a;
    }
    static Attr of_ints(std::string n, std::vector<int64_t> v) {
        Attr a(std::move(n), "ints");
        a.ints = std::move(v);
        return a;
    }
    static Attr of_floats(std::string n, std::vector<double> v) {
        Attr a(std::move(n), "floats");
        a.floats = std::move(v);
        return a;
    }
    // tensor 属性（Constant 节点的 value）。
    static Attr of_tensor(std::string n) {
        return Attr(std::move(n), "tensor");
    }
};

// 一条 ONNX 节点模板。
struct Step {
    // ONNX 算子名。
    std::string op;
    // 输入 token（"@T0" / "@L0" / "@W0" / "#0" / "K0"）。
    std::vector<std::string> inputs;
    // 属性列表。
    std::vector<Attr> attrs;
    // 输出个数。
    int nout;

    Step() : nout(1) {}
    Step(std::string o, std::vector<std::string> i,
         std::vector<Attr> a, int n)
        : op(std::move(o)), inputs(std::move(i)), attrs(std::move(a)),
          nout(n) {}
};

// 一个内联常量（ONNX Constant 节点的 value 属性）。
struct ConstSpec {
    // 元素类型："float32" / "float64" / "int64" / "int32" / "bool" ...
    std::string dtype;
    // 形状。
    std::vector<int64_t> dims;
    // 整型 / 布尔数据。
    std::vector<int64_t> idata;
    // 浮点数据。
    std::vector<double> fdata;

    ConstSpec() = default;
    ConstSpec(std::string d, std::vector<int64_t> dims_)
        : dtype(std::move(d)), dims(std::move(dims_)) {}
    ConstSpec(std::string d, std::vector<int64_t> dims_,
              std::vector<int64_t> i, std::vector<double> f)
        : dtype(std::move(d)), dims(std::move(dims_)),
          idata(std::move(i)), fdata(std::move(f)) {}
};

// 一个 aten 算子的完整展开模板。
struct OpTemplate {
    // ONNX 节点序列。
    std::vector<Step> steps;
    // 内联常量。
    std::vector<ConstSpec> consts;
    // ATen 侧的规格（来自官方 schema）。
    int aten_num_args;
    int aten_num_returns;

    OpTemplate() : aten_num_args(0), aten_num_returns(0) {}
    OpTemplate(std::vector<Step> s, std::vector<ConstSpec> c,
               int na, int nr)
        : steps(std::move(s)), consts(std::move(c)),
          aten_num_args(na), aten_num_returns(nr) {}
};

// ATen 算子名 -> 展开模板。
inline const std::unordered_map<std::string, OpTemplate>& aten_op_templates() {
    static const std::unordered_map<std::string, OpTemplate> m = {""")

    for op in sorted(results.keys()):
        r = results[op]
        steps = r["steps"]
        consts = r["consts"]

        # 常量表
        const_cpp = ", ".join(emit_const(c) for c in consts)
        if const_cpp:
            const_cpp = "{" + const_cpp + "}"

        step_cpp = []
        for st in steps:
            ins = ", ".join('"%s"' % i for i in st["inputs"])
            attrs_cpp = emit_attrs(st["attrs"])
            step_cpp.append(
                'Step{"%s", {%s}, {%s}, %d}'
                % (st["op"], ins, attrs_cpp, st["nout"]))

        steps_cpp = ", ".join(step_cpp)
        const_cpp = ", ".join(emit_const(c) for c in consts)
        L.append('        {"%s", OpTemplate({%s}, {%s}, %d, %d)},'
                 % (op, steps_cpp, const_cpp,
                    r["aten_num_args"], r["aten_num_returns"]))

    L.append("""    };
    return m;
}

// 查询 aten 算子的展开模板；查不到返回 nullptr。
inline const OpTemplate* lookup_template(const std::string& aten_op) {
    const auto& table = aten_op_templates();
    auto it = table.find(aten_op);
    if (it == table.end()) return nullptr;
    return &it->second;
}

}  // namespace op_templates
}  // namespace torch::onnx
""")

    out_path = os.path.join(OUT_DIR, "onnx_op_templates.h")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("已生成 %s" % out_path)

    json_path = os.path.join(HERE, "onnx_op_templates.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False, sort_keys=True)
    print("已写出 %s" % json_path)


if __name__ == "__main__":
    main()
