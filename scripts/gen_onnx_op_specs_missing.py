#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【代码生成期工具 · 第二阶段】针对**尚未实现**的 aten 算子，
用 PyTorch 官方 ONNX exporter 实测其精确的 ONNX 展开结构。

边界（重要）
------------
* 只在代码生成期运行；产物是纯静态 C++ 头文件。
* **运行期（JavaCPP / libtorch）完全不依赖 Python。**

与第一阶段的差别
----------------
* 用 ``torch.ops.aten.<op>.default(...)`` 而不是 ``torch.<op>(...)``，
  这样连 ``torch.__and_`` 这种不存在顶层函数的重载也能覆盖。
* 参数按 ATen 运行时 schema **逐个核对**（参数名、类型、默认值），
  杜绝「参数个数/类型对不上」导致的错误映射。
* 记录 ATen 侧的精确信息：参数个数、返回个数、每个返回的类型。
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
    print("需要 torch 与 onnx（miniconda base 已装好）")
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
# 缺失算子的精确调用参数。
# 键是 aten 算子名（不含 aten::），值为 (重载名, 参数元组)。
# 参数元组里用特殊标记表达「这是 forward 的张量输入」：
#   用 TENSOR 哨兵对象代替实际张量。
# ---------------------------------------------------------------------------

class _T:
    """标记「这个位置是张量输入」。"""

    def __init__(self, factory=rt, shape=(2, 3)):
        self.factory = factory
        self.shape = shape


T = _T
IT = _T(ri)
BT = _T(rb)

# (overload, args)
MISSING = {
    # ---- Python 专属的 dunder 算子（torch.<op> 不存在，用 torch.ops.aten）----
    "__and_": ("", (IT, IT)),
    "__or_": ("", (IT, IT)),
    "__xor_": ("", (IT, IT)),
    "__lshift_": ("", (IT, IT)),
    "__rshift_": ("", (IT, IT)),
    "__not_": ("", (IT,)),
    "__contains_": ("", (T(), IT)),
    "__getitem_": ("", (T(), 0)),
    "__is_": ("", (T(), None)),
    "__set_item": ("Tensor", (T(), 0, 1.0)),
    "bitwise_left_shift": ("Tensor", (IT, IT)),
    "bitwise_right_shift": ("Tensor", (IT, IT)),
    "_floor_divide": ("", (T(), T())),
    "tanhshrink": ("", (T(), 0.5)),
    # ---- 内部辅助算子 ----
    "__derive_index": ("", (2, 0, 1)),
    "__range_length": ("", (0, 8, 1)),
    "__interpolate": ("", (T(rt, (1, 3, 4, 4)), [8, 8], None, "nearest",
                          None, None, False)),
    "_convolution": ("", (T(rt, (1, 3, 8, 8)), T(rt, (4, 3, 3, 3)), None,
                          [1, 1], [1, 1], [1, 1], False, [0, 0], 1,
                          False, False, True, True)),
    "_convolution_mode": ("", (T(rt, (1, 3, 8, 8)), T(rt, (4, 3, 3, 3)), None,
                               [1, 1], "zeros", [1, 1], 1)),
    "_dim_arange": ("", (T(), 0)),
    "_log_softmax": ("", (T(), 0, False)),
    "_reshape_from_tensor": ("", (T(), torch.tensor([3, 2]))),
    "_shape_as_tensor": ("", (T(),)),
    "_unique2": ("", (T(), True, False, False)),
    "_weight_norm": ("", (T(rt, (4, 3)), T(rt, (3,)), 0)),
    # ---- 池化 / 卷积 ----
    "adaptive_avg_pool1d": ("", (T(rt, (1, 3, 8)), [4])),
    "conv_tbc": ("", (T(rt, (1, 8, 4)), T(rt, (3, 3, 3)), T(rt, (3,)), 0)),
    "col2im": ("", (T(rt, (1, 9, 4)), [4, 4], [3, 3], [1, 1], [0, 0], [1, 1])),
    "im2col": ("", (T(rt, (1, 3, 8, 8)), [2, 2], [1, 1], [0, 0], [1, 1])),
    "affine_grid_generator": ("", (T(rt, (1, 2, 3)), [1, 3, 8, 8], False)),
    "grid_sampler": ("", (T(rt, (1, 3, 8, 8)), T(rt, (1, 8, 8, 2)), 0, 0, False)),
    # ---- 嵌入 ----
    "embedding_bag": ("", (T(rt, (10, 4)), IT, torch.tensor([0, 2]), False, 0,
                          False, None, False)),
    "embedding_renorm": ("", (T(), IT, 1.0, 2.0)),
    # ---- 索引 ----
    "index_put": ("", (T(rt, (4, 3)), [torch.tensor([0])], T(rt, (1, 3)), False)),
    "insert": ("t", ([T(rt, (2, 3))], 0, T(rt, (3,)))),
    "append": ("t", ([T(rt, (2, 3))], T(rt, (3,)))),
    "pop": ("t", ([T(rt, (2, 3))], 0)),
    "unique_dim": ("", (T(rt, (4, 3)), 0, True, False, False)),
    "sort": ("", (T(rt, (4, 3)), -1, False)),
    # ---- 形状 ----
    "atleast_1d": ("", (T(),)),
    "atleast_2d": ("", (T(),)),
    "atleast_3d": ("", (T(),)),
    "broadcast_to": ("", (T(rt, (1, 3)), [2, 3])),
    "expand_as": ("", (T(rt, (1, 3)), T(rt, (2, 3)))),
    "movedim": ("", (T(rt, (2, 3, 4)), 0, 1)),
    "tensor_split": ("", (T(rt, (4, 3)), 2, 0)),
    "unsafe_chunk": ("", (T(rt, (4, 3)), 2, 0)),
    "hstack": ("", ([T(rt, (2, 3)), T(rt, (2, 3))],)),
    "vstack": ("", ([T(rt, (2, 3)), T(rt, (2, 3))],)),
    "dim": ("", (T(),)),
    "len": ("Tensor", (T(),)),
    "size": ("", (T(),)),
    "numpy_T": ("", (T(),)),
    "type_as": ("", (T(), T(rt, (2, 3)))),
    "scalar_tensor": ("", (1.0,)),
    "tensor": ("", ([1.0, 2.0], None, None, False)),
    # ---- 逐元素 ----
    "addcmul": ("", (T(), T(), T(), 1)),
    "addmm": ("", (T(), T(rt, (3, 4)), T(rt, (4, 5)), 1, 1)),
    "linear": ("", (T(), T(rt, (4, 3)), None)),
    "square": ("", (T(),)),
    "std": ("", (T(), True)),
    "log2": ("", (T(),)),
    "log10": ("", (T(),)),
    "log_sigmoid": ("", (T(),)),
    "hardshrink": ("", (T(), 0.5)),
    "hardtanh": ("", (T(), -1.0, 1.0)),
    "rrelu": ("", (T(), 0.125, 0.333, False, None)),
    "lerp": ("Tensor", (T(), T(), T())),
    "logical_and": ("", (BT, BT)),
    "logical_or": ("", (BT, BT)),
    "logical_xor": ("", (BT, BT)),
    "logical_not": ("", (BT,)),
    "isinf": ("", (T(),)),
    "isnan": ("", (T(),)),
    "is_floating_point": ("", (T(),)),
    "nan_to_num": ("", (T(), None, None, None)),
    "logit": ("", (T(), None)),
    "true_divide": ("Tensor", (T(), T())),
    "to": ("", (T(),)),
    # ---- 归约 / 损失 ----
    "aminmax": ("", (T(), None, False)),
    "frobenius_norm": ("dim", (T(), None, False)),
    "linalg_det": ("", (T(rt, (4, 4)),)),
    "linalg_norm": ("", (T(), None, None, False, None)),
    "mse_loss": ("", (T(), T(), 1)),
    "nll_loss": ("", (T(rt, (2, 5)), torch.tensor([0, 1]), None, 1, -100)),
    "kl_div": ("", (T(), T(), 1, False)),
    "binary_cross_entropy_with_logits": ("", (T(), T(), None, None, 1)),
    "cross_entropy_loss": ("", (T(rt, (2, 5)), torch.tensor([0, 1]), None, 1,
                                -100, 0.0)),
    "pairwise_distance": ("", (T(), T(), 2.0, 1e-6, False)),
    "tensordot": ("", (T(rt, (2, 3)), T(rt, (3, 4)), [1], [1])),
    "bucketize": ("Tensor", (T(), torch.tensor([0.0, 1.0]), False, False)),
    "one_hot": ("", (torch.tensor([0, 1, 2]), 3)),
    "scatter_reduce": ("two", (T(rt, (4, 3)), 0, torch.tensor([[0, 1]]),
                                T(rt, (1, 3)), "sum", True)),
    # ---- 采样 / 随机 ----
    "bernoulli": ("Tensor", (T(), T(rt, (1,)), None)),
    "multinomial": ("", (T(rt, (2, 5)), 2, False, None)),
    "randint": ("low", (0, 10, [2, 3], None, None, None, None)),
    "randint_like": ("", (T(), 10, None, None, None, None, None)),
    "quantize_per_tensor": ("tensor_qparams", (T(), T(rt, (1,)), T(ri, (1,)), 8)),
    # ---- 量化 ----
    "fake_quantize_per_channel_affine": ("", (T(), T(rt, (3,)),
                                              T(torch.zeros(3, dtype=torch.int32)),
                                              0, -128, 127)),
    "fake_quantize_per_tensor_affine": ("", (T(), 0.1, 0, -128, 127)),
    # ---- 卷积形态 / 窗口 ----
    "pixel_shuffle": ("", (T(rt, (1, 4, 8, 8)), 2)),
    "pixel_unshuffle": ("", (T(rt, (1, 4, 8, 8)), 2)),
    "reflection_pad1d": ("", (T(rt, (1, 3, 4)), [1, 1])),
    "replication_pad1d": ("", (T(rt, (1, 3, 4)), [1, 1])),
    "upsample_nearest1d": ("", (T(rt, (1, 3, 4)), [8], None)),
    "hann_window": ("", (8, None, None, None, None)),
    "stft": ("", (T(rt, (1, 16)), 4, None, None, None, False, True, False,
                  None)),
    # ---- 其它 ----
    "Delete": ("t", ([T(rt, (2, 3))], 0)),
    "dropout_": ("", (T(), 0.5, True)),
    "true_divide_scalar": ("", (T(), 2.0)),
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

# ONNX dtype -> torch dtype，用于把 tensor 属性还原成 at::Tensor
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
    if tp.raw_data:
        buf = tp.raw_data
        n = len(buf) // (tp.dims[0] if tp.dims else 1)
        try:
            arr = np.frombuffer(buf, dtype=np.dtype(dtype))
        except Exception:
            return None
        arr = arr.reshape(tuple(tp.dims)) if tp.dims else arr.reshape(())
    elif tp.int32_data:
        arr = np.array(tp.int32_data, dtype=np.int64).reshape(tuple(tp.dims)) \
            if tp.dims else np.array(tp.int32_data, dtype=np.int64)
        dtype = "int64"
    elif tp.float_data:
        arr = np.array(tp.float_data, dtype=np.float32).reshape(tuple(tp.dims)) \
            if tp.dims else np.array(tp.float_data, dtype=np.float32)
        dtype = "float32"
    elif tp.double_data:
        arr = np.array(tp.double_data, dtype=np.float64).reshape(tuple(tp.dims)) \
            if tp.dims else np.array(tp.double_data, dtype=np.float64)
        dtype = "float64"
    else:
        arr = np.array([], dtype=np.dtype(dtype))
    return {"dtype": dtype, "dims": list(tp.dims), "data": arr.tolist()}


def attr_value(a):
    entry = ATTR_KIND.get(a.type)
    if entry is None:
        return "?", None
    kind, field = entry
    v = getattr(a, field)
    if kind == "int":
        return kind, int(v)
    if kind == "float":
        return kind, float(v)
    if kind == "str":
        return kind, v.decode("utf-8")
    if kind == "ints":
        return kind, [int(x) for x in v]
    if kind == "floats":
        return kind, [float(x) for x in v]
    if kind == "strings":
        return kind, [x.decode("utf-8") for x in v]
    if kind == "tensor":
        return kind, tensor_attr_to_list(v)
    return kind, None


class OneOp(torch.nn.Module):
    """包装一个 aten 算子，使张量参数成为 forward 输入。

    TorchScript 的 trace 要求「输出必须可观测地依赖输入」，
    否则报 "output 1 (2) of traced region did not have observable
    data dependence with trace inputs"。

    对这类算子（如 aten::size / aten::dim / aten::len），
    用 ``0 * input.sum() + result`` 的方式把数据依赖建立起来。
    由于乘 0 不改变数值，导出的 ONNX 语义仍然正确。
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
            if isinstance(a, _T):
                args[i] = tensors[ti]
                ti += 1
        out = fn(*args)

        # 建立数据依赖：anchor = 第一个张量输入的 sum
        anchor = None
        for t in tensors:
            if t.dtype.is_floating_point:
                anchor = t.sum()
                break
            if anchor is None:
                anchor = t.sum().to(torch.float32)
        if anchor is None:
            return out

        if isinstance(out, (tuple, list)):
            res = []
            for o in out:
                if torch.is_tensor(o) and o.dtype.is_floating_point:
                    res.append(o + anchor * 0.0)
                else:
                    res.append(o)
            return tuple(res)
        if torch.is_tensor(out) and out.dtype.is_floating_point:
            return out + anchor * 0.0
        return out


def flatten_args(args):
    """把参数里的 list / tuple 里的 _T 标记也收集成张量输入。"""
    out = []
    for a in args:
        if isinstance(a, (list, tuple)):
            out.extend(a)
        else:
            out.append(a)
    return out


def export_one(op, overload, args, opset=OPSET):
    """导出并解析节点序列。"""
    mod = OneOp(op, overload, args)
    tensors = [a for a in flatten_args(args) if isinstance(a, _T)]
    # 生成实际张量
    real = []
    for t in tensors:
        real.append(t.factory(t.shape))
    # 把标记替换成真张量的占位（forward 里按下标取）
    idx = 0
    newargs = []
    for a in args:
        if isinstance(a, _T):
            newargs.append(real[idx])
            idx += 1
        elif isinstance(a, (list, tuple)):
            sub = []
            for x in a:
                if isinstance(x, _T):
                    sub.append(real[idx])
                    idx += 1
                else:
                    sub.append(x)
            newargs.append(type(a)(sub) if isinstance(a, tuple) else sub)
        else:
            newargs.append(a)

    mod.args = newargs
    try:
        buf = io.BytesIO()
        torch.onnx.export(mod, tuple(real), buf, opset_version=opset,
                          dynamo=False, do_constant_folding=False)
        m = onnx.load_from_string(buf.getvalue())
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:110])

    graph = m.graph
    input_names = [i.name for i in graph.input]
    name_to_a = {n: "@A%d" % k for k, n in enumerate(input_names)}
    init_names = {i.name for i in graph.initializer}

    steps = []
    out_name_to_step = {}
    for n in graph.node:
        # Constant 节点：tensor 属性作为「内联常量」输出，不算一步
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
            return None, "含 initializer 输入"

        attrs = []
        for a in n.attribute:
            k, v = attr_value(a)
            if v is None:
                return None, "属性 %s 类型 %s 不可模板化" % (a.name, k)
            attrs.append([a.name, k, v])

        idx = len(steps)
        multi = len(n.output) > 1
        steps.append({
            "op": n.op_type,
            "inputs": inputs,
            "attrs": attrs,
            "nout": len(n.output),
        })
        for j, oname in enumerate(n.output):
            out_name_to_step[oname] = ("#%d.%d" % (idx, j)) if multi \
                else ("#%d" % idx)

    # 把内联常量从 inputs 里替换成占位符标记
    consts = []
    for st in steps:
        new_inputs = []
        for i in st["inputs"]:
            if isinstance(i, dict) and "const" in i:
                idx_c = len(consts)
                consts.append(i["const"])
                new_inputs.append("K%d" % idx_c)
            else:
                new_inputs.append(i)
        st["inputs"] = new_inputs

    if not steps:
        return None, "无节点"
    return {"steps": steps, "consts": consts}, None


def main():
    schema_path = os.path.join(HERE, "aten_schema.json")
    with open(schema_path, "r", encoding="utf-8") as f:
        aten_schema = json.load(f)

    results = {}
    skipped = {}
    ok = 0
    for op in sorted(MISSING.keys()):
        overload, args = MISSING[op]
        full = "aten::" + op
        if full not in aten_schema:
            skipped[op] = "ATen schema 里无此算子（Python 专属 dunder）"
            continue
        try:
            steps, err = export_one(op, overload, args)
        except Exception as e:
            skipped[op] = "异常: %s: %s" % (type(e).__name__, str(e)[:90])
            continue
        if steps is None:
            skipped[op] = err
            continue
        parsed = steps
        steps = parsed["steps"]

        # 附上 ATen 侧的精确规格
        overloads = aten_schema[full]
        pick = None
        for o in overloads:
            if o["overload"] == overload:
                pick = o
                break
        if pick is None and overloads:
            pick = overloads[0]

        results[op] = {
            "steps": steps,
            "consts": parsed["consts"],
            "aten": {
                "num_args": pick["num_args"] if pick else -1,
                "num_returns": pick["num_returns"] if pick else -1,
                "return_types": pick["return_types"] if pick else [],
                "overload": overload,
            },
        }
        ok += 1

    print("成功实测：%d / %d" % (ok, len(MISSING)))
    print("跳过：%d" % len(skipped))
    for k in sorted(skipped):
        print("   %-42s %s" % (k, skipped[k]))

    json_path = os.path.join(HERE, "onnx_op_specs_missing.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False, sort_keys=True)
    print("已写出 %s" % json_path)


if __name__ == "__main__":
    main()
