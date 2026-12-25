#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
采集 ATen 算子的官方 schema，生成精确的 C++ 规格表。

数据来源
--------
torch._C._jit_get_all_schemas() —— PyTorch 运行时自己维护的算子注册表，
每个 schema 都精确给出：

  * 算子名（aten::xxx）与**每一个重载（overload）**
  * 每个重载的**参数名、参数类型、默认值**
  * **返回类型**与**返回个数**（Tensor?[] 表示动态长度）

为什么必须用运行时 schema 而不是手写
----------------------------------
「参数类型、参数个数、返回类型、返回个数」这四项如果手写，
几乎不可能全部正确；而只要错一个，导出的 ONNX 图就会在
ONNX Runtime 里报：

  "Node (Xxx_123) has input size 3 not in range [min=2, max=2]"
  "Node (Yyy_124) has 2 output(s), expected 1"
  "Type parameter (T) of Optype (Zzz) bound to different types"

用运行时 schema，这些错误从根上杜绝。

注意 PyTorch 2.x 的 API 变化
--------------------------
``Argument.type`` 是**属性**（不是方法），``Schema.returns`` 是 list。
"""
import json
import os
import sys

try:
    import torch
except ImportError:
    print("需要 torch（miniconda base 已装好）")
    sys.exit(1)


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "src/main/resources/org/bytedeco/pytorch/include")


def type_str(t):
    """JITType -> 字符串（PyTorch 2.x 里 type 是属性）。"""
    if t is None:
        return "?"
    try:
        return str(t)
    except Exception:
        return "?"


def kind_of(t):
    """返回类型的大类，用于转换器决定「这个参数要不要作为张量输入」。"""
    s = type_str(t)
    if s == "Tensor":
        return "Tensor"
    if s.startswith("List[Tensor]"):
        return "TensorList"
    if s.startswith("List[int]"):
        return "IntList"
    if s.startswith("List[float]"):
        return "FloatList"
    if s.startswith("List[bool]"):
        return "BoolList"
    if s.startswith("List[") or s.startswith("Tensor[]"):
        return "List"
    if s.startswith("Tuple["):
        return "Tuple"
    if s.startswith("Optional["):
        return "Optional"
    if s == "int":
        return "Int"
    if s == "bool":
        return "Bool"
    if s == "float":
        return "Float"
    if s == "str":
        return "Str"
    if s.startswith("Device"):
        return "Device"
    if s.startswith("Layout"):
        return "Layout"
    if s.startswith("MemoryFormat"):
        return "MemoryFormat"
    if s.startswith("Generator"):
        return "Generator"
    if s.startswith("ScalarType"):
        return "ScalarType"
    if s.startswith("Tensor"):
        return "Tensor"
    return "Other"


def _has_default(a):
    """has_default_value 在不同版本里可能是方法或属性。"""
    v = a.has_default_value
    if callable(v):
        try:
            return bool(v())
        except Exception:
            return False
    return bool(v)


def _default_str(a):
    """PyTorch 2.x 里 default_value 可能是方法或属性，两种都兼容。"""
    dv = a.default_value
    if callable(dv):
        try:
            dv = dv()
        except Exception:
            return None
    if dv is None:
        return None
    try:
        return str(dv)
    except Exception:
        return None


def parse_returns(schema):
    """解析返回类型 -> (返回个数, [类型...])。

    返回个数为 -1 表示动态长度（Tensor?[]）。
    """
    rs = schema.returns
    if not rs:
        return 0, []
    types = [type_str(r.type) for r in rs]
    # 动态返回：schema 的 returns 里会带一个 "Tensor?[]"
    if len(types) == 1 and types[0].endswith("[]") and "Tensor" in types[0]:
        return -1, ["Tensor"]
    return len(types), types


def collect():
    """返回 {op_name: [overload_dict, ...]}。"""
    out = {}
    for s in torch._C._jit_get_all_schemas():
        name = s.name
        if not name.startswith("aten::"):
            continue
        try:
            args = list(s.arguments)
        except Exception:
            continue

        nret, ret_types = parse_returns(s)

        arg_infos = []
        for a in args:
            t = a.type
            arg_infos.append({
                "name": a.name,
                "type": type_str(t),
                "kind": kind_of(t),
                "has_default": _has_default(a),
                "default": (_default_str(a) if _has_default(a) else None),
            })

        out.setdefault(name, []).append({
            "overload": s.overload_name,
            "args": arg_infos,
            "num_args": len(arg_infos),
            "num_returns": nret,
            "return_types": ret_types,
        })
    return out


def main():
    data = collect()
    print("采集到 ATen 算子：%d 个，重载总数：%d"
          % (len(data), sum(len(v) for v in data.values())))

    dyn = sum(1 for v in data.values() for o in v if o["num_returns"] == -1)
    multi = sum(1 for v in data.values() for o in v if o["num_returns"] > 1)
    zero = sum(1 for v in data.values() for o in v if o["num_returns"] == 0)
    print("  动态返回个数的重载：%d" % dyn)
    print("  多返回（>1）的重载：%d" % multi)
    print("  无返回的重载：%d" % zero)

    json_path = os.path.join(HERE, "aten_schema.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, sort_keys=True)
    print("已写出 %s" % json_path)

    # 打印几个典型算子，确认采集正确
    for op in ["aten::add", "aten::mm", "aten::topk", "aten::lstm",
               "aten::native_layer_norm", "aten::max_pool2d",
               "aten::scaled_dot_product_attention", "aten::linear"]:
        if op in data:
            print("\n--- %s ---" % op)
            for o in data[op]:
                args = ", ".join("%s:%s" % (a["name"], a["type"])
                                 for a in o["args"])
                print("  .%s(%s) -> %d 个返回 %s"
                      % (o["overload"], args, o["num_returns"],
                         o["return_types"]))


if __name__ == "__main__":
    main()
