"""定位 dtype 混用的真正源头：把 Constant 节点的输出类型也算进去。

前面的审计只看 initializer + value_info，漏掉了 **图内 Constant 节点**
（onnxruntime 的类型绑定错误正是被这些常量触发的）。
"""
import sys, os, collections
import onnx
from onnx import TensorProto

ELEM = {
    TensorProto.FLOAT: "fp32", TensorProto.DOUBLE: "fp64",
    TensorProto.FLOAT16: "fp16", TensorProto.BFLOAT16: "bf16",
    TensorProto.INT64: "i64", TensorProto.INT32: "i32",
    TensorProto.INT8: "i8", TensorProto.UINT8: "u8", TensorProto.BOOL: "bool",
    TensorProto.UINT64: "u64", TensorProto.UINT32: "u32", TensorProto.INT16: "i16",
}

SAME_TYPE = {
    "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max", "Mod", "And", "Or",
    "Xor", "Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual",
    "Where", "BitwiseAnd", "BitwiseOr", "Sum", "Mean",
}
SHAPE_ARG = {"Reshape": [1], "Unsqueeze": [1], "Squeeze": [1],
             "Expand": [1], "Slice": [1, 2, 3, 4], "Gather": [1],
             "GatherElements": [1], "GatherND": [1], "Pad": [1, 2],
             "Tile": [1], "ConstantOfShape": [0], "Range": [0, 1, 2],
             "TopK": [1], "OneHot": [1], "Compress": [1], "CumSum": [1]}

# 算子 -> 输出 dtype 由哪个输入决定
def out_type(op, in_types):
    if not in_types:
        return None
    if op in ("Cast",):
        return "cast"
    if op in ("Shape", "Size", "NonZero", "ConstantOfShape"):
        return "i64"
    if op in ("Reshape", "Unsqueeze", "Squeeze", "Transpose", "Flatten",
              "Expand", "Slice", "Gather", "GatherElements", "GatherND",
              "Concat", "Split", "Range", "TopK", "Identity", "Tile",
              "Pad", "Where"):
        return in_types[0]
    return in_types[0]


def main(path, show=25):
    print(f"=== {path}")
    m = onnx.load(path, load_external_data=False)
    g = m.graph

    types = {}
    const_info = {}
    for t in g.initializer:
        types[t.name] = ELEM.get(t.data_type, str(t.data_type))
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        types[vi.name] = ELEM.get(vi.type.tensor_type.elem_type,
                                  str(vi.type.tensor_type.elem_type))

    # Constant 节点：value 属性的 dtype
    for node in g.node:
        if node.op_type != "Constant":
            continue
        for a in node.attribute:
            if a.name == "value":
                dt = ELEM.get(a.t.data_type, str(a.t.data_type))
                types[node.output[0]] = dt
                raw = a.t.raw_data
                const_info[node.output[0]] = (dt, len(raw), node.name)

    # 传播
    for node in g.node:
        if node.op_type == "Constant":
            continue
        ins = [(i, types.get(i)) for i in node.input if i]
        ts = [t for _, t in ins if t]
        if not ts:
            continue
        ot = out_type(node.op_type, ts)
        for o in node.output:
            if ot == "cast":
                for a in node.attribute:
                    if a.name == "to":
                        types[o] = ELEM.get(a.i, str(a.i))
            else:
                types[o] = ot

    # 找出同类型算子中的冲突
    bad = []
    for node in g.node:
        allowed = SHAPE_ARG.get(node.op_type)
        if node.op_type not in SAME_TYPE:
            continue
        ts = []
        for idx, inp in enumerate(node.input):
            if not inp:
                continue
            if allowed and idx in allowed:
                continue
            t = types.get(inp)
            if t:
                ts.append((inp, t))
        if len(set(t for _, t in ts)) > 1:
            bad.append((node, ts))

    print(f"  同类型算子 dtype 冲突: {len(bad)}")
    by_op = collections.Counter(n.op_type for n, _ in bad)
    print("  按算子:", by_op.most_common())

    # 所有 fp32 的来源
    fp32_sources = collections.Counter()
    for name, (dt, sz, cname) in const_info.items():
        if dt == "fp32":
            fp32_sources["Constant:" + cname] += 1
    print(f"  fp32 Constant 节点数: {sum(fp32_sources.values())}")

    for node, ts in bad[:show]:
        print(f"  !! {node.name} op={node.op_type}")
        for n, t in ts:
            extra = ""
            if n in const_info:
                extra = f"  (Constant {const_info[n][2]}, {const_info[n][1]}B)"
            print(f"       {n}: {t}{extra}")

    # 打印 fp32 常量的实际数值样例
    print("  --- fp32 常量样例 ---")
    shown = 0
    for node in g.node:
        if node.op_type != "Constant":
            continue
        for a in node.attribute:
            if a.name == "value" and ELEM.get(a.t.data_type) == "fp32":
                vals = list(a.t.float_data)[:4]
                if not vals and a.t.raw_data:
                    import struct
                    vals = list(struct.unpack("<4f", a.t.raw_data[:16]))
                print(f"       {node.name} out={node.output[0]} vals={vals}")
                shown += 1
                break
        if shown >= 12:
            break


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print()
