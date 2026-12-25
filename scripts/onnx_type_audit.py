"""用 ONNX 官方 shape/type inference 做权威的类型一致性检查。

不用自研传播规则（会误报 Reshape/Unsqueeze/Gather 的 int64 形状输入），
直接用 onnx.shape_inference —— 它按官方 schema 推导每个 value 的 elem_type。
"""
import sys, os, collections
import onnx
from onnx import TensorProto, shape_inference

ELEM = {
    TensorProto.FLOAT: "fp32", TensorProto.DOUBLE: "fp64",
    TensorProto.FLOAT16: "fp16", TensorProto.BFLOAT16: "bf16",
    TensorProto.INT64: "i64", TensorProto.INT32: "i32",
    TensorProto.INT8: "i8", TensorProto.UINT8: "u8", TensorProto.BOOL: "bool",
    TensorProto.UINT64: "u64", TensorProto.UINT32: "u32", TensorProto.INT16: "i16",
}


def main(path):
    print(f"=== {path}")
    m = onnx.load(path, load_external_data=False)
    try:
        inferred = shape_inference.infer_shapes(m, strict_mode=True, data_prop=True)
        print("  shape inference OK")
    except Exception as e:
        print(f"  shape inference 失败: {str(e)[:300]}")
        inferred = m

    g = inferred.graph
    types = {}
    for t in g.initializer:
        types[t.name] = ELEM.get(t.data_type, str(t.data_type))
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        et = vi.type.tensor_type.elem_type
        types[vi.name] = ELEM.get(et, str(et))

    # 官方 schema 的类型规则：哪些算子的所有输入必须同类型
    SAME_TYPE = {
        "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max", "Mod", "And", "Or",
        "Xor", "Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual",
        "Where", "BitwiseAnd", "BitwiseOr", "Sum", "Mean",
    }
    # shape 类输入（允许 int64）
    SHAPE_ARG = {"Reshape": [1], "Unsqueeze": [1], "Squeeze": [1],
                 "Expand": [1], "Slice": [1, 2, 3, 4], "Gather": [1],
                 "GatherElements": [1], "GatherND": [1], "Pad": [1, 2],
                 "Tile": [1], "ConstantOfShape": [0], "Shape": [], "Size": [],
                 "Range": [0, 1, 2], "TopK": [1], "OneHot": [1],
                 "Compress": [1], "NonZero": [], "CumSum": [1]}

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

    print(f"  同类型算子中的 dtype 冲突: {len(bad)}")
    by_op = collections.Counter(n.op_type for n, _ in bad)
    print("  按算子:", by_op.most_common())
    for node, ts in bad[:15]:
        print(f"  !! {node.name} op={node.op_type}")
        for n, t in ts:
            print(f"       {n}: {t}")

    cnt = collections.Counter(types.values())
    print("  全图 dtype 分布:", cnt.most_common())


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print()
