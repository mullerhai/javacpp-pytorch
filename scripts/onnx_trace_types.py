"""精确定位 dtype 混用的节点：沿图做类型传播，输出每个不一致节点的完整信息。

不依赖 onnx.shape_inference（它对 contrib 算子和部分图会直接失败），
而是自己按「initializer / graph input / value_info / 常量传播」的规则
把 elem_type 传播下去，找出第一个类型冲突点。
"""
import sys, os, collections
import onnx
from onnx import TensorProto

ELEM = {
    TensorProto.FLOAT: "fp32", TensorProto.DOUBLE: "fp64",
    TensorProto.FLOAT16: "fp16", TensorProto.BFLOAT16: "bf16",
    TensorProto.INT64: "i64", TensorProto.INT32: "i32",
    TensorProto.INT8: "i8", TensorProto.UINT8: "u8", TensorProto.BOOL: "bool",
}

# ONNX 算子的输出类型规则（够用即可：只关心「输出 dtype 由哪个输入决定」）
SAME = set("""Add Sub Mul Div Pow Min Max Mod And Or Xor BitwiseAnd BitwiseOr
    Equal Greater Less GreaterOrEqual LessOrEqual Where Equal""".split())
FLOAT_OUT = set("""Sqrt Exp Log Softplus Erf Tanh Sinh Cosh Asinh Acosh Atanh
    Sigmoid Relu LeakyRelu Elu Selu HardSwish Softmax LogSoftmax Neg Abs
    Reciprocal Floor Ceil Sign Softsign Selu""".split())


def main(path, only_op=None):
    print(f"=== {path}")
    m = onnx.load(path, load_external_data=False)
    g = m.graph

    types = {}

    def put(name, t):
        if name and t is not None:
            types[name] = t

    for t in g.initializer:
        put(t.name, ELEM.get(t.data_type))
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        put(vi.name, ELEM.get(vi.type.tensor_type.elem_type))

    # 先把 Constant 节点的 value 记下来（value_info 里没有）
    const_types = {}
    const_vals = {}
    for node in g.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    const_types[node.output[0]] = ELEM.get(a.t.data_type)
                    if a.t.raw_data:
                        const_vals[node.output[0]] = a.t.raw_data[:8]
                    elif a.t.float_data:
                        const_vals[node.output[0]] = a.t.float_data[:2]
                    elif a.t.int64_data:
                        const_vals[node.output[0]] = a.t.int64_data[:2]
    for k, v in const_types.items():
        put(k, v)

    def get(n):
        return types.get(n)

    problems = []
    for node in g.node:
        if node.op_type == "Constant":
            continue
        ins = [(i, get(i)) for i in node.input if i]
        ts = [t for _, t in ins if t]
        uniq = set(ts)
        if len(uniq) > 1:
            problems.append((node, ins, const_vals))
            continue
        # 传播输出类型
        out_t = None
        if ts:
            t = ts[0]
            if node.op_type in SAME:
                out_t = t
            elif node.op_type == "Cast":
                for a in node.attribute:
                    if a.name == "to":
                        out_t = ELEM.get(a.i)
            elif node.op_type in ("Shape", "Size", "Reshape", "Unsqueeze",
                                  "Squeeze", "Transpose", "Flatten", "Expand",
                                  "Slice", "Gather", "Concat", "Split", "Range",
                                  "ConstantOfShape", "TopK", "Identity",
                                  "Softmax", "LayerNormalization", "Sqrt"):
                out_t = t
            elif node.op_type in ("MatMul", "MatMulNBits", "Gemm", "Conv"):
                out_t = t
            else:
                out_t = t
        for o in node.output:
            put(o, out_t)

    print(f"类型冲突节点: {len(problems)}")
    by_op = collections.Counter(p[0].op_type for p in problems)
    print("  按算子:", by_op.most_common())

    for node, ins, cv in problems[: (40 if only_op is None else 100)]:
        if only_op and node.op_type != only_op:
            continue
        print(f"  !! {node.name} op={node.op_type} domain='{node.domain}'")
        for n, t in ins:
            extra = ""
            if n in cv:
                extra = f"  raw={cv[n]!r}"
            print(f"       {n}: {t}{extra}")


if __name__ == "__main__":
    only = None
    args = sys.argv[1:]
    if args and args[0].startswith("--op="):
        only = args[0][5:]
        args = args[1:]
    for p in args:
        main(p, only)
