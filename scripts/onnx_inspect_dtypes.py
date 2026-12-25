"""用 onnx 官方 API 检查导出的 ONNX 图：找出 dtype 混用的节点。

这是「不靠猜」的定位手段：直接读 ModelProto，逐个节点比较输入张量的
elem_type，把不一致的地方全列出来。
"""
import sys, os
import collections
import onnx
from onnx import TensorProto

ELEM = {
    TensorProto.FLOAT: "fp32", TensorProto.DOUBLE: "fp64",
    TensorProto.FLOAT16: "fp16", TensorProto.BFLOAT16: "bf16",
    TensorProto.INT64: "i64", TensorProto.INT32: "i32",
    TensorProto.INT8: "i8", TensorProto.UINT8: "u8", TensorProto.BOOL: "bool",
}


def elem_of(vi):
    t = vi.type.tensor_type
    return ELEM.get(t.elem_type, str(t.elem_type))


def main(path):
    print(f"=== {path}  ({os.path.getsize(path)/1024/1024:.0f} MB)")
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    print("opset_import:", [(o.domain or '""', o.version) for o in m.opset_import])

    init_types = {}
    for t in g.initializer:
        init_types[t.name] = ELEM.get(t.data_type, str(t.data_type))

    value_types = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        value_types[vi.name] = elem_of(vi)

    # 逐节点检查输入类型是否一致
    bad = []
    op_counter = collections.Counter()
    for node in g.node:
        op_counter[node.op_type] += 1
        types = []
        for inp in node.input:
            if not inp:
                types.append(None)
                continue
            if inp in init_types:
                types.append(init_types[inp])
            elif inp in value_types:
                types.append(value_types[inp])
            else:
                types.append("?")
        if len(set(t for t in types if t)) > 1:
            bad.append((node.name, node.op_type, node.domain,
                        list(zip(node.input, types))))

    print(f"节点总数 {len(g.node)}   算子分布 top: {op_counter.most_common(12)}")
    print(f"类型不一致的节点: {len(bad)}")
    # 按 op_type 聚合
    by_op = collections.Counter(b[1] for b in bad)
    print("  按算子:", by_op.most_common(15))
    for name, op, dom, pairs in bad[:12]:
        print(f"  !! {name} op={op} domain='{dom}'")
        for i, t in pairs:
            print(f"       {i}: {t}")

    # 统计所有 value_info 的 dtype 分布
    cnt = collections.Counter(value_types.values())
    print("value_info dtype 分布:", cnt.most_common())
    icnt = collections.Counter(init_types.values())
    print("initializer dtype 分布:", icnt.most_common())


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print()
