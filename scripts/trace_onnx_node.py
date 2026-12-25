#!/usr/bin/env python3
"""追踪 ONNX 图里指定节点的 dtype 来源。

用法:
    python3 scripts/trace_onnx_node.py <model.onnx> Add_4369 [--depth 6]
"""
import sys
import collections
import onnx
from onnx import TensorProto

ELEM = {v: k for k, v in TensorProto.DataType.items()}


def elem_name(t):
    return ELEM.get(t, str(t))


def main():
    path = sys.argv[1]
    target = sys.argv[2]
    depth = 6
    if "--depth" in sys.argv:
        depth = int(sys.argv[sys.argv.index("--depth") + 1])

    model = onnx.load(path, load_external_data=False)
    graph = model.graph

    dtype_of = {}
    for init in graph.initializer:
        dtype_of[init.name] = (init.data_type, "initializer")
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        if vi.type.HasField("tensor_type"):
            dtype_of[vi.name] = (vi.type.tensor_type.elem_type, "value_info")

    producer = {}
    for nd in graph.node:
        for o in nd.output:
            producer[o] = nd

    print(f"=== {path} ===")
    print(f"value_info 数量: {len(graph.value_info)}, initializer 数量: {len(graph.initializer)}")

    node = None
    for nd in graph.node:
        if (nd.name or "") == target or nd.name == target:
            node = nd
            break
    if node is None:
        print(f"找不到节点 {target}")
        # 列出所有 Add 节点
        adds = [nd for nd in graph.node if nd.op_type == "Add"]
        print(f"Add 节点共 {len(adds)} 个，前 20 个:")
        for nd in adds[:20]:
            print(f"   {nd.name}  inputs={nd.input}")
        return

    print(f"\n节点 {node.name} op={node.op_type}")
    for a in node.attribute:
        if a.name in ("to", "axis", "perm"):
            print(f"   attr {a.name} = {a.i}")

    def show(name, indent, seen):
        pad = "  " * indent
        if name in seen:
            print(f"{pad}{name}: <cycle>")
            return
        seen = seen | {name}
        dt, src = dtype_of.get(name, (None, "unknown"))
        print(f"{pad}{name}: {elem_name(dt) if dt is not None else '?'} ({src})")
        p = producer.get(name)
        if p is None:
            return
        print(f"{pad}  producer: {p.op_type} '{p.name}'")
        for i in p.input:
            show(i, indent + 2, seen)

    print("\n输入链:")
    for i in node.input:
        show(i, 1, set())

    print("\n输出:")
    for o in node.output:
        dt, src = dtype_of.get(o, (None, "unknown"))
        print(f"  {o}: {elem_name(dt) if dt is not None else '?'} ({src})")


if __name__ == "__main__":
    main()
