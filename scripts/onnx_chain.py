#!/usr/bin/env python3
"""把 ONNX 图里某个节点的「上游链」按 op 顺序打印出来，便于和 ATen 图对照。

用法:
    python3 scripts/onnx_chain.py <model.onnx> <nodeName> [--hops 12]
"""
import sys
import onnx
from onnx import TensorProto

ELEM = {v: k for k, v in TensorProto.DataType.items()}


def elem_name(t):
    return ELEM.get(t, str(t))


def main():
    path, target = sys.argv[1], sys.argv[2]
    hops = 14
    if "--hops" in sys.argv:
        hops = int(sys.argv[sys.argv.index("--hops") + 1])

    model = onnx.load(path, load_external_data=False)
    graph = model.graph

    init_dtype = {i.name: i.data_type for i in graph.initializer}
    producer = {}
    for nd in graph.node:
        for o in nd.output:
            producer[o] = nd

    def describe(name):
        if name in init_dtype:
            return f"init[{elem_name(init_dtype[name])}]"
        p = producer.get(name)
        if p is None:
            return "graph-input"
        if p.op_type == "Constant":
            for a in p.attribute:
                if a.name == "value":
                    return f"Const({elem_name(a.t.data_type)},dims={list(a.t.dims)})"
        dt = "?"
        for a in p.attribute:
            if a.name == "to":
                dt = f"to={elem_name(a.i)}"
        return f"{p.op_type}[{dt}]"

    node = next((n for n in graph.node if n.name == target), None)
    if node is None:
        print("找不到", target)
        return

    print(f"=== {target} (op={node.op_type}) ===")
    frontier = list(node.input)
    seen = set()
    for h in range(hops):
        if not frontier:
            break
        print(f"\n-- hop {h} --")
        nxt = []
        for name in frontier:
            p = producer.get(name)
            if p is None:
                print(f"  {name}: {describe(name)}")
                continue
            if p.name in seen:
                print(f"  {name} <- {p.op_type} '{p.name}' (already shown)")
                continue
            seen.add(p.name)
            print(f"  {name} <- {p.op_type} '{p.name}'  in={list(p.input)}")
            for a in p.attribute:
                if a.name in ("to", "value"):
                    if a.name == "to":
                        print(f"        attr to = {elem_name(a.i)}")
                    else:
                        print(f"        attr value dtype = {elem_name(a.t.data_type)} "
                              f"dims={list(a.t.dims)}")
            nxt.extend(p.input)
        frontier = nxt


if __name__ == "__main__":
    main()
