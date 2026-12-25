#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""系统性对比两个图的同名节点，找出所有属性/输入差异。

用法
----
    python3 scripts/diff_node_attrs.py <int4.onnx> <fp32.onnx>
"""

import sys

import onnx
from onnx import AttributeProto


def attr_map(node):
    d = {}
    for a in node.attribute:
        if a.type == AttributeProto.INTS:
            d[a.name] = ("ints", list(a.ints))
        elif a.type == AttributeProto.INT:
            d[a.name] = ("int", a.i)
        elif a.type == AttributeProto.FLOAT:
            d[a.name] = ("float", a.f)
        elif a.type == AttributeProto.STRING:
            d[a.name] = ("str", a.s.decode(errors="replace"))
        else:
            d[a.name] = ("other", a.type)
    return d


def main():
    ga = onnx.load(sys.argv[1], load_external_data=False).graph
    gb = onnx.load(sys.argv[2], load_external_data=False).graph

    na = {n.name: n for n in ga.node}
    nb = {n.name: n for n in gb.node}

    common = sorted(set(na) & set(nb))
    print(f"共同节点名: {len(common)}")

    op_diff = []
    attr_diff = []
    input_diff = []

    for name in common:
        x, y = na[name], nb[name]
        if x.op_type != y.op_type:
            op_diff.append((name, x.op_type, y.op_type))
            continue
        ax, ay = attr_map(x), attr_map(y)
        if ax != ay:
            keys = set(ax) | set(ay)
            det = {k: (ax.get(k), ay.get(k)) for k in keys if ax.get(k) != ay.get(k)}
            attr_diff.append((name, x.op_type, det))
        if list(x.input) != list(y.input):
            input_diff.append((name, x.op_type, list(x.input), list(y.input)))

    print(f"\n=== op_type 不同: {len(op_diff)} ===")
    for n, a, b in op_diff[:20]:
        print(f"  {n}: {a} vs {b}")

    print(f"\n=== 属性不同: {len(attr_diff)} ===")
    for n, t, det in attr_diff[:30]:
        print(f"  {n} ({t}):")
        for k, (va, vb) in det.items():
            print(f"      {k}: A={va}  B={vb}")

    print(f"\n=== 输入不同: {len(input_diff)} ===")
    for n, t, a, b in input_diff[:30]:
        print(f"  {n} ({t}):")
        print(f"      A={a}")
        print(f"      B={b}")

    # 汇总：哪些 op_type 的属性最容易丢
    from collections import Counter
    c = Counter(t for _, t, _ in attr_diff)
    print(f"\n属性差异集中的 op_type: {c.most_common()}")


if __name__ == "__main__":
    main()
