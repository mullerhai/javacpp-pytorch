#!/usr/bin/env python3
"""定位 ONNX 图里的 dtype 绑定冲突。

用法:
    python3 scripts/inspect_onnx_types.py models/.../export/onnx/qwen2_5_0_5b_bf16.onnx

报出:
  1. 哪些节点的输入 dtype 不一致（ORT 加载时会被拒）
  2. 每个 dtype 的出现次数
  3. 类型来源（initializer / value_info）
"""
import sys
import collections
import onnx
from onnx import TensorProto, shape_inference

ELEM = {v: k for k, v in TensorProto.DataType.items()}


def elem_name(t):
    return ELEM.get(t, str(t))


def main(path):
    print(f"=== {path} ===")
    model = onnx.load(path, load_external_data=False)
    graph = model.graph

    print(f"opset: {[ (o.domain, o.version) for o in model.opset_import ]}")
    print(f"inputs : {[(i.name, elem_name(i.type.tensor_type.elem_type)) for i in graph.input]}")
    print(f"outputs: {[(o.name, elem_name(o.type.tensor_type.elem_type)) for o in graph.output]}")

    # 收集每个张量的 dtype
    dtype_of = {}

    def note(name, elem, where):
        if name is None:
            return
        if name in dtype_of and dtype_of[name][0] != elem:
            print(f"  !! {name} dtype 冲突: {dtype_of[name][0]} ({dtype_of[name][1]}) vs "
                  f"{elem} ({where})")
        dtype_of[name] = (elem, where)

    for init in graph.initializer:
        note(init.name, init.data_type, "initializer")
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        if vi.type.HasField("tensor_type"):
            note(vi.name, vi.type.tensor_type.elem_type, "value_info")

    # 统计
    counter = collections.Counter(elem for elem, _ in dtype_of.values())
    print("\ndtype 分布:")
    for k, v in counter.most_common():
        print(f"  {elem_name(k):12s} {v}")

    # 找类型不一致的二值算子
    print("\n类型不一致的节点:")
    bad = 0
    for node in graph.node:
        in_types = []
        for inp in node.input:
            if inp in dtype_of:
                in_types.append((inp, dtype_of[inp][0]))
        uniq = {t for _, t in in_types}
        if len(uniq) > 1:
            bad += 1
            if bad <= 30:
                detail = ", ".join(f"{n}:{elem_name(t)}" for n, t in in_types)
                print(f"  {node.name or node.op_type:16s} op={node.op_type:12s} {detail}")
                # 打印 producer
                for n, t in in_types:
                    pass
    print(f"  共 {bad} 个节点存在类型不一致")

    if bad:
        # 精确定位第一个坏节点的 producer
        for node in graph.node:
            in_types = [(i, dtype_of[i][0]) for i in node.input if i in dtype_of]
            if len({t for _, t in in_types}) > 1:
                print(f"\n=== 首个冲突节点 {node.name} (op={node.op_type}) ===")
                for n, t in in_types:
                    src = dtype_of[n][1]
                    producer = None
                    for nd in graph.node:
                        if n in nd.output:
                            producer = nd
                            break
                    pinfo = ""
                    if producer is not None:
                        pinfo = f" <- {producer.op_type} '{producer.name}'"
                        pinfo += " inputs=[" + ", ".join(
                            f"{i}:{elem_name(dtype_of[i][0]) if i in dtype_of else '?'}"
                            for i in producer.input) + "]"
                    print(f"   {n}: {elem_name(t)} ({src}){pinfo}")
                # 该节点的输出 dtype
                for o in node.output:
                    if o in dtype_of:
                        print(f"   output {o}: {elem_name(dtype_of[o][0])}")
                break

    # 找出所有 float32 的 initializer（bf16 模型里不该有 fp32 权重）
    fp32_init = [i.name for i in graph.initializer
                  if i.data_type == TensorProto.FLOAT]
    print(f"\nfloat32 initializer 数量: {len(fp32_init)}")
    for n in fp32_init[:20]:
        print(f"   {n}")


if __name__ == "__main__":
    main(sys.argv[1])
