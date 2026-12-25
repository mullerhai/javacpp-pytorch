#!/usr/bin/env python3
"""精确打印某个 ONNX 节点两个输入的 dtype，并给出 Constant 节点的属性。

用法:
    python3 scripts/onnx_node_dtypes.py <model.onnx> Add_4369
"""
import sys
import struct
import onnx
from onnx import TensorProto

ELEM = {v: k for k, v in TensorProto.DataType.items()}


def elem_name(t):
    return ELEM.get(t, str(t))


def const_dtype(node):
    """从 Constant 节点的 value 属性读出 dtype。"""
    for a in node.attribute:
        if a.name == "value":
            t = a.t
            dt = t.data_type
            dims = list(t.dims)
            vals = None
            if dt == TensorProto.FLOAT and t.float_data:
                vals = t.float_data[0]
            elif dt == TensorProto.INT64 and t.int64_data:
                vals = t.int64_data[0]
            elif dt == TensorProto.FLOAT and len(t.raw_data) >= 4:
                vals = struct.unpack("<f", t.raw_data[:4])[0]
            return elem_name(dt), dims, vals
    return None, None, None


def main():
    path, target = sys.argv[1], sys.argv[2]
    model = onnx.load(path, load_external_data=False)
    graph = model.graph

    init_dtype = {i.name: i.data_type for i in graph.initializer}
    producer = {}
    for nd in graph.node:
        for o in nd.output:
            producer[o] = nd

    print(f"=== {path} ===")
    for node in graph.node:
        if node.name != target:
            continue
        print(f"节点 {node.name} op={node.op_type}")
        print(f"  inputs : {list(node.input)}")
        print(f"  outputs: {list(node.output)}")
        for a in node.attribute:
            print(f"  attr {a.name}: type={a.type} i={a.i} ints={list(a.ints)}")

        for idx, name in enumerate(node.input):
            print(f"\n  --- input[{idx}] = {name} ---")
            if name in init_dtype:
                print(f"      initializer dtype = {elem_name(init_dtype[name])}")
                continue
            prod = producer.get(name)
            if prod is None:
                print("      <graph input or unknown>")
                continue
            print(f"      producer: {prod.op_type} '{prod.name}'")
            if prod.op_type == "Constant":
                dt, dims, v = const_dtype(prod)
                print(f"      CONSTANT dtype={dt} dims={dims} value={v}")
            else:
                for j, i2 in enumerate(prod.input):
                    if i2 in init_dtype:
                        print(f"      prod.input[{j}] = {i2} (initializer, "
                              f"{elem_name(init_dtype[i2])})")
                    else:
                        p2 = producer.get(i2)
                        extra = ""
                        if p2 is not None and p2.op_type == "Constant":
                            dt, dims, v = const_dtype(p2)
                            extra = f"  <- Constant '{p2.name}' dtype={dt} dims={dims} value={v}"
                        print(f"      prod.input[{j}] = {i2}{extra}")
        break


if __name__ == "__main__":
    main()
