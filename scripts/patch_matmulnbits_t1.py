#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 MatMulNBits 节点补 Cast，修 T1 类型不一致。

问题
----
ORT 的 MatMulNBits schema 里 A / scales / Y 都是 T1（float 或 float16），
三者必须同类型。我们导出的图里 A 是 fp16、scales 是 fp32，ORT 拒绝加载：

    Type parameter (T1) of Optype (MatMulNBits) bound to different types
    (tensor(float16) and tensor(float) in node (MatMulNBits_38).

修法
----
在每个 MatMulNBits 前后插 Cast：
    Cast(A -> float) -> MatMulNBits(float A, float scales) -> Cast(-> 原类型)

不改任何权重（external data 一个字节都不动）。

用法
----
    python3 scripts/patch_matmulnbits_t1.py <model.onnx>
"""

import argparse
import sys

import onnx
from onnx import TensorProto

FLOAT = TensorProto.FLOAT
FLOAT16 = TensorProto.FLOAT16


def elem_type_of(graph, name, value_info=None, producer=None):
    """查一个张量的 elem_type。

    顺序：initializer -> value_info -> 图输入/输出 -> 生产者节点反推。
    生产者反推：Cast 看 to 属性；Identity/其它看其输入。
    """
    for init in graph.initializer:
        if init.name == name:
            return init.data_type
    for vi in list(graph.input) + list(graph.output):
        if vi.name == name:
            tt = vi.type.tensor_type
            if tt.elem_type:
                return tt.elem_type
    if value_info is not None and value_info.get(name):
        return value_info[name]
    if producer is not None:
        p = producer.get(name)
        if p is not None:
            if p.op_type == "Cast":
                for a in p.attribute:
                    if a.name == "to":
                        return a.i
            if p.op_type in ("Identity", "Reshape", "Transpose", "Squeeze",
                             "Unsqueeze", "Expand", "Shape"):
                if p.input:
                    return elem_type_of(graph, p.input[0], value_info, producer)
    return None


def build_producer_map(graph):
    """张量名 -> 产生它的节点。"""
    prod = {}
    for node in graph.node:
        for out in node.output:
            prod[out] = node
    return prod


def build_consumer_map(graph):
    """张量名 -> 消费它的节点列表。"""
    cons = {}
    for node in graph.node:
        for inp in node.input:
            cons.setdefault(inp, []).append(node)
    return cons


def infer_consumer_type(graph, out_name, producer, consumers=None):
    """从「谁消费了这个输出」反推下游期望的类型。

    做法：看消费者的**其它输入**（兄弟输入）的类型 —— 它们必须和
    这个输出同类型（否则消费者自己就类型不一致了）。
    """
    if consumers is None:
        consumers = build_consumer_map(graph)
    for c in consumers.get(out_name, []):
        for sib in c.input:
            if sib == out_name:
                continue
            t = elem_type_of(graph, sib, None, producer)
            if t in (FLOAT, FLOAT16):
                return t
    return None


def patch(model_path):
    model = onnx.load(model_path, load_external_data=False)
    graph = model.graph

    # 先建立 value_info 表，方便查中间张量的类型。
    vi_types = {}
    for vi in graph.value_info:
        vi_types[vi.name] = vi.type.tensor_type.elem_type

    new_nodes = []
    n_patched = 0
    producer = build_producer_map(graph)
    consumers = build_consumer_map(graph)

    for node in graph.node:
        if node.op_type != "MatMulNBits":
            new_nodes.append(node)
            continue

        a_name = node.input[0]
        a_type = elem_type_of(graph, a_name, vi_types, producer)
        if a_type is None:
            new_nodes.append(node)
            continue

        # scales 的类型
        s_name = node.input[2]
        s_type = elem_type_of(graph, s_name, vi_types, producer)
        if s_type is None:
            s_type = FLOAT

        if a_type == s_type:
            new_nodes.append(node)
            continue

        # 需要修：A 的类型和 scales 不一致 -> 统一到 scales 的类型。
        target = s_type if s_type in (FLOAT, FLOAT16) else FLOAT
        base = node.name or "MatMulNBits"

        # Cast(A -> target)
        cast_in = onnx.helper.make_node(
            "Cast", [a_name], [f"{base}_cast_in"],
            name=f"{base}_Cast_in", to=target)
        # Cast(算子输出 -> 下游期望的类型)
        #
        # 下游图的类型由**算子输出**决定，而不是算子输入。下游拿到的
        # 是 MatMulNBits 的输出，所以这里必须 Cast 回下游期望的类型
        # （fp32 导出 -> float；fp16 导出 -> float16）。
        #
        # 下游期望什么类型？从「谁消费了这个输出」反推：看消费者的
        # 兄弟输入是什么类型。
        out_type = infer_consumer_type(graph, node.output[0], producer,
                                       consumers) or a_type

        orig_out = node.output[0]
        cast_out = onnx.helper.make_node(
            "Cast", [f"{base}_cast_out_tmp"], [orig_out],
            name=f"{base}_Cast_out", to=out_type)

        node.input[0] = f"{base}_cast_in"
        node.output[0] = f"{base}_cast_out_tmp"

        new_nodes.append(cast_in)
        new_nodes.append(node)
        new_nodes.append(cast_out)
        n_patched += 1

    if n_patched == 0:
        print("[patch] 没有需要修的 MatMulNBits 节点")
        return 0

    del graph.node[:]
    graph.node.extend(new_nodes)

    onnx.save(model, model_path, save_as_external_data=False)

    # 回读校验
    m2 = onnx.load(model_path, load_external_data=False)
    cnt = sum(1 for n in m2.graph.node if n.op_type == "MatMulNBits")
    print(f"[patch] 修了 {n_patched} 个 MatMulNBits 节点")
    print(f"[patch] 回读: MatMulNBits={cnt}, 总节点={len(m2.graph.node)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    args = ap.parse_args()
    sys.exit(patch(args.model))
