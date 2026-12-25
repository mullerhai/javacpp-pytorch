#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""不依赖 onnx 包，直接扫描 ONNX 文件里的 Transpose 节点与其 perm 属性。

用途：定位 ORT 报 "Invalid attribute perm {2,0,1}, input shape = {63,2}"
这类 rank 不匹配的错误点 —— 只靠字符串搜索无法知道 perm 和输入 rank。

ONNX protobuf 结构（简化到够用）：
  ModelProto.graph        = field 7 (GraphProto)
  GraphProto.node         = field 1 (repeated NodeProto)
  GraphProto.input        = field 11
  GraphProto.value_info   = field 13
  NodeProto.input         = field 1 (repeated string)
  NodeProto.output        = field 2 (repeated string)
  NodeProto.op_type       = field 4 (string)
  NodeProto.attribute     = field 5 (repeated AttributeProto)
  AttributeProto.name     = field 1 (string)
  AttributeProto.ints     = field 8 (repeated int64, packed)
  AttributeProto.i         = field 3 (int64)
  TensorProtoProto.dims   = field 1 (repeated int64, packed)
  ValueInfoProto.type     = field 2 (TypeProto)
  TypeProto.tensor_type   = field 1 (Tensor)
  Tensor.shape            = field 2 (TensorShapeProto)
  TensorShapeProto.dim    = field 1 (repeated Dimension)
  Dimension.dim_value     = field 1 (int64)
  Dimension.dim_param     = field 2 (string)
"""
import sys
import struct
from collections import defaultdict


def read_varint(buf, i):
    shift = 0
    val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def parse_fields(buf):
    """Yield (field_number, wire_type, payload) for a protobuf message."""
    i = 0
    n = len(buf)
    while i < n:
        key, i = read_varint(buf, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, i = read_varint(buf, i)
            yield fno, wt, v
        elif wt == 1:
            yield fno, wt, buf[i:i + 8]
            i += 8
        elif wt == 2:
            ln, i = read_varint(buf, i)
            yield fno, wt, buf[i:i + ln]
            i += ln
        elif wt == 5:
            yield fno, wt, buf[i:i + 4]
            i += 4
        else:
            raise ValueError("unsupported wire type %d at %d" % (wt, i))


def packed_varints(buf):
    out = []
    i = 0
    while i < len(buf):
        v, i = read_varint(buf, i)
        out.append(v)
    return out


def parse_dims(buf):
    """TensorShapeProto -> list of int (dim_value) or str (dim_param)."""
    dims = []
    for fno, wt, pl in parse_fields(buf):
        if fno == 1 and wt == 2:  # Dimension
            val = None
            for f2, w2, p2 in parse_fields(pl):
                if f2 == 1 and w2 == 0:
                    val = int(p2)
                elif f2 == 2 and w2 == 2:
                    val = p2.decode("utf-8", "replace")
            dims.append(val)
    return dims


def parse_value_info(buf):
    """ValueInfoProto -> shape list or None."""
    for fno, wt, pl in parse_fields(buf):
        if fno == 2 and wt == 2:  # type
            for f2, w2, p2 in parse_fields(pl):
                if f2 == 1 and w2 == 2:  # tensor_type
                    for f3, w3, p3 in parse_fields(p2):
                        if f3 == 2 and w3 == 2:  # shape
                            return parse_dims(p3)
    return None


def parse_attr(buf):
    name = None
    ints = []
    i = None
    for fno, wt, pl in parse_fields(buf):
        if fno == 1 and wt == 2:
            name = pl.decode("utf-8", "replace")
        elif fno == 8 and wt == 2:
            ints.extend(packed_varints(pl))
        elif fno == 8 and wt == 0:
            ints.append(pl)
        elif fno == 3 and wt == 0:
            i = pl
    return name, ints, i


def parse_node(buf):
    ins, outs, op, attrs = [], [], None, {}
    for fno, wt, pl in parse_fields(buf):
        if fno == 1 and wt == 2:
            ins.append(pl.decode("utf-8", "replace"))
        elif fno == 2 and wt == 2:
            outs.append(pl.decode("utf-8", "replace"))
        elif fno == 4 and wt == 2:
            op = pl.decode("utf-8", "replace")
        elif fno == 5 and wt == 2:
            nm, ints, iv = parse_attr(pl)
            attrs[nm] = ints if ints else iv
    return ins, outs, op, attrs


def main(path):
    data = open(path, "rb").read()
    graph = None
    for fno, wt, pl in parse_fields(data):
        if fno == 7 and wt == 2:
            graph = pl
            break
    if graph is None:
        print("no graph found")
        return

    nodes = []
    shapes = {}
    for fno, wt, pl in parse_fields(graph):
        if fno == 1 and wt == 2:
            nodes.append(parse_node(pl))
        elif fno == 11 and wt == 2:
            nm = None
            for f2, w2, p2 in parse_fields(pl):
                if f2 == 1 and w2 == 2:
                    nm = p2.decode("utf-8", "replace")
            sh = parse_value_info(pl)
            if nm:
                shapes[nm] = sh
        elif fno == 13 and wt == 2:
            nm = None
            for f2, w2, p2 in parse_fields(pl):
                if f2 == 1 and w2 == 2:
                    nm = p2.decode("utf-8", "replace")
            sh = parse_value_info(pl)
            if nm:
                shapes[nm] = sh

    print("nodes = %d" % len(nodes))

    # 统计每个输出的 rank
    producer = {}
    for idx, (ins, outs, op, attrs) in enumerate(nodes):
        for o in outs:
            producer[o] = (idx, op)

    bad = 0
    for idx, (ins, outs, op, attrs) in enumerate(nodes):
        if op != "Transpose":
            continue
        perm = attrs.get("perm")
        if not isinstance(perm, list):
            continue
        # 找出输入的 rank
        rank = None
        for src in ins:
            if src in shapes and shapes[src] is not None:
                rank = len(shapes[src])
                break
        if rank is None:
            # 从生产者推断
            if ins and ins[0] in producer:
                pidx, pop = producer[ins[0]]
                pin, _, _, _ = nodes[pidx]
                for src in pin:
                    if src in shapes and shapes[src] is not None:
                        rank = len(shapes[src])
                        break
        if rank is not None and len(perm) != rank:
            bad += 1
            print("  ✗ node[%d] %s perm=%s but input rank=%d (input=%s)"
                  % (idx, outs[0] if outs else "?", perm, rank, ins[0] if ins else "?"))
            # 打印上游
            for src in ins:
                if src in producer:
                    pidx, pop = producer[src]
                    print("      ← producer node[%d] %s out=%s" % (pidx, pop, src))
    if bad == 0:
        print("no rank/perm mismatch found in Transpose nodes")


if __name__ == "__main__":
    main(sys.argv[1])
