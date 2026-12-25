#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ONNX 图里的 contrib 算子改成正确的 domain。

背景
----
ONNX Runtime 的 contrib 算子（``com.microsoft::MatMulNBits`` 等）**不在**
ONNX 官方默认域（``""``）里。写图时如果用了默认域，ORT 加载会报：

    No Op registered for MatMulNBits with domain_version of 21

修复要做两件事：
  1. 把节点的 ``domain`` 从 ``""`` 改成 ``"com.microsoft"``；
  2. 在 ``opset_import`` 里补一条 ``{domain: "com.microsoft", version: 1}``。

本脚本用**官方 onnx protobuf**（不是手写 wire format）读写模型。

用法
----
    python3 scripts/fix_contrib_domain.py <model.onnx> [--domain com.microsoft]
"""

import argparse
import sys

import onnx
from onnx import helper, TensorProto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--domain", default="com.microsoft",
                    help="contrib 算子的域名（默认 com.microsoft）")
    ap.add_argument("--version", type=int, default=1,
                    help="该域的 opset 版本（默认 1）")
    ap.add_argument("--ops", default="MatMulNBits",
                    help="要改域的算子名，逗号分隔")
    args = ap.parse_args()

    model = onnx.load(args.model, load_external_data=False)
    graph = model.graph
    ops = {s.strip() for s in args.ops.split(",") if s.strip()}

    # ---- 1. 改节点 domain ------------------------------------------------
    changed = []
    for node in graph.node:
        if node.op_type in ops and node.domain in ("", "ai.onnx"):
            node.domain = args.domain
            changed.append(node.name or node.op_type)

    # ---- 2. 补 opset_import ---------------------------------------------
    have = {(o.domain or ""): o.version for o in model.opset_import}
    if args.domain not in have:
        entry = model.opset_import.add()
        entry.domain = args.domain
        entry.version = args.version
        print(f"[fix] 新增 opset_import: {args.domain} = {args.version}")
    else:
        print(f"[fix] opset_import 已存在: {args.domain} = {have[args.domain]}")

    # ---- 3. 保存 ---------------------------------------------------------
    #
    # 关键：大权重本来就已经是 external data（data_location=EXTERNAL +
    # external_data={location, offset, length}）。这里**不能再走**
    # onnx.save(..., save_as_external_data=True) —— 那条路径会试图把
    # 外部张量重新写一遍，要求目标 .data 文件不存在，而且会重排 offset。
    #
    # 正确做法：直接序列化 proto。external_data 条目原样保留，
    # .onnx.data 一个字节都不用动。
    onnx.save(model, args.model, save_as_external_data=False)

    print(f"[fix] 改写 {len(changed)} 个节点的 domain -> {args.domain}")
    if changed:
        print(f"[fix] 示例: {changed[:5]}")

    # ---- 4. 回读校验 -----------------------------------------------------
    m2 = onnx.load(args.model, load_external_data=False)
    cnt = sum(1 for n in m2.graph.node
              if n.op_type == "MatMulNBits" and n.domain == args.domain)
    print(f"[fix] 校验: MatMulNBits(domain={args.domain}) = {cnt}")
    print("[fix] opset_import =", [(o.domain, o.version) for o in m2.opset_import])
    return 0 if cnt > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
