#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐节点对比 int4 模型和 fp32 模型的结构差异。

int4 模型把 ``MatMul(A, Transpose(W))`` 换成了
``MatMulNBits(A, W_q4, W_scale)``。除了这 169 个节点，
其余节点应该**完全一致**。

本脚本：
  1. 按「节点名」对齐两个图（去掉 _t / _q4 之类的后缀差异）；
  2. 报告每个 MatMulNBits 对应的原 MatMul 的输入/输出连接是否一致；
  3. 找出所有**除了替换以外的差异**。

用法
----
    python3 scripts/diff_graphs.py <int4.onnx> <fp32.onnx>
"""

import sys

import onnx


def load(p):
    return onnx.load(p, load_external_data=False).graph


def norm(name):
    """把张量名归一化，便于跨模型比较。

    int4 侧:  ``onnx_weight_2_t_q4`` / ``onnx_weight_2_t_scale``
    fp32 侧:  ``onnx_weight_2_t``  (Transpose 的输出)
    """
    for suf in ("_q4", "_q8", "_scale"):
        if name.endswith(suf):
            name = name[: -len(suf)]
    return name


def main():
    gi = load(sys.argv[1])
    gf = load(sys.argv[2])

    ni = {n.name: n for n in gi.node}
    nf = {n.name: n for n in gf.node}

    print("=" * 72)
    print("图结构差异分析")
    print("=" * 72)
    print(f"int4 节点数: {len(gi.node)}   fp32 节点数: {len(gf.node)}")

    only_i = set(ni) - set(nf)
    only_f = set(nf) - set(ni)
    print(f"\n只在 int4 里的节点: {len(only_i)}")
    print(f"只在 fp32 里的节点: {len(only_f)}")

    # 只在 fp32 里的应该是 Transpose（被常量折叠掉了）
    transposes = [nf[n] for n in only_f if nf[n].op_type == "Transpose"]
    print(f"  其中 Transpose: {len(transposes)}（预期：常量折叠后消失）")
    other_f = [nf[n] for n in only_f if nf[n].op_type != "Transpose"]
    if other_f:
        print(f"  !! 意外的 fp32 独有节点 {len(other_f)} 个:")
        for n in other_f[:10]:
            print(f"     {n.name}: {n.op_type} in={list(n.input)}")

    only_i_types = {}
    for n in only_i:
        only_i_types.setdefault(ni[n].op_type, []).append(n)
    print(f"\n只在 int4 里的节点类型:")
    for t, v in sorted(only_i_types.items()):
        print(f"  {t}: {len(v)}")

    # ---- 核心检查：MatMulNBits 的连接是否与原 MatMul 一致 ---------------
    print()
    print("=" * 72)
    print("MatMulNBits 连接一致性检查")
    print("=" * 72)

    # fp32: 记录每个 MatMul 的 (输入0, 输入1的归一化名)
    fp32_matmul = {}
    for n in gf.node:
        if n.op_type == "MatMul":
            fp32_matmul[n.name] = n

    n_match = 0
    n_mismatch = 0
    problems = []

    for node in gi.node:
        if node.op_type != "MatMulNBits":
            continue
        # int4 节点名 MatMulNBits_24 <-> fp32 节点名 MatMul_25 ?
        # 通过「输出的消费者」来找对应的 fp32 MatMul
        # 更稳的方法：用 MatMulNBits 的输出名去 fp32 图里找同名 MatMul
        # （导出时节点输出名通常保持一致）
        cand = None
        for fname, fnode in fp32_matmul.items():
            if fnode.output and fnode.output[0] == node.output[0]:
                cand = fnode
                break
        if cand is None:
            problems.append(f"{node.name}: fp32 图里找不到输出同名的 MatMul")
            continue

        a_i = node.input[0]
        b_i = norm(node.input[1])
        a_f = cand.input[0]
        b_f = cand.input[1]

        # fp32 的 b_f 是 Transpose 的输出，追溯到 initializer
        trans_src = {}
        for n in gf.node:
            if n.op_type == "Transpose":
                trans_src[n.output[0]] = n.input[0]
        b_f_src = trans_src.get(b_f, b_f)

        ok_a = (a_i == a_f)
        ok_b = (b_i == b_f_src)
        if ok_a and ok_b:
            n_match += 1
        else:
            n_mismatch += 1
            if len(problems) < 10:
                problems.append(
                    f"{node.name}: A int4={a_i} fp32={a_f} (同={ok_a}); "
                    f"B int4={b_i} fp32源={b_f_src} (同={ok_b})")

    print(f"连接一致: {n_match}   不一致: {n_mismatch}")
    for p in problems:
        print("  !!", p)

    # ---- 检查 fp32 图里「没被替换」的 MatMul ----------------------------
    replaced_outputs = {n.output[0] for n in gi.node
                        if n.op_type == "MatMulNBits"}
    leftover = [n for n in gf.node
                if n.op_type == "MatMul" and n.output and n.output[0] not in replaced_outputs]
    print(f"\nfp32 里共有 {len(fp32_matmul)} 个 MatMul；"
          f"int4 替换了 {len(replaced_outputs)} 个")
    print(f"fp32 中未被替换的 MatMul: {len(leftover)}")
    for n in leftover[:5]:
        print(f"   {n.name}: in={list(n.input)} out={list(n.output)}")


if __name__ == "__main__":
    main()
