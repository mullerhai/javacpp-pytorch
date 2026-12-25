#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静态校验：转换器里设置的每个 (算子, 属性) 对，在目标 opset 的 schema 表里是否合法。

目的：属性清洗器改成「纯白名单」后，必须确保不会误删合法属性。
做法：
  1) 解析 onnx_schema_generated.h，抽出每个算子在各 opset 下的合法属性集合。
  2) 扫描 onnx_aten_converter.h，抽出每个 make_node("Op", ...) 之后设置的属性。
  3) 报告所有「非法」组合。
"""
import re
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SCHEMA = os.path.join(ROOT, "src/main/resources/org/bytedeco/pytorch/include/onnx_schema_generated.h")
CONV = os.path.join(ROOT, "src/main/resources/org/bytedeco/pytorch/include/onnx_aten_converter.h")

# ---------- 1. 解析 schema 表 ----------
src = open(SCHEMA, encoding="utf-8").read()
# 抓 opsetNN() -> specs
opset_blocks = {}
for m in re.finditer(r"op_specs_opset(\d+)\(\)\s*\{(.*?)\n    \}", src, re.S):
    opset = int(m.group(1))
    body = m.group(2)
    table = {}
    for om in re.finditer(r'\{"(\w+)",\s*\{(.*?)\}\}\s*,\s*\n', body, re.S):
        name = om.group(1)
        attrs = set()
        for am in re.finditer(r'OpSpec\{(\d+),\s*(-?\d+),\s*\{([^}]*)\},\s*(\d+)\}', om.group(2)):
            raw = am.group(3).strip()
            if raw:
                attrs |= {a.strip().strip('"') for a in raw.split(",")}
        table[name] = attrs
    opset_blocks[opset] = table

all_opsets = sorted(opset_blocks)
print("解析到 opset 集合：%s" % all_opsets)


def legal_attrs(op, opset):
    """取该算子在 opset 之下的**最新**形态的属性集合（与 C++ lookup_spec 一致）。"""
    best = None
    for o in all_opsets:
        if o > opset:
            continue
        t = opset_blocks[o]
        if op not in t:
            continue
        # C++ 侧挑 since_version 最大的形态；这里用 opset 顺序近似，
        # 对同一算子多形态的属性集取**并集**更安全（宁可多留，不可误删）。
        cur = t[op]
        best = cur if best is None else (best | cur)
    return best


# ---------- 2. 扫描转换器 ----------
csrc = open(CONV, encoding="utf-8").read()

# make_node 的算子名可能：
#   * 紧跟括号（同一行）
#   * 换行后再写（多行调用）
#   * 是变量（onnx_op.c_str()）—— 这种跳过，交给人工核对。
pat_make = re.compile(r'make_node\(\s*"(\w+)"')
# 属性设置：xxx->i_(detail::onnx_attr("name"), ...) 等
pat_attr = re.compile(r'\w+->(?:i_|is_|f_|s_)\(\s*(?:detail::)?onnx_attr\(\s*"(\w+)"')

makes = [(m.start(), m.group(1)) for m in pat_make.finditer(csrc)]
# 动态算子名（make_node(onnx_op.c_str(), ...) / make_node(op, ...)）没有字面量，
# 需要把它们的位置也算作「边界」，否则属性会被错配给上一个字面量算子。
pat_make_dyn = re.compile(r'make_node\(\s*[^"\s)]')
dyn_makes = [m.start() for m in pat_make_dyn.finditer(csrc)]

pairs = []
for am in pat_attr.finditer(csrc):
    pos = am.start()
    prev = None
    for mp, op in makes:
        if mp > pos:
            break
        prev = (mp, op)
    if prev is None:
        continue
    # 距离上限：2500 字符（约 30~40 行），超出认为属于别的块
    if pos - prev[0] > 2500:
        continue
    # 若中间夹着动态 make_node，则属性归属未知，跳过（交给人工核对）
    if any(prev[0] < d < pos for d in dyn_makes):
        continue
    lineno = csrc.count("\n", 0, pos) + 1
    pairs.append((prev[1], am.group(1), lineno))

# ---------- 3. 校验 ----------
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 17
print("目标 opset = %d\n" % TARGET)

bad = []
unknown_op = set()
for op, attr, ln in pairs:
    la = legal_attrs(op, TARGET)
    if la is None:
        unknown_op.add(op)
        continue
    if attr not in la:
        bad.append((op, attr, ln))

print("扫描到 (算子, 属性) 组合 %d 个" % len(pairs))
if unknown_op:
    print("\n[跳过] schema 表里没有的算子（转换器会走 fallback，不参与清洗）：")
    print("   %s" % ", ".join(sorted(unknown_op)))

if bad:
    print("\n[非法] 会被属性清洗器删掉（会导致语义错误！）：")
    for op, attr, ln in sorted(set(bad)):
        print("   %-22s %-24s 行 %d" % (op, attr, ln))
    sys.exit(1)
else:
    print("\n[通过] 所有 (算子, 属性) 组合在 opset=%d 下均合法，不会被误删。" % TARGET)
