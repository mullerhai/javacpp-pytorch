#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把我们的 C++ 模板表 (onnx_op_templates.h) 与 PyTorch 官方 symbolic
(symbolic_opset9/13/17/19.py) 逐条对账，找出语义不一致的映射。

用法:
    python scripts/audit_templates_vs_official.py
"""
import re
import os
import sys

TORCH_DIR = os.path.expanduser(
    "~/miniconda3/lib/python3.13/site-packages/torch/onnx/_internal/torchscript_exporter")
TPL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src/main/resources/org/bytedeco/pytorch/include/onnx_op_templates.h")


def load_templates():
    """解析 onnx_op_templates.h，返回 {aten_op: [ (op, inputs, attrs, nout) ] }。"""
    src = open(TPL, encoding="utf-8").read()
    out = {}
    # 每条记录形如:  {"name", OpTemplate({Step{...}, Step{...}}, {ConstSpec(...)}, n, m)},
    for m in re.finditer(r'\{"([A-Za-z0-9_]+)",\s*OpTemplate\(\{', src):
        name = m.group(1)
        # 从匹配位置往后找该条记录的结束（"})," 或 "}},"）
        i = m.end()
        depth = 1
        start = i
        while i < len(src) and depth > 0:
            c = src[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        body = src[start:i]
        steps = []
        for sm in re.finditer(
                r'Step\{"([A-Za-z0-9_]+)",\s*\{([^}]*)\},\s*\{([^}]*)\},\s*(\d+)\}', body):
            op = sm.group(1)
            inputs = re.findall(r'"([^"]*)"', sm.group(2))
            attr_s = sm.group(3)
            attrs = re.findall(r'Attr::of_\w+\("([^"]+)"', attr_s)
            nout = int(sm.group(4))
            steps.append((op, inputs, attrs, nout))
        if steps:
            out[name] = steps
    return out


def load_official():
    """扫描官方 symbolic_*.py，抓出每个 aten 算子生成的 ONNX 算子名。"""
    official = {}
    if not os.path.isdir(TORCH_DIR):
        return official
    for fn in sorted(os.listdir(TORCH_DIR)):
        if not fn.startswith("symbolic_opset"):
            continue
        path = os.path.join(TORCH_DIR, fn)
        try:
            text = open(path, encoding="utf-8").read()
        except OSError:
            continue
        for m in re.finditer(
                r'@_onnx_symbolic\("aten::([A-Za-z0-9_]+)"\)[\s\S]{0,600}?def\s+\w+\(',
                text):
            op = m.group(1)
            # 取该函数体里 g.op("Xxx") 的算子名
            start = m.end()
            body = text[start:start + 2500]
            ops = []
            for om in re.finditer(r'g\.op\(\s*"([A-Za-z0-9_]+)"', body):
                if om.group(1) not in ops:
                    ops.append(om.group(1))
            if ops:
                official.setdefault(op, set()).update(ops)
    return official


def main():
    ours = load_templates()
    off = load_official()
    print("=" * 78)
    print(" 模板表 vs PyTorch 官方 symbolic 对账")
    print("=" * 78)
    print(f" 我们模板条目 : {len(ours)}")
    print(f" 官方 aten 算子: {len(off)}")
    print()

    bad = []
    for name, steps in sorted(ours.items()):
        our_ops = [s[0] for s in steps]
        if name not in off:
            continue
        off_ops = off[name]
        # 官方可能返回多算子组合，只要我们的是其中一个就算「对得上」
        if any(o in off_ops for o in our_ops):
            continue
        bad.append((name, our_ops, sorted(off_ops)))

    if not bad:
        print(" [通过] 所有有官方对应关系的模板，算子名都对得上")
        return 0

    print(f" [差异] {len(bad)} 条模板的算子名与官方不一致：")
    print()
    for name, our_ops, off_ops in bad:
        print(f"   aten::{name}")
        print(f"      我们  : {' -> '.join(our_ops)}")
        print(f"      官方  : {' / '.join(off_ops)}")
        print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
