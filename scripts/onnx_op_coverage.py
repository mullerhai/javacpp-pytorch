#!/usr/bin/env python3
"""ONNX 算子覆盖度分析：把 Python 侧的「事实来源」和 C++ 侧的实现做对照。

事实来源（全部来自 Python 生态，不是手抄）：
  * onnx.defs.get_all_schemas_with_history()  -> 官方算子全集 + 历史版本
  * onnx.defs.get_all_schemas()              -> 最新版本
  * onnxruntime 内部算子注册表               -> ORT 实际支持的算子
  * torch.onnx 的 symbolic_opset*.py          -> PyTorch 的映射规则（ATen->ONNX 方向）

用法：
    python3 scripts/onnx_op_coverage.py                 # 打印报告
    python3 scripts/onnx_op_coverage.py --dump out.txt  # 导出完整清单
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OP_MAP_H = os.path.join(
    ROOT, "src/main/resources/org/bytedeco/pytorch/include/onnx_op_map.h"
)
IMPORT_H = os.path.join(
    ROOT, "src/main/resources/org/bytedeco/pytorch/include/onnx_import_impl.h"
)


# ---------------------------------------------------------------------------
# 1. 解析 C++ 侧的实现表
# ---------------------------------------------------------------------------
RULE_RE = re.compile(
    r'\{"([A-Za-z0-9_]+)",\s*"([^"]+)",\s*OpKind::([A-Z_]+)\}'
)


def parse_cpp_map():
    """返回 {onnx_op: (aten_op, kind)}。"""
    with open(OP_MAP_H, encoding="utf-8") as f:
        text = f.read()
    # 只取 onnx_op_rules() 那个函数体里的条目
    start = text.find("onnx_op_rules()")
    body = text[start:] if start >= 0 else text
    rules = {}
    for m in RULE_RE.finditer(body):
        rules[m.group(1)] = (m.group(2), m.group(3))
    return rules


def parse_cpp_specials():
    """解析 translate_node 里显式处理（`if (op == "X")`）的算子名。"""
    with open(IMPORT_H, encoding="utf-8") as f:
        text = f.read()
    return set(re.findall(r'op\s*==\s*"([A-Za-z0-9_]+)"', text))


# ---------------------------------------------------------------------------
# 2. Python 侧的事实来源
# ---------------------------------------------------------------------------
def onnx_schemas():
    import onnx
    latest = {}
    history = defaultdict(list)
    for s in onnx.defs.get_all_schemas_with_history():
        history[s.name].append(s.since_version)
        if s.name not in latest or s.since_version > latest[s.name].since_version:
            latest[s.name] = s
    return latest, history


def ort_ops():
    """ORT 内部注册的算子名（若包内可枚举）。"""
    try:
        import onnxruntime as ort
        names = set()
        # ORT 暴露的 op 列表（若版本提供）
        for attr in ("get_all_operator_schema",):
            fn = getattr(ort, attr, None)
            if fn is not None:
                for s in fn():
                    names.add(s.name)
        if names:
            return names
    except Exception:
        pass
    return None


def torch_symbolic_ops():
    """torch.onnx 里为哪些 ATen 算子写了 symbolic（= 有一一对应的 ONNX 算子）。"""
    import torch.onnx
    import torch.onnx.symbolic_helper as sh

    names = set()
    for attr in dir(torch.onnx):
        obj = getattr(torch.onnx, attr)
        if isinstance(obj, torch._C._jit_pass_onnx  # placeholder, never true
                      ) if False else False:
            pass
    # symbolic_opsetN.py 里的函数都返回 "op-name"，用源码扫描更直接
    import torch.onnx as _t

    try:
        import importlib
        import pkgutil

        pkg_path = os.path.dirname(_t.__file__)
        for _, modname, _ in pkgutil.iter_modules([pkg_path]):
            if not modname.startswith("symbolic_opset"):
                continue
            m = importlib.import_module("torch.onnx." + modname)
            for attr in dir(m):
                fn = getattr(m, attr)
                if not callable(fn):
                    continue
                code = getattr(fn, "__code__", None)
                if code is None:
                    continue
                for const in code.co_consts:
                    if isinstance(const, str) and const[:1].isupper() and " " not in const:
                        if const[0].isupper() and re.fullmatch(r"[A-Z][A-Za-z0-9_]*", const):
                            names.add(const)
    except Exception:
        pass
    return names


# ---------------------------------------------------------------------------
# 3. 报告
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", help="把完整清单写到文件")
    args = ap.parse_args()

    rules = parse_cpp_map()
    specials = parse_cpp_specials()

    try:
        latest, history = onnx_schemas()
    except ImportError:
        print("需要 onnx 包: pip install onnx", file=sys.stderr)
        return 2

    official = sorted(latest.keys())

    covered = set(rules) | specials
    missing = [op for op in official if op not in covered]
    extra = [op for op in sorted(covered) if op not in latest]

    lines = []
    lines.append("=" * 78)
    lines.append("ONNX 算子覆盖度报告")
    lines.append("=" * 78)
    lines.append(f"ONNX 官方算子总数        : {len(official)}")
    lines.append(f"C++ 映射表条目            : {len(rules)}")
    lines.append(f"C++ 特殊处理条目          : {len(specials)}")
    lines.append(f"合计覆盖                  : {len(covered)}")
    lines.append(f"未覆盖                    : {len(missing)}")
    lines.append("")
    lines.append("-" * 78)
    lines.append("未覆盖的官方算子：")
    lines.append("-" * 78)
    for op in missing:
        s = latest[op]
        dom = s.domain or "ai.onnx"
        hist = history[op]
        lines.append(f"  {op:<38} since={s.since_version:<3} domain={dom}")
        lines.append(f"      summary: {getattr(s, 'doc', '')[:120]}")
        ins = [i.name for i in s.inputs]
        outs = [o.name for o in s.outputs]
        lines.append(f"      inputs : {ins}")
        lines.append(f"      outputs: {outs}")
        attrs = []
        for a in s.attributes.values():
            attrs.append(f"{a.name}:{a.type}")
        lines.append(f"      attrs  : {attrs}")
        lines.append("")

    if extra:
        lines.append("-" * 78)
        lines.append("映射表里有、但不在官方最新算子列表里的（可能是历史版本或拼写错误）：")
        lines.append("-" * 78)
        for op in extra:
            hist = history.get(op)
            lines.append(f"  {op:<38} {('历史版本 ' + str(sorted(set(hist)))) if hist else '未知'}")
        lines.append("")

    ort = ort_ops()
    if ort:
        lines.append("-" * 78)
        lines.append(f"ORT 注册算子 {len(ort)} 个；官方算子中 ORT 未覆盖的：")
        lines.append("-" * 78)
        for op in official:
            if op not in ort:
                lines.append(f"  {op}")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            f.write(report)
            f.write("\n\n### 完整清单 ###\n")
            for op in official:
                s = latest[op]
                status = "RULE" if op in rules else ("SPECIAL" if op in specials else "MISS")
                aten = rules.get(op, ("", ""))[0]
                f.write(
                    f"{op}\t{status}\t{aten}\tdomain={s.domain or 'ai.onnx'}\t"
                    f"since={s.since_version}\thist={sorted(set(history[op]))}\n"
                )
        print(f"完整清单已写入 {args.dump}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
