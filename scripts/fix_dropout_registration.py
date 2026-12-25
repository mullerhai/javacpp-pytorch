#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量修复：把 new DropoutImpl(...) 构造出来的 dropout 层注册成子模块。

背景
----
Module.eval() / train(false) 在 C++ 侧是**递归**遍历子模块树的。
如果 DropoutImpl 没有通过 register_module() 注册，那么它不在子模块树里，
eval() 永远关不掉它 —— 它会一直停在 training=true，于是每次前向都随机置零：

  * 导出 / 回读 / 交叉验证的数值对不上（AKT 实测偏差 1.8e-2，容差 1e-4）
  * 同一输入两次前向结果不同

本脚本在每个 `new DropoutImpl(...)` 语句之后插入
    register_module("dropout", <变量名>);
（若该类已有同名注册则跳过；变量名不同时用实际的名字）。
"""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "src/main/java/org/bytedeco/pytorch/recommend")

# 排除 benchmarks（探针类，不参与生产推理路径）
EXCLUDE_DIRS = ("benchmarks",)

# new DropoutImpl(...) -> 赋值给变量
RE_NEW = re.compile(
    r"(?P<indent>[ \t]*)"
    r"(?:this\.)?(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
    r"new\s+DropoutImpl\s*\([^;]*?\)\s*;"
)


def patch_file(path):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    orig = src

    lines = src.split("\n")
    out = []
    changed = 0
    for idx, line in enumerate(lines):
        out.append(line)
        m = RE_NEW.match(line)
        if not m:
            continue
        var = m.group("var")
        indent = m.group("indent")
        # 已经在附近注册过同名模块就跳过
        window = "\n".join(lines[max(0, idx - 25): idx + 25])
        if re.search(r'register_module\(\s*"%s"' % re.escape(var), window):
            continue
        # 若同名的 dropout 变量已用别的名字注册过，也跳过
        if re.search(r'register_module\(\s*"(dropout|dropout_layer)"', window):
            continue
        out.append('%sregister_module("dropout", %s);' % (indent, var))
        changed += 1

    if changed:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))
    return changed


def main():
    total = 0
    touched = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fn in filenames:
            if not fn.endswith(".java"):
                continue
            p = os.path.join(dirpath, fn)
            n = patch_file(p)
            if n:
                total += n
                touched.append((os.path.relpath(p, ROOT), n))
    for p, n in sorted(touched):
        print("  修复 %-70s +%d" % (p, n))
    print("共修复 %d 处 dropout 注册" % total)


if __name__ == "__main__":
    main()
