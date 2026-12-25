#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量把「forward 内创建的常量张量」改成跟随参考张量设备。

背景：MPS 模式下，torch.ones / torch.zeros / torch.arange 等在 CPU 上创建的常量，
与 MPS 上的激活张量做二元运算会报
    "Expected all tensors to be on the same device, but found at least two devices"
    "Passed CPU tensor to MPS op"

做法：把 `torch.ones(shape, opts)` 改成 `DevConst.ones(ref, dtype, shape)`，
其中 ref 是该作用域里能拿到的、在设备上的激活张量。

用法: python3 scripts/fix_device_consts.py <文件...>
"""
import re
import sys
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PKG = "org.bytedeco.pytorch.recommend"

# (文件后缀, 原始正则, 替换模板)
# {ref} 会由调用方指定的参考张量名填充
RULES = []


def add_rule(pattern, replacement):
    RULES.append((re.compile(pattern, re.S), replacement))


# ---- 1. torch.ones(new long[]{a, b}, opts) ----
add_rule(
    r"torch\.ones\(\s*new long\[\]\{([^}]*)\}\s*,\s*"
    r"new TensorOptions\(\)\.dtype\(new (?:org\.bytedeco\.pytorch\.)?ScalarTypeOptional\((\w+)\)\)\s*\)",
    lambda m: "DevConst.ones(%s, %s, %s)" % (m.group("ref"), m.group(2), m.group(1).strip())
)

# ---- 2. torch.zeros(new long[]{...}, opts) ----
add_rule(
    r"torch\.zeros\(\s*new long\[\]\{([^}]*)\}\s*,\s*"
    r"new TensorOptions\(\)\.dtype\(new (?:org\.bytedeco\.pytorch\.)?ScalarTypeOptional\((\w+)\)\)\s*\)",
    lambda m: "DevConst.zeros(%s, %s, %s)" % (m.group("ref"), m.group(2), m.group(1).strip())
)

# ---- 3. torch.arange(new Scalar(n), opts) ----
add_rule(
    r"torch\.arange\(\s*new Scalar\(([^)]*)\)\s*,\s*"
    r"new TensorOptions\(\)\.dtype\(new (?:org\.bytedeco\.pytorch\.)?ScalarTypeOptional\((\w+)\)\)\s*\)",
    lambda m: "DevConst.arange(%s, %s, %s)" % (m.group("ref"), m.group(2), m.group(1).strip())
)


def process(path, ref, only_line=None):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    orig = src
    count = 0
    for rx, repl in RULES:
        def do(m):
            nonlocal count
            count += 1
            return repl(m)
        src = rx.sub(do, src)
    if src == orig:
        return 0
    # 补 import
    if "DevConst" in src and "import %s.DevConst;" % PKG not in src:
        # 插到第一个 import org.bytedeco.pytorch.recommend 之后
        m = re.search(r"^import %s\.[A-Za-z]+;" % re.escape(PKG), src, re.M)
        if m:
            src = src[:m.end()] + "\nimport %s.DevConst;" % PKG + src[m.end():]
        else:
            m = re.search(r"^import ", src, re.M)
            src = src[:m.start()] + "import %s.DevConst;\n" % PKG + src[m.start():]
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    return count


def main():
    if len(sys.argv) < 2:
        print("用法: python3 scripts/fix_device_consts.py <文件> [参考张量名]")
        print("参考张量名默认按规则自动推断（见 scripts/device_const_fixes.json）")
        return 1
    import json
    fix_file = os.path.join(ROOT, "scripts", "device_const_fixes.json")
    table = {}
    if os.path.exists(fix_file):
        with open(fix_file, "r", encoding="utf-8") as f:
            table = json.load(f)
    for p in sys.argv[1:]:
        ref = sys.argv[2] if len(sys.argv) > 2 else table.get(os.path.basename(p), "x")
        n = process(p, ref)
        print("%-70s 替换 %d 处 (ref=%s)" % (p, n, ref))
    return 0


if __name__ == "__main__":
    sys.exit(main())
