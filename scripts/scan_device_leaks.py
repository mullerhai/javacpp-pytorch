#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
扫描推荐模型源码，找出「在 forward / 子层里创建常量张量但没有跟随设备」的位置。

背景：MPS 模式下，torch.ones / torch.zeros / torch.arange / torch.tensor / torch.full
等在 CPU 上创建的常量张量，与 MPS 上的激活张量做二元运算时会报
    "Expected all tensors to be on the same device, but found at least two devices"
在 CPU 模式下这类割裂完全看不出来，所以必须静态扫出来。

用法: python3 scripts/scan_device_leaks.py [目录...]
"""
import os
import re
import sys

# 创建常量张量的调用
CREATE_RE = re.compile(
    r"torch\.(ones|zeros|full|arange|linspace|eye|tensor|randn|rand|randint)\s*\(")
# 已经在这些函数体里创建、且已经显式 .to(device) 的行（粗略跳过）
TO_DEVICE_RE = re.compile(r"\.to\s*\(\s*new Device\(|\.to\s*\(\s*dev\b|\.to\s*\(\s*DeviceSupport")

DEFAULT_DIRS = [
    "src/main/java/org/bytedeco/pytorch/recommend/models",
    "src/main/java/org/bytedeco/pytorch/recommend/basic",
]


def scan_file(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []
    hits = []
    for i, line in enumerate(lines):
        if not CREATE_RE.search(line):
            continue
        # 看这一行往后 6 行有没有显式搬设备
        window = "".join(lines[i:i + 7])
        if TO_DEVICE_RE.search(window):
            continue
        hits.append((i + 1, line.rstrip()))
    return hits


def main():
    dirs = sys.argv[1:] or DEFAULT_DIRS
    total = 0
    for d in dirs:
        for root, _dirs, files in os.walk(d):
            for fn in files:
                if not fn.endswith(".java"):
                    continue
                p = os.path.join(root, fn)
                hits = scan_file(p)
                if hits:
                    print("=" * 70)
                    print(p)
                    for ln, text in hits:
                        print("  %5d: %s" % (ln, text.strip()[:110]))
                        total += 1
    print("=" * 70)
    print("合计可疑点: %d" % total)


if __name__ == "__main__":
    main()
