#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动给「用户自定义 layer block」的构造器插入构造参数记录。

为什么要这么做？
    自定义 block 的构造参数（inputDim / hiddenDims / activation / dropout /
    features ...）是模型内部唯一无法从外部反推出来的信息。想 100% 复原，
    与其去猜，不如在构造的那一刻把它记下来：

        ConstructorArgs.record(this, "inputDim", inputDim, ...);

    记下来之后，config.json 里就能写出这个 block 的「黑盒身份」：
    类名 + 完整构造参数。复原时用同一套参数重新 new 一次，得到的对象
    与原对象结构完全一致（子模块、层类型、超参、特征表全对），
    再零拷贝灌上权重即可 100% 复现推理。

同时 —— 内置层的结构本来就能拆（module_structure / layer_attributes
已经记录了每一层的完整路径和超参），所以：
    * 能拆的 → 拆（libtorch 内置层 + 容器，通用反射工厂复原）
    * 拆不了的 → 黑盒（类名 + 构造参数，重新实例化）
    两条路都在 config.json 里，复原时优先走黑盒（最准），黑盒不可用时
    退回拆解路径。

用法：
    python3 scripts/instrument_ctor_args.py [--dry-run]
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(HERE, "..", "src", "main", "java", "org", "bytedeco", "pytorch", "recommend")

IMPORT_LINE = "import org.bytedeco.pytorch.export.ConstructorArgs;"

# 这些目录不是「模型结构定义」，跳过
SKIP_DIRS = {"benchmarks", "data", "monitoring", "trainers"}


def find_matching_brace(s, open_idx):
    """返回与 s[open_idx] == '{' 配对的 '}' 的下标。"""
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        c = s[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n and s[i] != q:
                if s[i] == '\\':
                    i += 1
                i += 1
        elif c == '/' and i + 1 < n and s[i + 1] == '/':
            while i < n and s[i] != '\n':
                i += 1
            continue
        elif c == '/' and i + 1 < n and s[i + 1] == '*':
            i += 2
            while i + 1 < n and not (s[i] == '*' and s[i + 1] == '/'):
                i += 1
            i += 1
        elif c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_params(text):
    """把构造器的参数表切成 [(类型, 名字), ...]。"""
    out = []
    depth = 0
    cur = ""
    for ch in text:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    res = []
    for p in out:
        p = p.strip()
        if not p:
            continue
        # 去掉 final / 注解
        p = re.sub(r"@\w+(\([^)]*\))?\s*", "", p).strip()
        p = re.sub(r"^(final|volatile|transient)\s+", "", p).strip()
        if not p:
            continue
        # 最后一个标识符是名字
        m = re.match(r"^(.*?)\s+([A-Za-z_$][\w$]*)$", p, re.S)
        if not m:
            continue
        res.append((m.group(1).strip(), m.group(2).strip()))
    return res


def instrument_file(path, dry=False):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    if "ConstructorArgs.record(" in src:
        return 0, "already"

    changed = 0
    # 逐个类处理
    class_re = re.compile(r"^(\s*)public\s+(?:abstract\s+|final\s+)?class\s+(\w+)\s+extends\s+([\w.]+)\s*\{",
                          re.M)
    for cm in list(class_re.finditer(src)):
        cls_name = cm.group(2)
        base = cm.group(3)
        # 只处理自定义 block：基类不是 libtorch 内置 Impl
        if base.endswith("Impl") or base.endswith("ImplCloneable"):
            continue
        brace = src.index("{", cm.end() - 1)
        end = find_matching_brace(src, brace)
        if end < 0:
            continue
        body = src[brace + 1:end]

        # 找所有构造器
        ctor_re = re.compile(r"public\s+" + re.escape(cls_name) + r"\s*\(([^)]*)\)\s*\{")
        inserts = []
        for tm in ctor_re.finditer(body):
            params = split_params(tm.group(1))
            if not params:
                continue
            ob = body.index("{", tm.end() - 1)
            oe = find_matching_brace(body, ob)
            if oe < 0:
                continue
            cbody = body[ob + 1:oe]
            # 只处理真正调用 super(...) 的构造器（this(...) 委托的不管）
            if "super(" not in cbody:
                continue
            # 生成记录语句
            args = []
            for _, nm in params:
                args.append('"%s", %s' % (nm, nm))
            stmt = "\n        ConstructorArgs.record(this, " + ", ".join(args) + ");\n"
            inserts.append((oe, stmt))

        if not inserts:
            continue
        # 从后往前插（避免影响前面的偏移）
        new_body = body
        for off, stmt in sorted(inserts, key=lambda x: -x[0]):
            new_body = new_body[:off] + stmt + new_body[off:]
        src = src[:brace + 1] + new_body + src[end:]
        changed += len(inserts)

    if changed == 0:
        return 0, "no-ctor"

    # 加 import
    if IMPORT_LINE not in src:
        m = re.search(r"^package\s+[\w.]+\s*;", src, re.M)
        if m:
            src = src[:m.end()] + "\n\n" + IMPORT_LINE + src[m.end():]

    if not dry:
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
    return changed, "ok"


def main():
    dry = "--dry-run" in sys.argv
    total_files = 0
    total_ctors = 0
    for dirpath, dirnames, filenames in os.walk(SRC):
        rel = os.path.relpath(dirpath, SRC)
        parts = rel.split(os.sep)
        if any(p in SKIP_DIRS for p in parts):
            continue
        for fn in filenames:
            if not fn.endswith(".java"):
                continue
            p = os.path.join(dirpath, fn)
            n, st = instrument_file(p, dry)
            if n:
                total_files += 1
                total_ctors += n
                print("%-70s %2d ctor  %s" % (os.path.relpath(p, ROOT), n, st))
    print("---- 插桩完成：%d 个文件，%d 个构造器%s"
          % (total_files, total_ctors, "（dry-run，未写入）" if dry else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
