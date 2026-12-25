#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把注意力层里的 CPU 因果掩码改成跟随激活张量设备。"""
import re
import sys
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "src", "main", "java", "org", "bytedeco", "pytorch", "recommend", "models")

PAT = re.compile(
    r"torch\.ones\(new long\[\]\{seqLen, seqLen\},\s*"
    r"new TensorOptions\(\)\.dtype\(new (?:org\.bytedeco\.pytorch\.)?ScalarTypeOptional\(([\w.]+)\)\)\s*\)")
FILES = [
    "knowledge_tracing/layers/ConeAttention.java",
    "knowledge_tracing/RelationAttentionLayer.java",
    "knowledge_tracing/SelfAttentionLayer.java",
    "knowledge_tracing/StableTransformerBlock.java",
    "generative/HLLMTransformerBlock.java",
]

for rel in FILES:
    path = os.path.join(BASE, rel)
    s = open(path).read()
    orig = s
    m = re.search(r"Tensor\s+(\w*[sS]cores\w*)\s*=", s)
    ref = m.group(1) if m else "x"
    s2, n = PAT.subn(
        lambda mm: "DevConst.ones(%s, %s, seqLen, seqLen)" % (ref, mm.group(1)), s)
    if n and "recommend.DevConst;" not in s2:
        mm = re.search(r"^import org\.bytedeco\.pytorch\.recommend\.[A-Za-z]+;", s2, re.M)
        if mm:
            s2 = s2[:mm.end()] + "\nimport org.bytedeco.pytorch.recommend.DevConst;" + s2[mm.end():]
        else:
            mm = re.search(r"^import ", s2, re.M)
            s2 = s2[:mm.start()] + "import org.bytedeco.pytorch.recommend.DevConst;\n" + s2[mm.start():]
    if s2 != orig:
        open(path, "w").write(s2)
    print("%-60s 替换 %d 处 (ref=%s)" % (rel, n, ref))
