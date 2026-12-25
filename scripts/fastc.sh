#!/bin/bash
# 快速编译 javacpp-mini-torch 的 Java 源码（不触发 maven / native 重建）
# ★ 必须同时匹配英文 error 和中文 错误（见 CONSTRAINTS.md C1）★
set -e
ROOT="/Users/muller/Documents/javacpp-mini-torch/pytorch"
cd "$ROOT"

CP="target/classes"
for j in target/dependency/*.jar; do CP="$CP:$j"; done
mkdir -p target/fastc

OUT=$(javac -nowarn -proc:none -Xmaxerrs 80 -encoding UTF-8 \
  -d target/fastc -cp "$CP" \
  -sourcepath "src/gen/java:src/main/java" \
  "$@" 2>&1) || true

if echo "$OUT" | grep -qE "error|错误"; then
  echo "$OUT"
  echo "=== COMPILE FAILED ==="
  exit 1
fi
if [ -n "$OUT" ]; then
  echo "$OUT"
fi
echo "=== COMPILE OK ==="
