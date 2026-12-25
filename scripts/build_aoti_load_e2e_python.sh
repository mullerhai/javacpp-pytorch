#!/usr/bin/env bash
# 方向 B：Python 官方导出的 .pt2 -> C++ 端加载推理。
#
# Python 官方 AOTI 生成的 .so 是链接 Python 版 libtorch 编译的，
# 所以这个验证程序必须用同一套 libtorch / 头文件来编译，否则会出现
# ABI 不一致（符号冲突 / abort）。
#
# 用法: build_aoti_load_e2e_python.sh <输出二进制>
set -euo pipefail

PYTORCH_DIR="${PYTORCH_DIR:-/Users/muller/miniconda3/lib/python3.13/site-packages/torch}"
SRC="$(cd "$(dirname "$0")" && pwd)/aoti_load_e2e.cpp"
OUT="${1:-/tmp/aoti_load_e2e_py}"

INCLUDE_DIR="$(cd "$(dirname "$SRC")/../src/main/resources/org/bytedeco/pytorch/include" && pwd)"
LIB_DIR="$PYTORCH_DIR/lib"

echo "PYTORCH_DIR = $PYTORCH_DIR"
echo "INCLUDE_DIR = $INCLUDE_DIR"
echo "LIB_DIR     = $LIB_DIR"

clang++ -std=c++20 -O2 -g -fPIC \
  -I"$INCLUDE_DIR" \
  -I"$PYTORCH_DIR/include" \
  -I"$PYTORCH_DIR/include/torch/csrc/api/include" \
  -L"$LIB_DIR" \
  -Wl,-rpath,"$LIB_DIR" \
  "$SRC" \
  -o "$OUT" \
  -ltorch -ltorch_cpu -lc10 -lz -ldl

echo "built $OUT"
