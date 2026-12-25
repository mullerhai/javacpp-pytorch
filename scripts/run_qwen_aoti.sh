#!/usr/bin/env bash
# 运行 Qwen2.5-0.5B-Instruct 的 AOTI 导出验证（需要 MPS + C++ 编译器）。
#
# 用法: bash scripts/run_qwen_aoti.sh [max_new]
set -euo pipefail
cd "$(dirname "$0")/.."

MAX_NEW="${1:-16}"
OUT="models/Qwen__Qwen2.5-0.5B-Instruct/export/aoti"

rm -rf "$OUT"
exec bash scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextAoti \
    models/Qwen__Qwen2.5-0.5B-Instruct \
    --device mps --max-new "$MAX_NEW"
