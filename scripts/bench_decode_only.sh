#!/usr/bin/env bash
# ★ 干净的 decode 速度测量（不含 prefill / tokenizer / QA 评分）★
#
# 为什么要单独测：
#   BackendThroughputBench 的 ms/tok 包含了 prefill + 分词 + QA 评分，
#   而 prompt 长度差异很大 ⇒ 数字抖动明显，不利于比较优化效果。
#   这里只测「解码阶段」的纯速度。
#
# 每次只跑一个后端 + 一种格式，进程隔离，避免 MPS 内存累加。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BF16="${BF16_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B}"
INT8="${INT8_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8}"
INT4="${INT4_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int4}"

BACKEND="${1:-native}"
FMT="${2:-bf16}"
STEPS="${3:-60}"
CTX="${4:-512}"

case "$FMT" in
  bf16) DIR="$BF16" ;;
  int8) DIR="$INT8" ;;
  int4) DIR="$INT4" ;;
  *) echo "未知格式: $FMT" >&2; exit 1 ;;
esac

echo "════════ $BACKEND / $FMT (ctx=$CTX, steps=$STEPS) ════════"
"$ROOT/scripts/run_java.sh" \
  "-Dbench.backend=$BACKEND" \
  "-Dbench.only=$FMT" \
  org.bytedeco.pytorch.demo.DecodeSpeedOnly \
  "$DIR" "$STEPS" "$CTX" 2>&1 \
  | grep -vE "^\s*at |DEBUG|WeightLoader\]|AutoModel\]|^\s*$"
