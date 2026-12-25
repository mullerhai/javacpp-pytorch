#!/bin/bash
# ★ 5 后端 × 3 权重格式 压测（每个组合独立进程，避免内存累积导致 swap 抖动）★
#
# 用法:
#   scripts/stress_backends.sh [题数] [每题生成上限]
#
# 关键点:
#   1. 每个 (格式, 后端) 组合跑在**独立 JVM 进程**里
#      —— 同一进程连跑 5 个后端会让 MPS 显存累积到 7.5GB，
#         触发 4GB swap 换页，延迟从 30 ms 恶化到 245 ms/token。
#   2. 实时输出（tee），不等跑完。

set -u
cd "$(dirname "$0")/.."

QA=${1:-8}
MAXNEW=${2:-48}
BF16=${BF16_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B}
INT8=${INT8_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8}
INT4=${INT4_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int4}
OUT=${OUT_FILE:-/Volumes/helen/tools/logs/stress_backends.log}

mkdir -p "$(dirname "$OUT")"
: > "$OUT"

echo "=========================================================="
echo "  5 后端 × 3 格式  压测 (MPS, 独立进程)"
echo "  题数=$QA  每题生成上限=$MAXNEW"
echo "  日志: $OUT"
echo "=========================================================="

printf "%-6s %-11s %10s %10s %8s %10s\n" "格式" "后端" "ms/tok" "tok/s" "命中" "RSS(MB)"
printf -- "--------------------------------------------------------------\n"

for fmt in bf16 int8 int4; do
  case $fmt in
    bf16) DIR=$BF16 ;;
    int8) DIR=$INT8 ;;
    int4) DIR=$INT4 ;;
  esac
  [ -f "$DIR/model.safetensors" ] || { echo "跳过 $fmt（不存在）"; continue; }

  for backend in native vllm sglang strata tensorfold; do
    printf "  %-6s %-11s " "$fmt" "$backend"
    LINE=$(./scripts/run_java.sh \
        -Dbench.backend="$backend" \
        -Dbench.only="$fmt" \
        -Dbench.maxNew="$MAXNEW" \
        org.bytedeco.pytorch.demo.BackendThroughputBench \
        "$BF16" "$INT8" "$INT4" "$QA" 2>&1 | tee -a "$OUT" \
        | grep -E "ms/tok" | head -1)
    if [ -n "$LINE" ]; then
      echo "$LINE" | sed 's/^ *//'
    else
      echo "失败（详见 ${OUT}）"
    fi
  done
done

printf -- "--------------------------------------------------------------\n"
echo "完整日志: $OUT"
