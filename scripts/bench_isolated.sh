#!/usr/bin/env bash
# ★ 隔离进程跑后端基准 ★
#
# 为什么必须隔离进程：
#   MPS 的 caching allocator 会把已释放的显存块留在进程内（MPS_HIGH_WATERMARK_RATIO=0.0
#   只能让空闲块归还系统，但已加载的模型张量不会自动释放）。
#   在同一个 JVM 里顺序跑 5 个后端 ⇒ MPS tensor 累加到 7.5 GB
#   ⇒ 统一内存 98% + 系统 swap 4 GB ⇒ 延迟从 30 ms 恶化到 245 ms/token。
#
# 隔离进程后每个后端独占一块干净内存，实测全部稳定在 ~28 ms/token。
#
# 用法：
#   scripts/bench_isolated.sh <backend> <format> [qaLimit]
#   scripts/bench_isolated.sh all          # 跑全部组合
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BF16="${BF16_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B}"
INT8="${INT8_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8}"
INT4="${INT4_DIR:-/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int4}"
QA="${QA_LIMIT:-8}"

BENCH="org.bytedeco.pytorch.demo.BackendThroughputBench"

run() {
  local backend="$1" fmt="$2" dir="$3"
  echo "───────── $backend / $fmt ─────────"
  "$ROOT/scripts/run_java.sh" \
      "-Dbench.backend=$backend" \
      "-Dbench.only=$fmt" \
      "$BENCH" "$BF16" "$INT8" "$INT4" "$QA" 2>&1 \
    | grep -E "tok/s|命中|ms/tok|失败|跳过|Exception|Error" \
    | grep -v "^\s*at "
  echo
}

if [[ "${1:-all}" == "all" ]]; then
  for b in native vllm sglang strata tensorfold; do
    for f in bf16 int8 int4; do
      run "$b" "$f" ""
    done
  done
else
  backend="$1"; fmt="${2:-bf16}"
  case "$fmt" in
    bf16) dir="$BF16" ;;
    int8) dir="$INT8" ;;
    int4) dir="$INT4" ;;
    *) echo "未知格式 $fmt" >&2; exit 1 ;;
  esac
  run "$backend" "$fmt" "$dir"
fi
