#!/usr/bin/env bash
# 依次把 Qwen2.5-0.5B-Instruct 导出成 bf16 / fp16 / fp32 三份 ONNX，
# 每份都用 ONNX Runtime 真实回读 + 推理，最后汇总谁成功谁失败。
#
#   ./scripts/run_qwen_onnx_dtypes.sh models/Qwen__Qwen2.5-0.5B-Instruct mps
#
# 三种精度<b>分别独立进程</b>跑 —— 同一个进程里同时驻留三个模型会把
# MPS 显存吃满导致 OOM。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${1:-models/Qwen__Qwen2.5-0.5B-Instruct}"
DEVICE="${2:-mps}"
OUT="${3:-$MODEL/export/onnx}"

mkdir -p "$OUT"
SUMMARY="$OUT/dtype_summary.txt"
: > "$SUMMARY"

run_one() {
  local dtype="$1"
  local tag="$2"
  local log="$OUT/log_${tag}.txt"
  echo "=============================================================="
  echo ">>> $dtype  ->  $OUT/qwen2_5_0_5b_${tag}.onnx"
  echo "=============================================================="
  ./scripts/run_java.sh \
      org.bytedeco.pytorch.samples.VerifyQwenTextOnnxDtypes \
      "$MODEL" --device "$DEVICE" --dtype "$dtype" --out "$OUT" \
      2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  local status="OK"
  [[ $rc -ne 0 ]] && status="FAIL(rc=$rc)"
  # 关键判定：ORT 有没有报类型绑定错误
  if grep -q "bound to different types" "$log"; then
    status="$status TYPE-MISMATCH"
  fi
  printf '%-10s %-30s %s\n' "$dtype" "$status" "$log" >> "$SUMMARY"
  echo
}

run_one bfloat16 bf16
run_one float16  fp16
run_one float32  fp32

echo "=============================================================="
echo "SUMMARY  ($SUMMARY)"
echo "=============================================================="
cat "$SUMMARY"

# 有任何一份失败就返回非 0，方便 CI 发现。
if grep -q "FAIL" "$SUMMARY"; then
  exit 1
fi
