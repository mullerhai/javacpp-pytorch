#!/bin/bash
# ★ 四格式 × N 模型 真实推理评测驱动 ★
#
# 每个 (格式, 模型) 组合跑在**独立 JVM** 里 —— 16GB 机器上
# 同一 JVM 里塞 eager 模型 + GGUF 反量化缓存必然 OOM。
#
# 用法:
#   format_matrix_run.sh <modelDir> <qa> <maxNew> [formats...]
#
# 例:
#   format_matrix_run.sh /Volumes/helen/tools/models/Qwen__Qwen3-0.6B 110 48
set -u

MODEL_DIR="$1"
QA="${2:-110}"
MAXNEW="${3:-48}"
shift 3 || true
FORMATS=("$@")
if [ ${#FORMATS[@]} -eq 0 ]; then
  FORMATS=(safetensors gguf onnx aoti)
fi

ROOT=/Users/muller/Documents/javacpp-mini-torch/pytorch
CP="$ROOT/target/classes:$ROOT/target/dependency/*"
LOGDIR=/Volumes/helen/tools/logs
TAG=$(basename "$MODEL_DIR")

case "$TAG" in
  Qwen__Qwen3-0.6B)              GEN=/Volumes/helen/tools ;;
  Qwen__Qwen2.5-0.5B-Instruct)   GEN=/Volumes/helen/tools ;;
  deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B) GEN=/Volumes/helen/tools ;;
  Qwen_Qwen2.5-VL-3B-Instruct)   GEN=/Volumes/helen/tools ;;
  *) GEN=/Volumes/helen/tools ;;
esac

mkdir -p "$LOGDIR"

for F in "${FORMATS[@]}"; do
  case "$F" in
    safetensors) ART="$GEN/gensafetensors/$TAG" ;;
    gguf)        ART="$GEN/gengguf/$TAG" ;;
    onnx)        ART="$GEN/genonnx/$TAG" ;;
    aoti)        ART="$GEN/genaoti/$TAG" ;;
    *) echo "跳过未知格式 $F"; continue ;;
  esac
  if [ ! -d "$ART" ]; then
    echo "=== [$TAG] format=$F ===  ✗ 产物目录不存在: $ART"
    continue
  fi
  LOG="$LOGDIR/fmt_${TAG}_${F}.log"
  echo "=== [$TAG] format=$F ===  → $LOG"
  # 断点续跑：结果追加到 tsv
  CKPT="$LOGDIR/fmt_ckpt/${TAG}__${F}.tsv"
  mkdir -p "$(dirname "$CKPT")"
  java -Xmx1400m -Dorg.bytedeco.javacpp.maxPhysicalBytes=12884901888 \
       -cp "$CP" org.bytedeco.pytorch.demo.FormatMatrixEvalWorker \
       "$F" "$MODEL_DIR" "$ART" "$QA" "$MAXNEW" >> "$LOG" 2>&1
  RC=$?
  LAST=$(grep -E "^RESULT " "$LOG" | tail -1)
  if [ -z "$LAST" ]; then
    echo "  ⚠ format=$F 未产出 RESULT (rc=$RC)"
    for TRY in 1 2 3; do
      if grep -qE "^RESULT " "$LOG"; then break; fi
      echo "  ↻ 断点续跑 ($TRY)"
      java -Xmx1400m -Dorg.bytedeco.javacpp.maxPhysicalBytes=12884901888 \
           -cp "$CP" org.bytedeco.pytorch.demo.FormatMatrixEvalWorker \
           "$F" "$MODEL_DIR" "$ART" "$QA" "$MAXNEW" >> "$LOG" 2>&1
    done
    LAST=$(grep -E "^RESULT " "$LOG" | tail -1)
  fi
  echo "  $LAST"
done
echo "=== [$TAG] 四格式完成 ==="
