#!/bin/bash
# ★ 四模型 × 四格式导出驱动（纯 Java，无 Python）★
set -u
ROOT=/Users/muller/Documents/javacpp-mini-torch/pytorch
CP="$ROOT/target/classes:$ROOT/target/dependency/*"
MODELS_ROOT=/Volumes/helen/tools/models
LOGDIR=/Volumes/helen/tools/logs

export_all() {
  local M="$1"
  local FORMATS="${2:-safetensors,gguf,onnx,aoti}"
  local TAG=$(basename "$M")
  echo "=== [$TAG] 导出 formats=$FORMATS ==="
  java -Xmx1400m -XX:+UseSerialGC -cp "$CP" \
       org.bytedeco.pytorch.demo.LlmBigModelTranspile \
       --model "$M" \
       --formats "$FORMATS" \
       --st-out   /Volumes/helen/tools/gensafetensors/"$TAG" \
       --gguf-out /Volumes/helen/tools/gengguf/"$TAG" \
       --onnx-out /Volumes/helen/tools/genonnx/"$TAG" \
       --aoti-out /Volumes/helen/tools/genaoti/"$TAG" \
       --report   "$LOGDIR/export_${TAG}.md" \
       2>&1 | tee -a "$LOGDIR/export_${TAG}.log"
}
export_all "$@"
