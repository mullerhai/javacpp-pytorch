#!/bin/bash
# ★ 六后端 × 多模型 真实推理验证驱动脚本 ★
#
# 每个后端跑在**独立 JVM** 里 —— PyTorch 的张量内存是原生内存，
# 不在 -Xmx 里管。六个后端塞进一个 JVM 会把 RSS 撑到 6GB+ 被 OOM kill。
#
# 用法:
#   six_backend_run.sh <modelDir> <ggufFile> [qa] [maxNew]
set -u

MODEL_DIR="$1"
GGUF="$2"
QA="${3:-110}"
MAXNEW="${4:-48}"

ROOT=/Users/muller/Documents/javacpp-mini-torch/pytorch
CP="$ROOT/target/classes:$ROOT/target/dependency/*"
LOGDIR=/Volumes/helen/tools/logs
TAG=$(basename "$MODEL_DIR")

mkdir -p "$LOGDIR"

for B in native vllm sglang strata tensorfold llamacpp; do
  LOG="$LOGDIR/six_${TAG}_${B}.log"
  echo "=== [$TAG] backend=$B ==="
  # 每个后端单独 JVM；断点续跑由 SixBackendRealGen 内部处理
  java -Xmx1200m -cp "$CP" \
       org.bytedeco.pytorch.demo.SixBackendRealGen \
       --model "$MODEL_DIR" --qa "$QA" --max-new "$MAXNEW" \
       --gguf "$GGUF" --only "$B" >> "$LOG" 2>&1
  RC=$?
  LAST=$(grep -E "^RESULT " "$LOG" | tail -1)
  if [ -z "$LAST" ]; then
    echo "  ⚠ backend=$B 未产出 RESULT (rc=$RC)，检查 $LOG"
    # 断点续跑：被杀就再来一轮，最多 6 轮
    for TRY in 1 2 3 4 5 6; do
      if grep -qE "^RESULT " "$LOG"; then break; fi
      echo "  ↻ 断点续跑 ($TRY)"
      java -Xmx1200m -cp "$CP" \
           org.bytedeco.pytorch.demo.SixBackendRealGen \
           --model "$MODEL_DIR" --qa "$QA" --max-new "$MAXNEW" \
           --gguf "$GGUF" --only "$B" >> "$LOG" 2>&1
    done
    LAST=$(grep -E "^RESULT " "$LOG" | tail -1)
  fi
  echo "  $LAST"
done

echo "=== [$TAG] 六后端汇总 ==="
for B in native vllm sglang strata tensorfold llamacpp; do
  LOG="$LOGDIR/six_${TAG}_${B}.log"
  grep -E "^RESULT " "$LOG" | tail -1 | sed "s/^/  $B: /"
done
