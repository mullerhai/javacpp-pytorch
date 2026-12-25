#!/bin/bash
# =====================================================================
# 量化模型 · 五后端 · 110 题真实对话推理评测（MPS，实时日志）
#
# 用法: quant_eval.sh <int8|int4|int4g64> [qa] [maxNew]
# =====================================================================
set -u

MODEL_TAG="${1:-int8}"
QA="${2:-110}"
MAXNEW="${3:-64}"

MODELDIR="/Volumes/helen/tools/qmodels/Qwen__Qwen3-0.6B-${MODEL_TAG}"
LOGDIR="/Volumes/helen/tools/logs"
CKPT="/Volumes/helen/tools/logs/six_ckpt"
LOG="$LOGDIR/quant_${MODEL_TAG}_5backend.log"

mkdir -p "$LOGDIR" "$CKPT"

echo "=========================================================="
echo " 量化模型五后端评测  模型=$MODEL_TAG  题数=$QA  maxNew=$MAXNEW"
echo " 模型目录: $MODELDIR"
echo " 日志    : $LOG"
echo "=========================================================="

if [ ! -f "$MODELDIR/model.safetensors" ]; then
  echo "✗ 量化模型不存在: $MODELDIR/model.safetensors"
  exit 1
fi

# ★ 清空该模型的断点，保证从第 0 题重跑，不跳过 ★
rm -f "$CKPT/Qwen__Qwen3-0.6B-${MODEL_TAG}"__*.tsv

START=$(date +%s)
# ★ JVM 堆限制 ★
#   反量化在 CPU 侧做 float[] 副本，堆太大会把 16GB Mac 撑爆。
#   1.2GB 足够（最大的单个权重矩阵是 151936x1024 float = 622MB）。
#   用 JAVA_TOOL_OPTIONS 而不是命令行参数 —— run_java.sh 把 "$@" 直接
#   当作 main class + 参数，插 -Xmx 会被当成类名。
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:--Xmx1200m -XX:+UseSerialGC}"
./scripts/run_java.sh org.bytedeco.pytorch.demo.QuantFiveBackendEval \
  --model "$MODELDIR" \
  --qa "$QA" \
  --max-new "$MAXNEW" \
  --device mps \
  --label "$MODEL_TAG" \
  2>&1 | tee -a "$LOG"

END=$(date +%s)
echo ""
echo "=========================================================="
echo " 用时 $((END-START)) 秒"
echo "=========================================================="
grep "^RESULT" "$LOG" | tail -10
