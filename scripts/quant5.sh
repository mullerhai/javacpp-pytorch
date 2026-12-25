#!/bin/bash
# ================================================================
# 量化 safetensors × 五后端 真实对话推理评测（MPS）
#
# 排除 llamacpp（按用户要求先放一放）。
# 每个组合都从第 0 题重新跑，不跳过任何题。
# 实时输出到控制台 + 日志文件。
# ================================================================
set -u

PROJ=/Users/muller/Documents/javacpp-mini-torch/pytorch
LOGS=/Volumes/helen/tools/logs
CKPT=$LOGS/six_ckpt
mkdir -p "$LOGS" "$CKPT"

MODELS=(
  "/Volumes/helen/tools/gensafetensors_q8/Qwen__Qwen3-0.6B"
  "/Volumes/helen/tools/gensafetensors_q4/Qwen__Qwen3-0.6B"
)
BACKENDS=(native vllm sglang strata tensorfold)

QA=${QA:-110}
MAXNEW=${MAXNEW:-48}

cd "$PROJ"

for m in "${MODELS[@]}"; do
  base=$(basename "$m")
  qtag=$(echo "$m" | grep -o 'q[48]' | head -1)
  for b in "${BACKENDS[@]}"; do
    tag="${base}__${b}"
    ck="$CKPT/${tag}.tsv"
    log="$LOGS/quant_${qtag}_${base}_${b}.log"
    # ★ 每次都清断点，保证从第 0 题重跑 ★
    rm -f "$ck"
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "▶ 量化模型 $qtag | 后端 $b | $QA 题 | MPS"
    echo "  模型: $m"
    echo "  日志: $log"
    echo "════════════════════════════════════════════════════════════"
    ./scripts/run_java.sh org.bytedeco.pytorch.demo.SixBackendRealGen \
        --model "$m" --qa "$QA" --max-new "$MAXNEW" --only "$b" --device mps \
        2>&1 | tee -a "$log" | grep -E "^\[|RESULT|✓|✗|后端|═" | tail -40
  done
done

echo ""
echo "═══ 全部完成 ═══"
grep -h "RESULT" "$LOGS"/quant_*.log 2>/dev/null | tail -20
