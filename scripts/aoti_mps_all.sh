#!/bin/bash
# ★ 为每个模型导出 MPS 版 AOTI .pt2 包 ★
ROOT=/Users/muller/Documents/javacpp-mini-torch/pytorch
LOGDIR=/Volumes/helen/tools/logs
cd "$ROOT"
export TORCH_HOME="$ROOT/cppbuild/macosx-arm64/pytorch/torch"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_MPS_ALLOCATOR_POLICY=garbage_collection

declare -a NAMES=(
  "Qwen__Qwen2.5-0.5B-Instruct|Qwen__Qwen2_5_0_5B_Instruct_mps"
  "deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B|DeepSeek_R1_Distill_Qwen_1_5B_mps"
  "Qwen_Qwen2.5-VL-3B-Instruct|Qwen_Qwen2_5_VL_3B_Instruct_mps"
)
for spec in "${NAMES[@]}"; do
  tag="${spec%%|*}"; name="${spec##*|}"
  out="/Volumes/helen/tools/genaoti_mps/$tag"
  echo "=== AOTI MPS 导出: $tag ==="
  mkdir -p "$out"
  ./scripts/run_java.sh org.bytedeco.pytorch.demo.AotiMpsExport \
      "/Volumes/helen/tools/models/$tag" "$out" mps "$name" /tmp/aoti_export_cli \
      2>&1 | tee -a "$LOGDIR/aoti_export_$tag.log"
  echo "  → rc=$? pt2: $(ls -la $out/*.pt2 2>/dev/null | wc -l) 个"
done
echo "AOTI_EXPORTS_DONE"
