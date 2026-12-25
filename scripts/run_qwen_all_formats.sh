#!/usr/bin/env bash
# 依次导出并验证 Qwen2.5-0.5B-Instruct 的 5 种格式（ONNX / AOTI / PT / Pickle / JIT）。
#
# 每一种都会：
#   1. 从真实 checkpoint 导出到 export/<format>/
#   2. 跑 10 条中文对话（MPS + KV cache）
#   3. 把产物重新加载回来做数值比对
#
# 用法: bash scripts/run_qwen_all_formats.sh [max_new]
set -uo pipefail
cd "$(dirname "$0")/.."

MAX_NEW="${1:-16}"
MODEL="models/Qwen__Qwen2.5-0.5B-Instruct"

# format -> 验证类
declare -a JOBS=(
    "onnx:VerifyQwenTextOnnx"
    "aoti:VerifyQwenTextAoti"
    "pt:VerifyQwenTextPt"
    "pickle:VerifyQwenTextPickle"
    "jit:VerifyQwenTextJit"
)

overall=0
for job in "${JOBS[@]}"; do
    fmt="${job%%:*}"
    cls="${job##*:}"
    echo
    echo "########################################################################"
    echo "#  $fmt  ->  $cls"
    echo "########################################################################"
    bash scripts/run_java.sh "org.bytedeco.pytorch.samples.$cls" \
        "$MODEL" --device mps --max-new "$MAX_NEW" \
        2>&1 | grep -v "^frame #"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        echo ">>> $fmt FAILED (rc=$rc)"
        overall=1
    else
        echo ">>> $fmt OK"
    fi
done

echo
if [ "$overall" -eq 0 ]; then
    echo "===== 全部 5 种格式通过 ====="
else
    echo "===== 存在失败项 ====="
fi
exit "$overall"
