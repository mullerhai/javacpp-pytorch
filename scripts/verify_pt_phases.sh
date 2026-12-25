#!/bin/bash
# PT / Pickle 格式的工业化验证调度脚本
#
# ★ 为什么分三个独立 JVM 阶段 ★
#   Apple Silicon 是统一内存（CPU 与 GPU 共享同一块物理内存）。
#   若在一个 JVM 里同时驻留：
#     · eager MPS 模型      ≈ 1.0 GB
#     · JIT 归档（回读）    ≈ 2.1 GB
#     · Python 子进程       ≈ 2.1 GB
#   峰值会超过物理内存，进程被系统 SIGKILL（表现为「日志无异常、直接消失」）。
#   拆成互不重叠的阶段后，每个阶段峰值只有一份模型数据。
#
# 用法：
#   bash scripts/verify_pt_phases.sh [模型目录] [设备]
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${1:-models/Qwen__Qwen2.5-0.5B-Instruct}"
DEVICE="${2:-mps}"
OUT="$MODEL/export/pt"
LOG_DIR="/tmp/pt_phases"
mkdir -p "$LOG_DIR"

CP="target/samples-compile:target/classes"
for j in target/dependency/*.jar; do CP="$CP:$j"; done

# JVM 堆上限：6GB 足够（native 内存不计入堆）
# ★ 关键：Apple Silicon 统一内存，CPU 堆 + GPU 显存 + native 内存共享同一块物理内存。
#   堆开太大反而会挤占 MPS 的空间，所以这里用「适中堆 + 流式解析」组合：
#   堆峰值只与单个最大张量相关（约 260MB），而不是整个模型（1GB+）。
JVM_OPTS="-Xmx6g -Xms512m"

run_phase() {
  local phase="$1"; shift
  local log="$LOG_DIR/$phase.log"
  echo ""
  echo "================================================================"
  echo " 阶段 [$phase] 开始  ($(date '+%H:%M:%S'))"
  echo "================================================================"
  # 实时回显
  stdbuf -oL -eL java $JVM_OPTS -cp "$CP" \
      org.bytedeco.pytorch.samples.VerifyQwenTextPt "$MODEL" \
      --device "$DEVICE" --phase "$phase" "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  if [ $rc -eq 0 ]; then
    echo ">>> 阶段 [$phase] 通过 ✅"
  else
    echo ">>> 阶段 [$phase] 失败 ❌ (退出码 $rc)，日志：$log"
  fi
  return $rc
}

FAILED=0
run_phase export        || FAILED=1
run_phase reload-jit    || FAILED=1
run_phase reload-pickle || FAILED=1

echo ""
echo "================================================================"
if [ $FAILED -eq 0 ]; then
  echo " 全部阶段通过 ✅   日志目录：$LOG_DIR"
else
  echo " 存在失败阶段 ❌   日志目录：$LOG_DIR"
fi
echo "================================================================"
exit $FAILED
