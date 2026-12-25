#!/usr/bin/env bash
# ★ macOS 统一验证运行器（落盘 + 实时输出） ★
#
# 强制要求：
#   1. 设备固定 MPS（macOS 上 Metal GPU 一直可用，不允许退回 CPU）；
#   2. 不在沙箱里跑（沙箱会屏蔽 Metal API，导致 at::hasMPS() == false）；
#   3. 日志落盘，避免管道缓冲丢尾部输出；用 script(1) 拿伪终端实时刷；
#   4. 需要 ollama 时，由本脚本在同一个 session 内拉起 ollama serve，
#      验证结束后再关掉 —— 因为每次 Shell 调用是独立 session，
#      跨调用后台起的进程会被清理掉。
#
# 用法：
#   bash scripts/run_mps_verify.sh VerifyQwenTextJit
#   bash scripts/run_mps_verify.sh VerifyQwenTextGgufOllama --with-ollama
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 1 ]]; then
  echo "用法: bash scripts/run_mps_verify.sh <类名> [--with-ollama] [额外参数...]"
  exit 1
fi

CLASS="$1"; shift

WITH_OLLAMA=0
EXTRA=()
for a in "$@"; do
  if [[ "$a" == "--with-ollama" ]]; then
    WITH_OLLAMA=1
  else
    EXTRA+=("$a")
  fi
done

MODEL="${QWEN_MODEL:-models/Qwen__Qwen2.5-0.5B-Instruct}"
LOG_DIR="${LOG_DIR:-target/verify-logs}"
mkdir -p "$LOG_DIR"
LOG="${LOG_DIR}/${CLASS}-$(date +%Y%m%d-%H%M%S).log"

CP="target/samples-compile:target/classes"
for j in target/dependency/*.jar; do CP="$CP:$j"; done

echo "════════════════════════════════════════════════════════════"
echo " 验证类 : ${CLASS}"
echo " 模型   : ${MODEL}"
echo " 设备   : mps（强制）"
echo " 日志   : ${LOG}"
echo "════════════════════════════════════════════════════════════"

OLLAMA_BIN="/Applications/Ollama.app/Contents/Resources/ollama"
OLLAMA_PID=""

cleanup() {
  if [[ -n "$OLLAMA_PID" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    echo "[清理] 关闭 ollama serve (pid=$OLLAMA_PID)"
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ "$WITH_OLLAMA" == "1" ]]; then
  export PATH="/Applications/Ollama.app/Contents/Resources:$PATH"
  export OLLAMA_HOST=127.0.0.1:11434
  if curl -s --max-time 3 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
    echo "[ollama] 服务已在运行，复用它"
  else
    echo "[ollama] 启动 serve ..."
    "$OLLAMA_BIN" serve > /tmp/ollama_serve.log 2>&1 &
    OLLAMA_PID=$!
    for i in $(seq 1 40); do
      if curl -s --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
        echo "[ollama] 服务就绪 (pid=$OLLAMA_PID, 等待 ${i} 秒)"
        break
      fi
      sleep 1
    done
    if ! curl -s --max-time 3 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
      echo "[ollama] 服务启动失败，日志:"
      tail -30 /tmp/ollama_serve.log
      exit 1
    fi
  fi
  curl -s --max-time 3 http://127.0.0.1:11434/api/version; echo
fi

# 用 script(1) 拿到伪终端 → Java 的 System.out 不再被块缓冲，
# 同时全量落盘，进程结束后尾部也不会丢。
script -q "$LOG" java \
  -cp "$CP" \
  "org.bytedeco.pytorch.samples.${CLASS}" \
  "$MODEL" --device mps ${EXTRA[@]+"${EXTRA[@]}"}

echo ""
echo "════════════════════════════════════════════════════════════"
echo " 日志已保存: ${LOG}"
echo "════════════════════════════════════════════════════════════"