#!/bin/bash
# 全量跑批守护脚本（断点续跑）。
#
# 背景：macOS 在内存压力下会杀掉编排器（jetsam），几百个组合的跑批
#      无法一次跑完。本脚本靠「_done.txt」断点续跑，反复重启编排器，
#      直到所有组合完成。
#
# 用法: ./scripts/run_mf_resume.sh <输出目录> <分组> [额外参数...]
set -u
cd "$(dirname "$0")/.."
OUT="$1"; shift
GROUP="$1"; shift
FORMATS="${FORMATS:-onnx,aot,safetensors,gguf,pt,pickle}"

mkdir -p "$OUT"
while true; do
  models=$(wc -l < "$OUT/_catalog.txt" 2>/dev/null | tr -d ' ' || echo 0)
  nfmt=$(echo "$FORMATS" | tr ',' '\n' | grep -c . )
  total=$((models * nfmt))
  done_n=$(wc -l < "$OUT/_done.txt" 2>/dev/null | tr -d ' ' || echo 0)
  if [ "$done_n" -ge "$total" ] && [ "$total" -gt 0 ]; then
    echo "=== 全部完成：${done_n}/${total} ==="
    break
  fi
  echo "=== 启动编排器（已完成 ${done_n}/${total}）==="
  java -Xmx256m -Dmf.device=mps -Dmf.out="$OUT" \
    --enable-native-access=ALL-UNNAMED \
    -cp "target/pytorch-native-local.jar:$(cat /tmp/cp2.txt)" \
    org.bytedeco.pytorch.recommend.benchmarks.RecommendAllSixFormatVerify \
    --out-dir "$OUT" --groups "$GROUP" --formats "$FORMATS" "$@"
  echo "=== 编排器退出码 $?（将被断点续跑）==="
  sleep 2
done
