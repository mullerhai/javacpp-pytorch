#!/usr/bin/env bash
# 全量 ONNX 压测（脱离当前会话，避免终端中断连带杀进程）
#
#   ./scripts/run_onnx_stress_detached.sh [输出目录]
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${1:-/tmp/mf_onnx_stress}"
LOG="${LOG:-$OUT_DIR/driver.log}"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

# 复用 run_java.sh 里的 classpath / native 路径组装逻辑：
# 简单起见直接调用 run_java.sh，但把它整体包进 setsid 里。
cat > /tmp/_onnx_stress_inner.sh <<EOF
#!/usr/bin/env bash
cd "$ROOT"
exec bash scripts/run_java.sh \\
  org.bytedeco.pytorch.recommend.benchmarks.MultiFormatExportVerify \\
  --out-dir "$OUT_DIR" --formats onnx --isolate
EOF
chmod +x /tmp/_onnx_stress_inner.sh

exec python3 scripts/spawn_detached.py "$LOG" bash /tmp/_onnx_stress_inner.sh
