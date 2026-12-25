#!/usr/bin/env bash
# 推荐模型 ONNX 导出 + Python 交叉验证 一键脚本
#
#   1. Java 侧: MultiFormatExportVerify 导出全部模型的 ONNX / manifest / 输入张量
#   2. Python 侧: verify_onnx_python.py 用 onnxruntime 加载并与 eager 基准逐元素比对
#
# 用法:
#   ./scripts/run_recommend_onnx_verify.sh [输出目录] [设备]
#   ./scripts/run_recommend_onnx_verify.sh /tmp/rec_onnx cpu
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTORCH_DIR="$ROOT/pytorch"

OUT_DIR="${1:-/tmp/rec_onnx}"
DEVICE="${2:-cpu}"
REPORT="${REPORT:-$OUT_DIR/python_verify_report.json}"

echo "=============================================================="
echo " 推荐模型 ONNX 导出 -> Python onnxruntime 交叉验证"
echo "=============================================================="
echo "  输出目录 = $OUT_DIR"
echo "  设备     = $DEVICE"
echo

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

# ---------- 1. Java 导出 ----------
echo ">>> [1/2] Java 导出 ONNX (全部 recommend/models 模型) ..."
cd "$PYTORCH_DIR"
mvn -o -q compile -Djavacpp.cppbuild.skip=true -DskipTests

CP="$PYTORCH_DIR/target/classes:$(cat "$PYTORCH_DIR/target/classpath.txt" 2>/dev/null || true)"
if [ ! -f "$PYTORCH_DIR/target/classpath.txt" ]; then
  mvn -o -q dependency:build-classpath -Dmdep.outputFile="$PYTORCH_DIR/target/classpath.txt"
  CP="$PYTORCH_DIR/target/classes:$(cat "$PYTORCH_DIR/target/classpath.txt")"
fi

java -cp "$CP" \
  -Donnx.device="$DEVICE" \
  org.bytedeco.pytorch.recommend.benchmarks.MultiFormatExportVerify \
  --out-dir "$OUT_DIR" \
  2>&1 | tee "$OUT_DIR/java_export.log"

echo
echo ">>> [2/2] Python onnxruntime 交叉验证 ..."
python3 "$PYTORCH_DIR/scripts/verify_onnx_python.py" \
  --model-dir "$OUT_DIR" \
  --report "$REPORT"

echo
echo "=============================================================="
echo " 完成。导出目录: $OUT_DIR"
echo " Java 日志  : $OUT_DIR/java_export.log"
echo " Python 报告: $REPORT"
echo "=============================================================="
