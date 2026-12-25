#!/bin/bash
# 第三组：剩余 24 个模型（第一组之外）× 6 种格式 全量验证（MPS 设备，进程隔离）
# 用法: ./scripts/run_mf_remaining.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-/tmp/mf_rest}"
LOG="${LOG:-/tmp/mf_rest.log}"

# classpath: target/classes + target/native（native 库在 target/native 下）
# + maven 依赖 + macosx-arm64 平台 jar
if [ ! -s /tmp/cp2.txt ]; then
  echo "[准备] 生成 classpath ..."
  mvn -o -q dependency:build-classpath -Dmdep.outputFile=/tmp/mvn_cp2.txt || exit 1
  CP="target/classes"
  while IFS= read -r j; do CP="$CP:$j"; done < <(tr ':' '\n' < /tmp/mvn_cp2.txt)
  for j in target/dependency/*-macosx-arm64.jar; do CP="$CP:$j"; done
  echo "$CP" > /tmp/cp2.txt
fi

# ★ 本地构建的 native 库必须排在 classpath 最前面 ★
# ~/.javacpp/cache 里缓存的是旧版本 dylib（比如 11 月 5 日构建的），
# 缺少 ModuleForwardFunction_allocate 等新符号，
# 会报 UnsatisfiedLinkError: 'void ...ModuleForwardFunction.allocate()'。
# JavaCPP 解析 classpath 里的 jar/dir 时取第一个命中项，
# 所以把 target/native 打成 jar 放到最前面即可强制使用最新 native。
if [ ! -f target/pytorch-native-local.jar ] || [ target/native -nt target/pytorch-native-local.jar ]; then
  echo "[准备] 打包本地 native 库 ..."
  rm -f target/pytorch-native-local.jar
  (cd target/native && zip -q -r ../pytorch-native-local.jar .)
fi
CP="target/pytorch-native-local.jar:$(cat /tmp/cp2.txt)"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "[启动] $(date '+%H:%M:%S')  输出=$OUT_DIR  日志=$LOG"
# ★ 主进程堆限制 2g，子进程同样 2g ★
# 16GB 机器上主进程 + 无限制子进程会被 macOS jetsam 直接杀掉，
# 表现为「进程凭空消失」，极易被误判成卡死。
# ★ 用 os.setsid 完全脱离当前进程组 ★
# macOS 没有 setsid(1) 命令，改用 Python 的 os.setsid()。
exec python3 scripts/spawn_detached.py "$LOG" \
  java \
  -Xmx2g \
  -XX:+UseSerialGC \
  -Dmf.device=mps \
  -Dmf.isolate=true \
  -Dmf.child.xmx=2g \
  -Dmf.child.timeoutSec=300 \
  -Dmf.mps.limit=1500000000 \
  -Dorg.bytedeco.javacpp.pathsFirst=true \
  --enable-native-access=ALL-UNNAMED \
  -cp "$CP" \
  org.bytedeco.pytorch.recommend.benchmarks.RecommendRemainingSixFormatVerify \
  --out-dir "$OUT_DIR"
