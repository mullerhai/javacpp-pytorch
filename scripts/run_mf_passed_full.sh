#!/bin/bash
# 135 个推荐模型 × 6 种格式 全量验证（MPS 设备，进程隔离）
# 用法: ./scripts/run_mf_passed_full.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-/tmp/mf_passed}"
LOG="${LOG:-/tmp/mf_passed.log}"

# classpath: target/classes + maven 依赖 + macosx-arm64 native jar
if [ ! -s /tmp/cp2.txt ]; then
  echo "[准备] 生成 classpath ..."
  mvn -o -q dependency:build-classpath -Dmdep.outputFile=/tmp/mvn_cp.txt || exit 1
  CP="target/classes"
  while IFS= read -r j; do CP="$CP:$j"; done < <(tr ':' '\n' < /tmp/mvn_cp.txt)
  for j in target/dependency/*-macosx-arm64.jar; do CP="$CP:$j"; done
  echo "$CP" > /tmp/cp2.txt
fi
CP="$(cat /tmp/cp2.txt)"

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
CP="target/pytorch-native-local.jar:$CP"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "[启动] $(date '+%H:%M:%S')  输出=$OUT_DIR  日志=$LOG"
# ★ 主进程堆限制为 2g ★
# 16GB 机器上，主进程(-Xmx8g) + 无限制的子进程会被 macOS jetsam 直接杀掉，
# 表现为「没有任何 Java 异常输出、进程凭空消失」，用户看到的宕机。
# ★ 用 os.setsid 完全脱离当前进程组 ★
# macOS 没有 setsid(1) 命令，改用 Python 的 os.setsid()。
# 效果：终端命令被中断（Ctrl-C / 会话被杀）不会连带把 java 进程组一起干掉，
# 表现为「跑到一半进程凭空消失」，非常容易被误判成「卡在某个格式上」。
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
  org.bytedeco.pytorch.recommend.benchmarks.RecommendPassedSixFormatVerify \
  --out-dir "$OUT_DIR" --isolate
