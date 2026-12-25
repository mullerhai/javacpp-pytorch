#!/usr/bin/env bash
# 运行 recommend 包的回归/benchmark 主类。
#
# 与 scripts/run_java.sh 的区别：本项目的 pytorch preset 本身不在
# target/dependency/ 里（它就是本项目），需要显式把 ~/.m2 下的
# pytorch-<ver>-macosx-arm64.jar 加进 classpath —— 原生库（libjnitorch.dylib
# 等）就打包在这个 jar 里，JavaCPP 的 Loader 会自动提取并加载。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

JAVA_HOME="${JAVA_HOME:-$HOME/Library/Java/JavaVirtualMachines/openjdk-27.0.1.0.3/Contents/Home}"
JAVA="$JAVA_HOME/bin/java"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <main-class> [args...]" >&2
  exit 2
fi

CP="target/classes"

# pytorch preset（含原生库）
for d in "$HOME"/.m2/repository/org/bytedeco/pytorch/*/pytorch-*-macosx-arm64.jar; do
  [[ -f "$d" ]] && CP="$CP:$d"
done

# ★ 官方 ONNX Runtime jar 必须排在 JavaCPP preset 之前 ★
#
# 两个 jar 都带 ai/onnxruntime.** 包：
#   - 官方 com.microsoft.onnxruntime 1.31.1：Microsoft 官方 Java API
#   - org.bytedeco:onnxruntime 1.28（javacpp preset）：同一套 API 的 JavaCPP 绑定
#
# 官方排在前面 → 运行时用官方实现（自带不含 oneDNN 的原生库）。
# 反过来的话，preset 的同名类会遮蔽官方类，表现为
#   NoClassDefFoundError: ai/onnxruntime/OnnxRuntime
# 或 "Could not initialize class ai.onnxruntime.OrtEnvironment"。
OFFICIAL_ORT_JAR=""
for d in target/dependency/onnxruntime-*.jar; do
  case "$d" in
    *onnxruntime-1.28*|*onnxruntime-1.28.0-1.5.14*) continue ;;
  esac
  [[ -f "$d" ]] && OFFICIAL_ORT_JAR="$d"
done
if [[ -n "$OFFICIAL_ORT_JAR" ]]; then
  CP="$CP:$OFFICIAL_ORT_JAR"
fi

for d in target/dependency/*.jar; do
  [[ "$d" == "$OFFICIAL_ORT_JAR" ]] && continue
  [[ -f "$d" ]] && CP="$CP:$d"
done

if [[ -d target/samples-compile ]]; then
  CP="target/samples-compile:$CP"
fi

# ONNX Runtime 及其父 preset（dnnl / openvino）的原生库。
# org.bytedeco.onnxruntime 的 Loader 在静态初始化阶段会加载
# libjnionnxruntime + libonnxruntime + libjnidnnl + libjniopenvino。
#
# openblas 的原生库（libjniopenblas_nolapack 等）也要在路径里 ——
# DeviceSupport 的静态初始化会加载 openblas_nolapack，缺了就报
#   UnsatisfiedLinkError: Could not find jniopenblas_nolapack
LIBPATH="target/native/org/bytedeco/pytorch/macosx-arm64"
for m in openblas cpython numpy cuda opencv ffmpeg; do
  d="../$m/target/native/org/bytedeco/$m/macosx-arm64"
  [[ -d "$d" ]] && LIBPATH="$LIBPATH:$d"
done
if [[ -d "../openblas/cppbuild/macosx-arm64/lib" ]]; then
  LIBPATH="$LIBPATH:../openblas/cppbuild/macosx-arm64/lib"
fi
if [[ -d "cppbuild/macosx-arm64/lib" ]]; then
  LIBPATH="$LIBPATH:cppbuild/macosx-arm64/lib"
fi

exec "$JAVA" \
  -Djava.library.path="$LIBPATH" \
  -Dorg.bytedeco.javacpp.pathsFirst=true \
  -Dorg.bytedeco.javacpp.cachedir="$HOME/.javacpp/cache" \
  --enable-native-access=ALL-UNNAMED \
  -cp "$CP" "$@"
