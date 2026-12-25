#!/usr/bin/env bash
# Run a main class from the pytorch module with the native libs on the path.
#
#   ./scripts/run_java.sh org.bytedeco.pytorch.verify.LlmCrossValidation models/...
#
# The native libraries (libjnitorch.dylib and friends) live under
# target/native/org/bytedeco/pytorch/<platform>/ and are NOT copied into
# target/classes by a plain `mvn compile` — only `mvn install` unpacks them
# there. This script puts them on java.library.path so the module can be run
# straight from the build tree.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

JAVA_HOME="${JAVA_HOME:-$HOME/Library/Java/JavaVirtualMachines/openjdk-27.0.1.0.3/Contents/Home}"
JAVA="$JAVA_HOME/bin/java"
PLATFORM="macosx-arm64"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <main-class> [args...]" >&2
  exit 2
fi

CP="target/classes"

# ★ 官方 ONNX Runtime jar 必须排在 JavaCPP preset 之前 ★
#
# 两个 jar 都带 ai/onnxruntime.** 包：
#   - 官方 com.microsoft.onnxruntime 1.31.1：Microsoft 官方 Java API
#   - org.bytedeco:onnxruntime 1.28（javacpp preset）：同一套 API 的 JavaCPP 绑定
#
# 官方排在前面 → 运行时用官方实现（自带不含 oneDNN 的原生库）。
# 反过来的话，preset 的同名类会遮蔽官方类，表现为
#   NoClassDefFoundError: ai/onnxruntime/OnnxRuntime
# 或者（更糟）走进 preset 的 oneDNN 依赖链，在 macOS ARM64 上 JIT 崩溃：
#   bad err=11 in Xbyak::Error
#
# Maven 的依赖顺序由 pom.xml 里的声明次序决定，但 copy-dependencies
# 把它们平铺到 target/dependency/ 后就丢了顺序信息，这里显式补上。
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
  CP="$CP:$d"
done

# 样本类（samples/samples/*.java）编译到 target/samples-compile
if [[ -d target/samples-compile ]]; then
  CP="target/samples-compile:$CP"
fi

NATIVE_DIR="target/native/org/bytedeco/pytorch/$PLATFORM"
LIBPATH="$NATIVE_DIR"
if [[ -d "$ROOT/cppbuild/$PLATFORM/lib" ]]; then
  LIBPATH="$LIBPATH:$ROOT/cppbuild/$PLATFORM/lib"
fi

# openblas 的原生库（libjniopenblas_nolapack / libopenblas_nolapack.0 等）。
#
# DeviceSupport 的静态初始化会加载 org.bytedeco.openblas.global.openblas_nolapack，
# 它需要 libjniopenblas_nolapack.dylib + libopenblas_nolapack.0.dylib。
# 缺了就报
#   UnsatisfiedLinkError: Could not find jniopenblas_nolapack in class, module, and library paths.
for preset in openblas cpython numpy cuda opencv ffmpeg; do
  d="$ROOT/../$preset/target/native/org/bytedeco/$preset/$PLATFORM"
  if [[ -d "$d" ]]; then
    LIBPATH="$LIBPATH:$d"
  fi
  d2="$ROOT/../$preset/cppbuild/$PLATFORM/lib"
  if [[ -d "$d2" ]]; then
    LIBPATH="$LIBPATH:$d2"
  fi
done

# ONNX Runtime 及其父 preset（dnnl / openvino）的原生库。
#
# org.bytedeco.onnxruntime 的 Loader 在静态初始化阶段会加载
# libjnionnxruntime + libonnxruntime + libjnidnnl + libjniopenvino
# （后两个是 preset 的 @Properties(inherit=) 父 preset）。
# 少任何一个都会在第一次用 ONNX Runtime 时抛
#   "Could not initialize class org.bytedeco.onnxruntime.global.onnxruntime"
#   / "no jnidnnl in java.library.path"
#   / "no jniopenvino in java.library.path"
# —— 而且只在第一次访问时炸，看起来像「跑到一半突然失败」。
#
# openvino 的 libjniopenvino.dylib 依赖 @rpath/libopenvino_c.2621.dylib，
# 这些带版本号的库放在 runtime/lib/<arch>/Release/ 下，必须一起加进去，
# 否则 dlopen 会报 "Library not loaded: @rpath/libopenvino_c.2621.dylib"。
for preset in onnxruntime onnx dnnl opencl openvino; do
  d="target/native/org/bytedeco/$preset/$PLATFORM"
  if [[ -d "$d" ]]; then
    LIBPATH="$LIBPATH:$d"
  fi
done
for d in target/native/org/bytedeco/openvino/$PLATFORM/runtime/lib/*/Release; do
  [[ -d "$d" ]] && LIBPATH="$LIBPATH:$d"
done

# ★ MPS 内存策略 ★
#
# MPS 的缓存分配器（caching allocator）会把已释放的显存块留在进程内，
# 不还给系统。在 16GB 统一内存的 Mac mini M6 上：
#   Qwen2.5-VL 权重 7.75GB + 缓存块 + 系统自身占用 ≈ 超过物理内存
# → 进程被内核 SIGKILL（没有任何 Java 异常或栈信息）。
#
# PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0  → 空闲块立即归还，不做缓存
# PYTORCH_MPS_ALLOCATOR_POLICY=garbage_collection
#   → 显存压力时主动回收垃圾块（而非等 OOM）
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.0}"
export PYTORCH_MPS_ALLOCATOR_POLICY="${PYTORCH_MPS_ALLOCATOR_POLICY:-garbage_collection}"

# ★ 代理陷阱 ★
#
# IDE 的运行配置常把 https.proxyHost 设成 127.0.0.1:7890（Clash 之类）。
# 那个代理没在运行时，JVM 的所有 HTTP 请求都会得到
# "Connection refused (connect failed)" —— 而 curl 不读 JVM 的代理属性，
# 所以命令行一切正常、Java 侧全挂，非常容易误判成"镜像挂了"。
#
# 这里探测代理端口：通不过就清掉代理属性，让 JVM 直连。
if [[ -n "${http_proxyHost:-}" || -n "${HTTP_PROXY:-}" ]]; then
  :
fi
PROXY_PORT="$($JAVA -XshowSettings:properties -version 2>&1 \
  | awk -F'= *' '/https.proxyPort/{print $2; exit}')"
PROXY_HOST="$($JAVA -XshowSettings:properties -version 2>&1 \
  | awk -F'= *' '/https.proxyHost/{print $2; exit}')"
if [[ -n "$PROXY_PORT" ]]; then
  if ! nc -z -G 2 "$PROXY_HOST" "$PROXY_PORT" >/dev/null 2>&1; then
    echo "[run_java] 代理 $PROXY_HOST:$PROXY_PORT 不可用，改为直连" >&2
    JAVA_PROXY_OPTS=(-Dhttps.proxyHost= -Dhttps.proxyPort=
                     -Dhttp.proxyHost= -Dhttp.proxyPort=
                     -DsocksProxyHost= -DsocksProxyPort=)
  else
    JAVA_PROXY_OPTS=()
  fi
else
  JAVA_PROXY_OPTS=()
fi

# ★ 注意：set -u 下空数组展开 "${arr[@]}" 会报 "unbound variable"。
#   所以用 ${#arr[@]} 判断长度，只有非空才展开。
if [[ ${#JAVA_PROXY_OPTS[@]} -gt 0 ]]; then
  exec "$JAVA" \
    "${JAVA_PROXY_OPTS[@]}" \
    -Djava.library.path="$LIBPATH" \
    -Dorg.bytedeco.javacpp.pathsFirst=true \
    --enable-native-access=ALL-UNNAMED \
    -cp "$CP" "$@"
else
  exec "$JAVA" \
    -Djava.library.path="$LIBPATH" \
    -Dorg.bytedeco.javacpp.pathsFirst=true \
    --enable-native-access=ALL-UNNAMED \
    -cp "$CP" "$@"
fi
