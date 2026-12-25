#!/usr/bin/env bash
# Rebuild ONLY the JNI glue library (libjnitorch.dylib) for the current
# platform, reusing the already-generated src/gen/java/.../global/torch.java.
#
# Why not `mvn process-classes`?
#   The Maven javacpp plugin re-parses every libtorch header on every run
#   (~30+ min on this machine).  The parse output (src/gen/java) is already
#   up to date — only the *native* library is stale.  This script skips the
#   parse and goes straight to the C++ compile, which takes ~3-5 min.
#
# Usage:
#   bash scripts/build_native_only.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

_os=$(uname -s | tr '[:upper:]' '[:lower:]')
_arch=$(uname -m)
case "$_arch" in arm64|aarch64) _arch=arm64 ;; x86_64|amd64) _arch=amd64 ;; esac
case "$_os" in darwin) PLATFORM="macosx-$_arch" ;; linux) PLATFORM="linux-$_arch" ;; *)
  echo "Unsupported OS: $_os"; exit 1 ;;
esac
echo "platform=$PLATFORM"

OUT="target/native/org/bytedeco/pytorch/${PLATFORM}"
CFG="target/native/META-INF/native-image/${PLATFORM}"
mkdir -p "$OUT" "$CFG"

# ---- refresh the custom headers into target/classes (the parse step copies
#      src/main/resources/.../include/*.h there; the Builder reads them) ----
echo "== copying custom headers =="
mkdir -p target/classes/org/bytedeco/pytorch/include
cp -f src/main/resources/org/bytedeco/pytorch/include/*.h \
      target/classes/org/bytedeco/pytorch/include/ 2>/dev/null || true

INC_PATHS=(
  "cppbuild/${PLATFORM}/include/torch/csrc/api/include"
  "cppbuild/${PLATFORM}/include"
  "cppbuild/${PLATFORM}/shim"
  "target/classes/org/bytedeco/pytorch/include"
  "../openblas/cppbuild/${PLATFORM}/include"
  "../openblas/src/main/resources/org/bytedeco/openblas/include"
  "../openblas/target/classes/org/bytedeco/openblas/include"
  "../numpy/cppbuild/${PLATFORM}/include"
  "../cpython/cppbuild/${PLATFORM}/include"
)
LINK_PATHS=(
  "cppbuild/${PLATFORM}/lib"
  "../openblas/cppbuild/${PLATFORM}/lib"
  "../numpy/cppbuild/${PLATFORM}/lib"
  "../cpython/cppbuild/${PLATFORM}/lib"
  "/opt/homebrew/opt/openblas/lib"
  "/usr/local/opt/openblas/lib"
)
INC=$(IFS=:; echo "${INC_PATHS[*]}")
LINK=$(IFS=:; echo "${LINK_PATHS[*]}")

CP="target/classes"
for j in target/dependency/*.jar; do
  [[ -f "$j" ]] && CP="$CP:$j"
done

echo "== building jnitorch (this takes several minutes) =="
rm -f "$OUT/jnitorch.cpp" "$OUT/libjnitorch.dylib" "$OUT/libjnitorch.so"

# ★ 清掉 target/classes 里的旧副本 ★
#
# target/classes 下有一份 libjnitorch.dylib（javacpp plugin 早期拷进去的），
# 它的内容可能比 target/native 里的**旧**。
#
# 而 target/classes 在 classpath 里排在 target/native **前面** ——
# 于是运行时加载的是旧库，我们刚编译的修复全部不生效！
#
# 这个坑很隐蔽：编译明明成功了（"OK: built ..."），但行为还是旧的。
STALE="$ROOT/target/classes/org/bytedeco/pytorch/${PLATFORM}"
if [[ -d "$STALE" ]]; then
  echo "== removing stale native libs in target/classes =="
  rm -f "$STALE"/libjnitorch.dylib "$STALE"/libjnitorch.so "$STALE"/jnitorch.dll
fi

# ★ 编译内存 ★
#
# jnitorch.cpp 是一个 30 万行的单一编译单元，用 -O3 编译时 clang 的
# 峰值内存能到 8GB+。在 16GB 的机器上，如果同时还开着 IDE / 别的 JVM，
# 内核会把它 SIGKILL（表现为「编译到一半进程消失，没有 error 行」）。
#
# -O1 把峰值内存压到 2GB 以内，编译时间从 ~5 分钟变成 ~3 分钟。
# JNI 胶水层的性能不是瓶颈（真正的计算都在 libtorch 里），所以 -O1 足够。
OPT="${JNITORCH_OPT:--O1}"

java -Xmx4g -cp "$CP" org.bytedeco.javacpp.tools.Builder \
  -classpath "target/classes" \
  -d "$OUT" \
  -configdir "$CFG" \
  -Dplatform.includepath="$INC" \
  -Dplatform.linkpath="$LINK" \
  -Xcompiler "$OPT" \
  "org.bytedeco.pytorch.**"

JNI=""
for f in "$OUT"/libjnitorch.dylib "$OUT"/libjnitorch.so "$OUT"/jnitorch.dll; do
  if [[ -f "$f" ]]; then JNI="$f"; break; fi
done
if [[ -z "$JNI" ]]; then
  echo "ERROR: libjnitorch was not produced in $OUT"
  ls -la "$OUT"
  exit 1
fi
echo "OK: built $JNI"
ls -la "$JNI"

echo "== verifying trace_nn_module_for_java is linked =="
if nm "$JNI" 2>/dev/null | grep -q "trace_nn_module_for_java"; then
  echo "OK: trace_nn_module_for_java present"
else
  echo "WARNING: trace_nn_module_for_java NOT found in the built library"
fi
