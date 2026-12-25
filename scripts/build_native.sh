#!/usr/bin/env bash
# Build the native JNI glue library (libjnitorch.dylib) for macOS arm64
# against the prebuilt libtorch 2.15.0 in cppbuild/, and package it into
# target/native so that the maven build picks it up.
#
# This mirrors what the javacpp-maven-plugin's `build` goal does, but calls
# org.bytedeco.javacpp.tools.Builder directly so it can be run without the
# whole Maven reactor.
#
# Prerequisites:
#   - src/gen/java parsed and compiled into target/classes
#   - libtorch 2.15.0 unpacked in cppbuild/${PLATFORM}/pytorch/torch
#
# Usage: (from pytorch/ module root)
#   bash scripts/build_native.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

_os=$(uname -s | tr '[:upper:]' '[:lower:]')
_arch=$(uname -m)
case "$_arch" in arm64|aarch64) _arch=arm64 ;; x86_64|amd64) _arch=x86_64 ;; esac
case "$_os" in darwin) PLATFORM="macosx-$_arch" ;; linux) PLATFORM="linux-$_arch" ;; *)
  echo "Unsupported OS: $_os"; exit 1 ;;
esac
echo "platform=$PLATFORM"

# --- fix stale include symlink ---
INC_LINK="cppbuild/${PLATFORM}/include"
if [[ -L "$INC_LINK" ]]; then
  tgt=$(readlink "$INC_LINK" || true)
  if [[ "$tgt" != "pytorch/torch/include" && "$tgt" != */pytorch/torch/include ]]; then
    echo "Fixing stale include symlink $INC_LINK -> $tgt"
    rm -f "$INC_LINK"
    ln -sfn pytorch/torch/include "$INC_LINK"
  fi
elif [[ ! -e "$INC_LINK" && -d "cppbuild/${PLATFORM}/pytorch/torch/include" ]]; then
  ln -sfn pytorch/torch/include "$INC_LINK"
fi

# --- verify libtorch ---
CPU_LIB=""
for c in \
  "cppbuild/${PLATFORM}/lib/libtorch_cpu.dylib" \
  "cppbuild/${PLATFORM}/lib/libtorch_cpu.so" \
  "cppbuild/${PLATFORM}/pytorch/torch/lib/libtorch_cpu.dylib" \
  "cppbuild/${PLATFORM}/pytorch/torch/lib/libtorch_cpu.so"
do
  if [[ -f "$c" ]]; then CPU_LIB="$c"; break; fi
done
if [[ -z "$CPU_LIB" ]]; then
  echo "ERROR: libtorch_cpu not found under cppbuild/${PLATFORM}"
  exit 1
fi
echo "OK: $CPU_LIB"
if nm -gU "$CPU_LIB" 2>/dev/null | grep -q "RegisterMPS\|mps_" || \
   strings "$CPU_LIB" 2>/dev/null | grep -q "RegisterMPS"; then
  echo "OK: libtorch_cpu has MPS support"
else
  echo "WARNING: no MPS symbols found in libtorch_cpu"
fi

# --- ensure classes compiled ---
if [[ ! -f target/classes/org/bytedeco/pytorch/presets/torch.class ]]; then
  echo "Compiling Java classes..."
  mvn -q -DskipTests -Djavacpp.parser.skip=true -Djavacpp.compiler.skip=true compile
fi

# ---------------------------------------------------------------------------
# IMPORTANT: this script only emits JNI glue for the classes it names on the
# command line (global.torch).  Running it therefore produces a *partial*
# libjnitorch that is missing the whole org.bytedeco.pytorch.nn / jit /
# serialize / optim / data packages (thousands of symbols).  Overwriting the
# full library produced by the Maven javacpp plugin with that partial one
# makes every model fail with
#     UnsatisfiedLinkError: 'void org.bytedeco.pytorch.nn.Module.allocate(...)'
#
# So: only build here when the library is genuinely absent.  If a full library
# already exists, keep it and just refresh the custom headers.
# ---------------------------------------------------------------------------
FULL_LIB_EXISTS=0
for f in "$OUT"/libjnitorch.dylib "$OUT"/libjnitorch.so "$OUT"/jnitorch.dll; do
  if [[ -f "$f" ]]; then FULL_LIB_EXISTS=1; fi
done
if [[ "$FULL_LIB_EXISTS" == "1" ]]; then
  N_NN=$(nm -U "$OUT"/libjnitorch.dylib 2>/dev/null | grep -c "_Java_org_bytedeco_pytorch_nn_" || true)
  if [[ "${N_NN:-0}" -gt 100 ]]; then
    echo "OK: existing full libjnitorch found (${N_NN} nn package symbols) — keeping it."
    echo "    Run 'mvn -o process-classes -Djavacpp.cppbuild.skip=true' to rebuild the full library."
    echo "OK: $OUT/libjnitorch.dylib"
    file "$OUT"/libjnitorch.dylib 2>/dev/null || true
    exit 0
  fi
  echo "WARNING: existing libjnitorch looks partial (${N_NN:-0} nn package symbols) — rebuilding."
fi

OUT="target/native/org/bytedeco/pytorch/${PLATFORM}"
CFG="target/native/META-INF/native-image/${PLATFORM}"
mkdir -p "$OUT" "$CFG"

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

echo "Building jnitorch..."
rm -f "$OUT/jnitorch.cpp" "$OUT/libjnitorch.dylib" "$OUT/libjnitorch.so"

java -cp "$CP" org.bytedeco.javacpp.tools.Builder \
  -classpath "target/classes" \
  -d "$OUT" \
  -configdir "$CFG" \
  -copylibs \
  -copyresources \
  -Dplatform.includepath="$INC" \
  -Dplatform.linkpath="$LINK" \
  org.bytedeco.pytorch.global.torch

# --- locate built library ---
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
file "$JNI"
