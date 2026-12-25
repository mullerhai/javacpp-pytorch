#!/bin/bash
# Compile & run a standalone C++ prototype against the prebuilt libtorch.
#   usage: build_proto.sh <source.cpp> [output-binary]
set -euo pipefail
ROOT="/Users/muller/Documents/javacpp-mini-torch/pytorch"
PLATFORM="macosx-arm64"
CPP="$ROOT/cppbuild/$PLATFORM"

SRC="$1"
OUT="${2:-/tmp/proto_bin}"

clang++ -std=c++20 -O0 -g \
  -I"$CPP/include" \
  -I"$CPP/include/torch/csrc/api/include" \
  -I"$ROOT/src/main/resources/org/bytedeco/pytorch/include" \
  -I"$CPP/shim" \
  -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_API_INCLUDE_EXTENSION_H -DONNX_NAMESPACE=onnx_torch \
  -stdlib=libc++ \
  "$SRC" \
  -L"$CPP/lib" -ltorch -ltorch_cpu -lc10 -lz \
  -Wl,-rpath,"$CPP/lib" \
  -o "$OUT"

echo "built $OUT"
