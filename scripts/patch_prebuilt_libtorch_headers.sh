#!/bin/bash
# Apply the JavaCPP header adaptations that cppbuild.sh normally performs on a
# freshly built PyTorch source tree, but against a PREBUILT libtorch include
# tree (e.g. libtorch 2.15.0 macosx-arm64 zip).
#
# Only public headers under torch/csrc/api/include (plus a couple of headers
# that are textually included) are touched. These edits are header-only:
# they add declarations JavaCPP needs, never change the layout of anything
# already compiled into libtorch_cpu.dylib.
#
# Usage:
#   scripts/patch_prebuilt_libtorch_headers.sh <include-root>
# where <include-root> contains torch/csrc/api/include/...
set -euo pipefail
ROOT="${1:?include root required}"
API="$ROOT/torch/csrc/api/include/torch"

if sed --version >/dev/null 2>&1; then
    sedinplace() { sed -i "$@"; }
else
    sedinplace() { sed -i '' "$@"; }
fi

# --- nn/options/pooling.h: ExpandingArrayDouble must be public --------------
pooling="$API/nn/options/pooling.h"
if [[ -f "$pooling" ]] && ! grep -q 'public: using ExpandingArrayDouble' "$pooling"; then
    sedinplace 's/using ExpandingArrayDouble/public: using ExpandingArrayDouble/g' "$pooling"
fi

# --- optim/optimizer.h: drop deleted copy-assign, add default ctor/assign ---
opt="$API/optim/optimizer.h"
if [[ -f "$opt" ]]; then
    if grep -q 'OptimizerParamGroup& operator=(const OptimizerParamGroup& param_group) =' "$opt"; then
        sedinplace '/OptimizerParamGroup& operator=(const OptimizerParamGroup& param_group) =/{N;d;}' "$opt"
    fi
    if ! grep -q 'OptimizerParamGroup() {}' "$opt"; then
        sedinplace '/OptimizerParamGroup& operator=(OptimizerParamGroup&& param_group)/i\
  OptimizerParamGroup() {}\
  OptimizerParamGroup& operator=(const OptimizerParamGroup& param_group) {\
      params_ = param_group.params();\
      if (param_group.has_options())\
          options_ = param_group.options().clone();\
      return *this;\
  }\
' "$opt"
    fi
fi

# --- data/datasets/chunk.h: ChunkDataReader needs BatchType/DataType --------
chunk="$API/data/datasets/chunk.h"
if [[ -f "$chunk" ]] && ! grep -q 'using BatchType = ChunkType;' "$chunk"; then
    sedinplace '/using ExampleType = ExampleType_;/a\
  using BatchType = ChunkType;\
  using DataType = ExampleType;\
' "$chunk"
fi

# --- jit/serialization/pickler.h: drop char(...) wrappers -------------------
pickler="$ROOT/torch/csrc/jit/serialization/pickler.h"
if [[ -f "$pickler" ]]; then
    sedinplace 's/char(\(.*\))/\1/g' "$pickler"
fi

# --- Module/AnyModule/Sequential/Embedding/state_dict shims -----------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -f "$SCRIPT_DIR/patch_module_headers.sh" ]]; then
    bash "$SCRIPT_DIR/patch_module_headers.sh" "$ROOT"
fi

echo "Patched prebuilt libtorch headers under $ROOT"
