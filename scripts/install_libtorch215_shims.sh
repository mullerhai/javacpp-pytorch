#!/bin/bash
# Re-install the libtorch 2.15 compatibility shims into the include tree.
# The include tree is re-extracted whenever libtorch is unpacked, so this must
# be re-run after every re-extraction.
set -e
BASE="/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/cppbuild/macosx-arm64"
INC="$BASE/pytorch/torch/include"
for f in c10/util/complex_utils.h ATen/ops/qr.h ATen/ops/cholesky.h; do
    if [[ ! -f "$INC/$f" ]]; then
        cp "$BASE/shim/$f" "$INC/$f"
        echo "shim installed: $f"
    fi
done

# --- libtorch_python.dylib --------------------------------------------------
# The macOS libtorch 2.15.0 zip does NOT ship libtorch_python (it only exists
# in the PyTorch Python wheels), but the torch_rpc preset needs it: the
# RequestCallbackImpl symbols live there.
#
# A locally installed PyTorch has exactly that library, and — because it is
# the same 2.15.0 release — its libtorch_cpu/libc10/libtorch are byte
# identical to the ones in the zip (verified with md5). So copy
# libtorch_python.dylib from the local PyTorch installation when it is
# available. If nothing is found, the rpc target simply fails to link with
# "library 'torch_python' not found" and can be skipped.
#
# IMPORTANT: only take a candidate whose torch/libtorch_cpu.dylib is byte
# identical to the one in the zip. A different PyTorch release would bring
# an ABI-incompatible libtorch_python and break at load time.
LIBDIR="$BASE/pytorch/torch/lib"
if [[ ! -f "$LIBDIR/libtorch_python.dylib" ]]; then
    ZIP_CPU="$LIBDIR/libtorch_cpu.dylib"
    ZIP_MD5=""
    [[ -f "$ZIP_CPU" ]] && ZIP_MD5=$(md5 -q "$ZIP_CPU")
    # Collect every candidate torch/lib directory on this machine.
    CANDS=()
    for d in "$HOME"/miniconda3/lib/python3.*/site-packages/torch/lib \
             "$HOME"/miniconda3/envs/*/lib/python3.*/site-packages/torch/lib \
             "$HOME"/anaconda3/lib/python3.*/site-packages/torch/lib \
             "$HOME"/anaconda3/envs/*/lib/python3.*/site-packages/torch/lib \
             "$HOME"/.pyenv/versions/*/lib/python3.*/site-packages/torch/lib \
             "$HOME"/Library/Python/3.*/lib/python/site-packages/torch/lib
    do
        [[ -d "$d" ]] && CANDS+=("$d")
    done
    for CAND in "${CANDS[@]}"; do
        [[ -f "$CAND/libtorch_python.dylib" ]] || continue
        if [[ -n "$ZIP_MD5" && -f "$CAND/libtorch_cpu.dylib" ]]; then
            CAND_MD5=$(md5 -q "$CAND/libtorch_cpu.dylib")
            if [[ "$CAND_MD5" != "$ZIP_MD5" ]]; then
                echo "skipping $CAND (libtorch_cpu differs from the zip: $CAND_MD5 != $ZIP_MD5)"
                continue
            fi
        fi
        cp "$CAND/libtorch_python.dylib" "$LIBDIR/"
        echo "copied libtorch_python.dylib from $CAND"
        break
    done
fi

# --- ATen/TensorIndexing.h: TensorIndex needs a default constructor ---------
# JavaCPP emits a size-constructor for std::vector<T> peers:
#     new std::vector<at::indexing::TensorIndex>((size_t)arg0)
# which requires T to be default constructible. at::indexing::TensorIndex has
# no default constructor in libtorch 2.15, so the native build fails with:
#   error: no matching function for call to '__construct_at'
#   error: no matching constructor for initialization of 'at::indexing::TensorIndex'
# Adding an inline default constructor is header-only and does not change the
# layout of the struct, so it stays ABI compatible with libtorch_cpu.dylib.
TIDX="$INC/ATen/TensorIndexing.h"
if [[ -f "$TIDX" ]] && ! grep -q 'TensorIndex() : type_(TensorIndexType::None) {}' "$TIDX"; then
    python3 - "$TIDX" <<'PY'
import sys
p = sys.argv[1]
src = open(p).read()
anchor = "struct TORCH_API TensorIndex final {\n"
add = anchor + "  // Added by the JavaCPP preset: default constructor so that\n" \
      "  // std::vector<TensorIndex> can be sized by JavaCPP.\n" \
      "  TensorIndex() : type_(TensorIndexType::None) {}\n\n"
if "TensorIndex() : type_(TensorIndexType::None) {}" not in src:
    assert anchor in src, "anchor not found in " + p
    src = src.replace(anchor, add, 1)
    open(p, "w").write(src)
    print("patched TensorIndex default constructor")
PY
fi

# --- ATen/core/dispatch/DispatchKeyExtractor.h: bitset -> uint64_t ----------
# c10::DispatchKeyExtractor::dispatchArgIndicesReverse() returns
#     const c10::utils::bitset&   (i.e. const std::bitset<64>&)
# The JavaCPP preset maps that type onto a Java "long", so the generated JNI
# stub does:
#     jlong rval = ptr->dispatchArgIndicesReverse();
#     rarg = (jlong)rval;
# but std::bitset<64> has no implicit conversion to an integer, so the native
# build fails with:
#   error: no viable conversion from 'const c10::utils::bitset'
#   (aka 'const bitset<64>') to 'jlong' (aka 'long long')
#
# Adding an inline accessor that returns the raw bit pattern fixes this.
# It is a brand new inline member function, so it does not change the layout
# of DispatchKeyExtractor and stays ABI compatible with libtorch_cpu.dylib.
# The original accessor is skipped in the preset (torch.java).
DKE="$INC/ATen/core/dispatch/DispatchKeyExtractor.h"
if [[ -f "$DKE" ]] && ! grep -q 'dispatchArgIndicesReverseBits' "$DKE"; then
    python3 - "$DKE" <<'PY'
import sys
p = sys.argv[1]
src = open(p).read()
anchor = ("  const c10::utils::bitset& dispatchArgIndicesReverse() const {\n"
          "    return dispatch_arg_indices_reverse_;\n"
          "  }\n")
add = anchor + "\n" \
      "  // Added by the JavaCPP preset: return the raw bit pattern so that the\n" \
      "  // value can be mapped onto a Java long (std::bitset has no implicit\n" \
      "  // conversion to an integer type).\n" \
      "  uint64_t dispatchArgIndicesReverseBits() const {\n" \
      "    return dispatch_arg_indices_reverse_.to_ullong();\n" \
      "  }\n"
if "dispatchArgIndicesReverseBits" not in src:
    assert anchor in src, "anchor not found in " + p
    src = src.replace(anchor, add, 1)
    open(p, "w").write(src)
    print("patched DispatchKeyExtractor::dispatchArgIndicesReverseBits")
PY
fi
