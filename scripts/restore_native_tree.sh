#!/bin/bash
# ★ 恢复 pytorch 模块的 native 构建树（libtorch 2.15.0 + shim + 头文件补丁）
#
# 背景：
#   `mvn clean` 会触发 javacpp 插件的 `javacpp-cppbuild-clean` 目标，
#   它会 `bash cppbuild.sh clean pytorch` —— 把 cppbuild/macosx-arm64/pytorch
#   （已解压的 libtorch 头文件与库）整个删掉。之后必须重新解压 libtorch 并
#   重打补丁，否则 JNI 胶水层无法编译。
#
# 本脚本从本机已解压的 libtorch 恢复整棵树，并重放全部补丁，是幂等的。
#
# 用法：bash scripts/restore_native_tree.sh [libtorch 根目录]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PP="$REPO_ROOT/pytorch"
PLATFORM="macosx-arm64"
BASE="$PP/cppbuild/$PLATFORM"
SRC_LIBTORCH="${1:-/Users/muller/Downloads/libtorch}"

if [[ ! -d "$SRC_LIBTORCH/include" || ! -d "$SRC_LIBTORCH/lib" ]]; then
    echo "❌ 找不到 libtorch（include/lib）：$SRC_LIBTORCH"
    echo "   请传入 libtorch 解压根目录，或先解压 libtorch-macos-arm64-2.15.0.zip"
    exit 1
fi

echo "▶ 源 libtorch: $SRC_LIBTORCH"

# ── 1. 重建 cppbuild/<platform>/pytorch/torch/{include,lib,bin} ──────────────
mkdir -p "$BASE/pytorch/torch"
rm -rf "$BASE/pytorch/torch/include" "$BASE/pytorch/torch/lib" "$BASE/pytorch/torch/bin"
cp -R "$SRC_LIBTORCH/include" "$BASE/pytorch/torch/include"
cp -R "$SRC_LIBTORCH/lib"     "$BASE/pytorch/torch/lib"
mkdir -p "$BASE/pytorch/torch/bin"

# libtorch_python.dylib 只在 PyTorch wheel 里有（官方 zip 不带）。
# torch_rpc preset 需要它（RequestCallbackImpl 符号）。
if [[ ! -f "$BASE/pytorch/torch/lib/libtorch_python.dylib" ]]; then
    for CAND in "$SRC_LIBTORCH"/lib/libtorch_python.dylib \
                "$HOME"/miniconda3/lib/python3.*/site-packages/torch/lib/libtorch_python.dylib \
                "$HOME"/anaconda3/lib/python3.*/site-packages/torch/lib/libtorch_python.dylib \
                "$HOME"/Library/Python/3.*/lib/python/site-packages/torch/lib/libtorch_python.dylib
    do
        if [[ -f "$CAND" ]]; then
            cp "$CAND" "$BASE/pytorch/torch/lib/"
            echo "  ✓ libtorch_python.dylib ← $CAND"
            break
        fi
    done
fi

# ── 2. 重建平台级软链（javacpp 插件按 cppbuild/<platform>/{include,lib,bin} 找） ──
rm -f "$BASE/include" "$BASE/lib" "$BASE/bin"
ln -sfn pytorch/torch/include "$BASE/include"
ln -sfn pytorch/torch/lib     "$BASE/lib"
ln -sfn pytorch/torch/bin     "$BASE/bin"

# ── 2b. gloo 头文件 ────────────────────────────────────────────────────────
# libtorch 的 ProcessGroupGloo.hpp 会 #include <gloo/algorithm.h>，而官方
# libtorch 发行包不附带 gloo 头（它们在 pytorch 源码树的 third_party/gloo）。
# cppbuild.sh 在源码树构建时会做 `ln -sf ../../third_party/gloo/gloo
# torch/include`；用预编译 libtorch 时必须手动补上，否则 JNI 胶水层会因为
# "'gloo/algorithm.h' file not found" 编译失败。
GLOO_SRC="${2:-/Users/muller/Downloads/gloo}"
if [[ ! -e "$BASE/pytorch/torch/include/gloo" ]]; then
    if [[ -d "$GLOO_SRC/gloo" ]]; then
        ln -sfn "$GLOO_SRC/gloo" "$BASE/pytorch/torch/include/gloo"
        echo "  ✓ gloo headers ← $GLOO_SRC/gloo"
    else
        echo "  ⚠ 找不到 gloo 头文件（默认 $GLOO_SRC），"
        echo "    ProcessGroupGloo.hpp 将无法编译。"
    fi
fi

# ── 3. shim 头文件（libtorch 2.15 移除/改名的那三个） ──────────────────────
mkdir -p "$BASE/shim/c10/util" "$BASE/shim/ATen/ops"
cat > "$BASE/shim/c10/util/complex_utils.h" <<'EOF'
// Shim for libtorch >= 2.15: the complex helper utilities moved from
// c10/util/complex_utils.h to torch/headeronly/util/complex_utils.h.
#pragma once
#include <torch/headeronly/util/complex_utils.h>
EOF
cat > "$BASE/shim/ATen/ops/cholesky.h" <<'EOF'
// Shim: torch.cholesky() (the deprecated, non-linalg overload) was removed
// from libtorch >= 2.15; only ATen/ops/linalg_cholesky.h remains.
#pragma once
EOF
cat > "$BASE/shim/ATen/ops/qr.h" <<'EOF'
// Shim: torch.qr() (the deprecated, non-linalg overload) was removed from
// libtorch >= 2.15; only ATen/ops/linalg_qr.h remains.
#pragma once
EOF

# ── 4. 重放头文件补丁（幂等） ───────────────────────────────────────────────
# 4a. libtorch 2.15 兼容 shim + TensorIndex 默认构造 + DispatchKeyExtractor 位提取
bash "$PP/scripts/install_libtorch215_shims.sh"

# 4a2. 预编译 libtorch 头文件适配（chunk.h 的 BatchType/DataType、
#      optim/optimizer.h 的 OptimizerParamGroup 拷贝赋值、pooling.h 的
#      ExpandingArrayDouble 可见性、pickler.h 的 char(...) 包装）。
#      这些改动 cppbuild.sh 在源码树构建时才会打，这里必须重放，
#      否则 JNI 胶水层会因为 "no type named 'BatchType'" 编译失败。
bash "$PP/scripts/patch_prebuilt_libtorch_headers.sh" "$BASE/include"

# 4b. JavaCPP Module/AnyModule/Sequential/Embedding 头文件补丁
bash "$PP/scripts/patch_module_headers.sh" "$BASE/include"

# 4c. pytorch-javacpp-headers.patch（-N 跳过已应用的 hunk）
( cd "$BASE/include" \
  && patch -Np1 -N -r - < "$PP/pytorch-javacpp-headers.patch" || true )

# 清理补丁残留
find "$BASE/include" -name "*.orig" -delete
find "$BASE/include" -name "*.rej" -delete

echo "▶ 校验关键补丁："
CH="$BASE/include/torch/csrc/api/include/torch"
printf "   module.h ostream      : %s\n" \
  "$(grep -c 'operator<<(std::ostream& stream, const nn::Module' "$CH/nn/module.h")"
printf "   any_module InvokeFwd  : %s\n" \
  "$(grep -c 'InvokeForward' "$CH/nn/modules/container/any_module_holder.h")"
printf "   embedding from_pretrain: %s\n" \
  "$(grep -c 'JavaCPP from_pretrained adapters' "$CH/nn/modules/embedding.h")"
printf "   TensorIndex 默认构造   : %s\n" \
  "$(grep -c 'TensorIndex() : type_' "$BASE/include/ATen/TensorIndexing.h")"
printf "   DispatchKeyExtractor  : %s\n" \
  "$(grep -c 'dispatchArgIndicesReverseBits' "$BASE/include/ATen/core/dispatch/DispatchKeyExtractor.h")"
printf "   chunk.h BatchType     : %s\n" \
  "$(grep -c 'using BatchType = ChunkType;' "$CH/data/datasets/chunk.h")"
printf "   gloo headers          : %s\n" \
  "$([[ -e "$BASE/pytorch/torch/include/gloo/algorithm.h" ]] && echo ok || echo MISSING)"

echo "✅ native 树已恢复：$BASE"
