#!/bin/bash
# This file is meant to be included by the parent cppbuild.sh script
if [[ -z "$PLATFORM" ]]; then
    pushd ..
    bash cppbuild.sh "$@" pytorch
    popd
    exit
fi

export BUILD_TEST=0
#export CUDAHOSTCC="clang"
#export CUDAHOSTCXX="clang++"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export CUDA_HOME="/usr/local/cuda"
export CUDNN_HOME="/usr/local/cuda"
export NCCL_ROOT="/usr/local/cuda"
export NCCL_ROOT_DIR="/usr/local/cuda"
export NCCL_INCLUDE_DIR="/usr/local/cuda/include"
export NCCL_LIB_DIR="/usr/local/cuda/lib64"
export NCCL_VERSION="2"
export MAX_JOBS=$MAKEJ
export USE_CUDA=0
export USE_CUDNN=0
export USE_NCCL=0
export USE_NUMPY=0
export USE_OPENMP=1
export USE_SYSTEM_NCCL=1
export USE_DISTRIBUTED=1
export USE_RPC=1
export USE_TENSORPIPE=1
# Optional distributed backends (auto-detect).
# Force off:  USE_MPI=0 USE_UCC=0 bash cppbuild.sh ...
# Force on:   USE_MPI=1 MPI_HOME=...  /  USE_UCC=1 UCC_HOME=...
# If unset, auto-enable when the dependency is found on the machine.
_MPI_USER_SET=${USE_MPI+x}
_UCC_USER_SET=${USE_UCC+x}
export USE_MPI="${USE_MPI:-0}"
export USE_UCC="${USE_UCC:-0}"
export USE_SYSTEM_UCC="${USE_SYSTEM_UCC:-0}"

# OpenMPI / MPICH → ProcessGroupMPI (c10d). Prefer Homebrew on macOS.
if [[ -z "${_MPI_USER_SET}" ]] || [[ "${USE_MPI}" == "1" ]]; then
    if [[ -z "${MPI_HOME:-}" ]]; then
        for d in /opt/homebrew/opt/open-mpi /usr/local/opt/open-mpi /usr/lib64/openmpi /usr; do
            if [[ -f "$d/include/mpi.h" ]] || [[ -f "$d/bin/mpicc" ]]; then
                export MPI_HOME="$d"
                break
            fi
        done
    fi
    if { [[ -n "${MPI_HOME:-}" && -f "${MPI_HOME}/include/mpi.h" ]]; } \
       || command -v mpicc >/dev/null 2>&1; then
        export USE_MPI=1
        # Ensure mpicc is visible to CMake FindMPI
        if [[ -n "${MPI_HOME:-}" && -d "${MPI_HOME}/bin" ]]; then
            export PATH="${MPI_HOME}/bin:${PATH}"
        fi
        echo "cppbuild: enabling USE_MPI=1 (MPI_HOME=${MPI_HOME:-system})"
    else
        export USE_MPI=0
    fi
fi

# UCC → ProcessGroupUCC. Needs a real UCC+UCX install (Linux). Headers-only under
# cppbuild/deps/install is enough for JavaCPP parse, NOT for linking libtorch.
if [[ -z "${_UCC_USER_SET}" ]] || [[ "${USE_UCC}" == "1" ]]; then
    if [[ -z "${UCC_HOME:-}" ]]; then
        for d in /opt/ucc /usr/local /usr \
                 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cppbuild/deps/install"; do
            if [[ -f "$d/include/ucc/api/ucc.h" ]] \
               && { [[ -e "$d/lib/libucc.dylib" ]] || [[ -e "$d/lib/libucc.so" ]]; }; then
                export UCC_HOME="$d"
                break
            fi
        done
    fi
    if [[ -n "${UCC_HOME:-}" && -f "${UCC_HOME}/include/ucc/api/ucc.h" ]] \
       && { [[ -e "${UCC_HOME}/lib/libucc.so" ]] || [[ -e "${UCC_HOME}/lib/libucc.dylib" ]]; }; then
        export USE_UCC=1
        export USE_SYSTEM_UCC=1
        echo "cppbuild: enabling USE_UCC=1 (UCC_HOME=${UCC_HOME})"
    else
        if [[ -n "${_UCC_USER_SET}" && "${USE_UCC}" == "1" ]]; then
            echo "cppbuild: WARNING USE_UCC=1 requested but libucc not found; forcing OFF"
        fi
        export USE_UCC=0
    fi
fi
unset _MPI_USER_SET _UCC_USER_SET

if [[ "$EXTENSION" == *gpu ]]; then
    export USE_CUDA=1
    export USE_CUDNN=1
    export USE_NCCL=1
    export USE_FAST_NVCC=0
    export CUDA_SEPARABLE_COMPILATION=OFF
    export TORCH_CUDA_ARCH_LIST="7.5;8.0;9.0;10.0;12.0"
fi

export PYTHON_BIN_PATH=$(which python3)
if [[ $PLATFORM == windows* ]]; then
    export PYTHON_BIN_PATH=$(which python.exe)
fi

PYTORCH_VERSION=2.16.0

export PYTORCH_BUILD_VERSION="$PYTORCH_VERSION"
export PYTORCH_BUILD_NUMBER=1

mkdir -p "$PLATFORM$EXTENSION"
cd "$PLATFORM$EXTENSION"
INSTALL_PATH=`pwd`

# Distributed needs libuv on Windows (on other platforms, it's included in tensorpipe)
if [[ $PLATFORM == windows* ]]; then
    if [[ ! -d libuv ]]; then
        mkdir libuv
        cd libuv
        download https://dist.libuv.org/dist/v1.39.0/libuv-v1.39.0.tar.gz libuv.tgz
        tar xfz libuv.tgz
        mkdir build
        cd build
        export CC="cl.exe"
        export CXX="cl.exe"
        cmake -G "Ninja" -DCMAKE_BUILD_TYPE=Release ../libuv-v1.39.0 -DBUILD_TESTING=OFF
        cmake --build . --config Release
        cmake --install . --config Release --prefix ../dist
        cd ../..
    fi
    export libuv_ROOT=${INSTALL_PATH}/libuv/dist
fi

if [[ ! -d pytorch ]]; then
    git clone https://github.com/pytorch/pytorch
fi
cd pytorch

# ★★★ 预构建 libtorch 快路径 ★★★
#
# cppbuild/<platform>/pytorch 里通常只有**已安装**的 torch/ 前缀
# （include/ + lib/ + bin/），没有 PyTorch **源码**（CMakeLists.txt / setup.py）。
# 这在两种情况下成立：
#   1. 源码目录被清理过（CI 缓存裁剪、磁盘回收）；
#   2. 构建产物来自别处的 libtorch 发行版（例如官方 wheel 解包）。
#
# 此时 `sedinplace ... CMakeLists.txt` 与 `setup.py build` 必然失败，
# 而 JavaCPP 真正需要的只有**已安装的头文件**（解析用）和 **libtorch 库**（链接用），
# 二者都已就位。
#
# 所以：探测源码树是否存在；不存在就跳过所有"改源码 + 编译 libtorch"的步骤，
# 直接进入"安装树"阶段（补 header patch、软链接、libomp）。
HAS_SRC_TREE=0
if [[ -f CMakeLists.txt && -f setup.py ]]; then
    HAS_SRC_TREE=1
fi
if [[ $HAS_SRC_TREE == 0 ]]; then
    echo "★ 未找到 PyTorch 源码树（缺少 CMakeLists.txt / setup.py）"
    if [[ -f torch/lib/libtorch.dylib || -f torch/lib/libtorch.so \
       || -f torch/lib/libtorch_cpu.dylib || -f torch/lib/libtorch_cpu.so ]]; then
        echo "  检测到已预构建的 libtorch 安装（torch/lib），跳过源码构建。"
        echo "  仅补齐 JavaCPP header patch 与链接软链。"
    else
        echo "  ✗ 且 torch/lib 下没有可用的 libtorch —— 无法继续。"
        echo "    请提供 PyTorch 源码树，或放置预构建的 libtorch 到 torch/。"
        exit 1
    fi
fi
# ★★★ 致命安全护栏 ★★★
#
# 本目录（cppbuild/<platform>/pytorch）**通常不是独立的 git 仓库** ——
# 它位于主仓库的工作树内，于是 `git reset --hard` 会作用到**主仓库**，
# 把开发者所有未提交的修改全部抹掉（曾经真的发生过）。
#
# 判定方式：检查 git 的 top-level 是不是当前目录。
#   * top-level == 当前目录 -> 独立仓库，git 命令安全。
#   * top-level != 当前目录 -> 危险（指向主仓库），必须禁用所有 git 写操作。
#
# 另：无源码树时（HAS_SRC_TREE=0）本就没有 git 仓库可言，全部跳过。
if [[ $HAS_SRC_TREE == 0 ]]; then
    echo "★ 无源码树，跳过全部 git 操作"
    git_reset_hard() { :; }
    git_checkout_tag() { :; }
    git_submodule_update() { :; }
    git_submodule_foreach() { :; }
    SKIP_GIT_FETCH=1
elif [[ ! -e .git ]] || [[ "$(git rev-parse --show-toplevel 2>/dev/null)" != "$(pwd -P)" ]]; then
    echo "★ 安全护栏：cppbuild/<platform>/pytorch 不是独立 git 仓库"
    echo "  （git top-level 指向主仓库），禁用 git reset/checkout，避免抹掉主仓库的未提交修改。"
    git_reset_hard() { :; }
    git_checkout_tag() { :; }
    git_submodule_update() { :; }
    git_submodule_foreach() { :; }
    SKIP_GIT_FETCH=1
fi
# Existing clones only have tags from the original clone date; after bumping
# PYTORCH_VERSION the tag is missing until we fetch. Always refresh tags/refs
# before checkout so re-runs after a version bump work without a clean rebuild.
# Skip fetch when network is unavailable (sandbox builds) - rely on existing refs.
if [[ -n "${SKIP_GIT_FETCH:-}" ]]; then
    echo "SKIP_GIT_FETCH set; skipping git fetch (assumes working tree is already on v${PYTORCH_VERSION})"
    # The source tree may have been extracted without a .git directory (tarball /
    # offline sandbox). All the git commands below are then no-ops that would
    # abort the script with exit 128, so guard them.
    if [[ ! -d .git ]]; then
        echo "No .git directory; skipping git reset/checkout/submodule operations"
        git_reset_hard() { :; }
        git_checkout_tag() { :; }
        git_submodule_update() { :; }
        git_submodule_foreach() { :; }
    elif [[ $HAS_SRC_TREE == 0 ]]; then
        echo "No source tree; skipping git reset/checkout/submodule operations"
        git_reset_hard() { :; }
        git_checkout_tag() { :; }
        git_submodule_update() { :; }
        git_submodule_foreach() { :; }
    else
        git_reset_hard() { git reset --hard; }
        git_checkout_tag() { git checkout "v${PYTORCH_VERSION}" || echo "Already on v${PYTORCH_VERSION}"; }
        git_submodule_update() { git submodule update --init --recursive || echo "Warning: submodule update failed; continuing"; }
        git_submodule_foreach() { git submodule foreach --recursive 'git reset --hard' || true; }
    fi
elif [[ $HAS_SRC_TREE == 0 ]]; then
    echo "No source tree; skipping git fetch/reset/checkout"
    git_reset_hard() { :; }
    git_checkout_tag() { :; }
    git_submodule_update() { :; }
    git_submodule_foreach() { :; }
else
    git fetch --tags --force origin "+refs/tags/v${PYTORCH_VERSION}:refs/tags/v${PYTORCH_VERSION}" || echo "Warning: git fetch failed (likely no network in sandbox); continuing with existing refs"
    git fetch origin || echo "Warning: git fetch origin failed; continuing with existing refs"
    git_reset_hard() { git reset --hard; }
    git_checkout_tag() { git checkout "v${PYTORCH_VERSION}" || echo "Already on v${PYTORCH_VERSION}"; }
    git_submodule_update() { git submodule update --init --recursive || echo "Warning: submodule update failed; continuing"; }
    git_submodule_foreach() { git submodule foreach --recursive 'git reset --hard' || true; }
fi
git_reset_hard
git_checkout_tag
git_submodule_update
git_submodule_foreach

# https://github.com/pytorch/pytorch/pull/158184
# https://github.com/pytorch/pytorch/pull/159869
# (Python 3.14 / dynamo fixes - not required for libtorch C++ API build on 2.13)
#patch -Np1 < ../../../pytorch.patch

# https://github.com/pytorch/pytorch/pull/164570
#patch -Np1 < ../../../pytorch-cuda.patch

# https://github.com/pytorch/pytorch/pull/189704
# macOS-only install_name_tool rpath fix; ignore if already applied / non-mac.
# 只在**源码树**存在时打补丁 —— 无源码时补丁目标文件根本不存在，
# `patch` 会进入交互式 "File to patch:" 提示并把补丁内容当成答案吃掉
# （这正是之前 "malformed patch" 的来源）。
if [[ $HAS_SRC_TREE == 1 && "$PLATFORM" == macosx* ]]; then
    patch -Np1 -N < ../../../pytorch-macosx.patch || true
fi

# JavaCPP Module / AnyModule / Sequential / Embedding header patches
# (ABI-safe forward_tensor* after clone_, captured-forward InvokeForward,
#  Sequential OrderedDict ctors, Embedding from_pretrained adapters).
# Applied on ALL platforms so linux/windows/macosx produce the same headers.
# -N ignores already-applied patches; script below is idempotent insurance.
if [[ $HAS_SRC_TREE == 1 && -f ../../../pytorch-javacpp-headers.patch ]]; then
    # -N: skip already-applied hunks; -r -: discard .rej; || true: first clean
    # apply is exit 0, re-apply after re-checkout of same tree may be exit 1.
    #
    # ★ 补丁的 hunk 头必须与 hunk 体行数一致，否则 patch 会以
    #   "malformed patch at line N" 中止并丢弃**整个**补丁。
    #   scripts/fix_patch_hunks.py 负责在打补丁前把头修正（幂等）。
    if [[ -f ../../../scripts/fix_patch_hunks.py ]]; then
        python3 ../../../scripts/fix_patch_hunks.py ../../../pytorch-javacpp-headers.patch || true
    fi
    patch -Np1 -N -r - < ../../../pytorch-javacpp-headers.patch || true
fi

CPYTHON_HOST_PATH="$INSTALL_PATH/../../../cpython/cppbuild/$PLATFORM/host/"
CPYTHON_PATH="$INSTALL_PATH/../../../cpython/cppbuild/$PLATFORM/"
OPENBLAS_PATH="$INSTALL_PATH/../../../openblas/cppbuild/$PLATFORM/"
NUMPY_PATH="$INSTALL_PATH/../../../numpy/cppbuild/$PLATFORM/"

if [[ -n "${BUILD_PATH:-}" ]]; then
    PREVIFS="$IFS"
    IFS="$BUILD_PATH_SEPARATOR"
    for P in $BUILD_PATH; do
        if [[ $(find "$P" -name Python.h) ]]; then
            if [[ "$(basename $P)" == "$PLATFORM_HOST" ]]; then
                CPYTHON_HOST_PATH="$P"
            fi
            if [[ "$(basename $P)" == "$PLATFORM" ]]; then
                CPYTHON_PATH="$P"
            fi
        elif [[ -f "$P/include/openblas_config.h" ]]; then
            OPENBLAS_PATH="$P"
        elif [[ -f "$P/python/numpy/_core/include/numpy/numpyconfig.h" ]]; then
            NUMPY_PATH="$P"
        fi
    done
    IFS="$PREVIFS"
fi

export OpenBLAS_HOME=$OPENBLAS_PATH

CPYTHON_HOST_PATH="${CPYTHON_HOST_PATH//\\//}"
CPYTHON_PATH="${CPYTHON_PATH//\\//}"
OPENBLAS_PATH="${OPENBLAS_PATH//\\//}"
NUMPY_PATH="${NUMPY_PATH//\\//}"

CPYTHON_PATH="$CPYTHON_HOST_PATH"
if [[ -f "$CPYTHON_PATH/include/python3.14/Python.h" ]]; then
    # setup.py won't pick up the right libgfortran.so without this
    export LD_LIBRARY_PATH="$OPENBLAS_PATH/lib/:$CPYTHON_PATH/lib/:$NUMPY_PATH/lib/"
    export PYTHON_BIN_PATH="$CPYTHON_PATH/bin/python3.14"
    export PYTHON_INCLUDE_PATH="$CPYTHON_PATH/include/python3.14/"
    export PYTHON_LIB_PATH="$CPYTHON_PATH/lib/python3.14/"
    export PYTHON_INSTALL_PATH="$INSTALL_PATH/lib/python3.14/site-packages/"
    export SSL_CERT_FILE="$CPYTHON_PATH/lib/python3.14/site-packages/pip/_vendor/certifi/cacert.pem"
    chmod +x "$PYTHON_BIN_PATH"
elif [[ -f "$CPYTHON_PATH/include/Python.h" ]]; then
    CPYTHON_PATH=$(cygpath $CPYTHON_PATH)
    OPENBLAS_PATH=$(cygpath $OPENBLAS_PATH)
    NUMPY_PATH=$(cygpath $NUMPY_PATH)
    export PATH="$OPENBLAS_PATH:$CPYTHON_PATH:$NUMPY_PATH:$PATH"
    export PYTHON_BIN_PATH="$CPYTHON_PATH/bin/python.exe"
    export PYTHON_INCLUDE_PATH="$CPYTHON_PATH/include/"
    export PYTHON_LIB_PATH="$CPYTHON_PATH/lib/"
    export PYTHON_INSTALL_PATH="$INSTALL_PATH/lib/site-packages/"
    export SSL_CERT_FILE="$CPYTHON_PATH/lib/pip/_vendor/certifi/cacert.pem"
fi
export PYTHONPATH="$PYTHON_INSTALL_PATH:$NUMPY_PATH/python/"
mkdir -p "$PYTHON_INSTALL_PATH"

# setuptools may be extracted from the cpython jar into a sibling directory
# with `.jar` suffix containing the actual files; ensure PYTHONPATH points
# at the directory holding setuptools/ so `import setuptools` works without
# re-running pip install (network is unavailable in sandbox builds). The
# cpython directory may live under either the user-level javacpp cache
# (~/.javacpp/cache) or a sandbox-redirected javacpp root (/tmp/.javacpp-root/cache);
# check both via the resolved CPYTHON_PATH itself.
for _py_lib_dir in "$PYTHON_LIB_PATH" "$PYTHON_LIB_PATH/site-packages"; do
    if [[ -d "$_py_lib_dir/setuptools" ]] && [[ ":$PYTHONPATH:" != *":$_py_lib_dir:"* ]]; then
        export PYTHONPATH="$_py_lib_dir:$PYTHONPATH"
        echo "Added $_py_lib_dir to PYTHONPATH for bundled setuptools"
    fi
done

export CFLAGS="-I$CPYTHON_PATH/include/ -I$PYTHON_LIB_PATH/include/python/"
export PYTHONNOUSERSITE=1
if [[ -n "${SKIP_PIP_INSTALL:-}" ]] || [[ -d "$PYTHON_LIB_PATH/setuptools" ]] || [[ -d "$PYTHON_LIB_PATH/site-packages/setuptools" ]]; then
    echo "setuptools already installed in $PYTHON_LIB_PATH; skipping pip install"
else
    $PYTHON_BIN_PATH -m pip install --target=$PYTHON_LIB_PATH setuptools==67.6.1 pyyaml==6.0.2 typing_extensions==4.8.0 packaging==25.0
fi

case $PLATFORM in
    linux-x86)
        export CC="gcc -m32"
        export CXX="g++ -m32"
        ;;
    linux-x86_64)
        # Prefer the system gcc (no conda sysroot) when available; otherwise
        # fall back to whatever gcc is first on PATH. Building under a conda
        # Python prefix can otherwise inject an incompatible sysroot into the
        # compile line and break standard headers like mathcalls.h.
        if [[ -x /usr/bin/gcc && -x /usr/bin/g++ ]]; then
            export CC="/usr/bin/gcc -m64"
            export CXX="/usr/bin/g++ -m64"
        else
            export CC="gcc -m64"
            export CXX="g++ -m64"
        fi
        ;;
    macosx-arm64)
        export CC="clang"
        export CXX="clang++"
        # export PATH=$(brew --prefix llvm@18)/bin:$PATH # Use brew LLVM instead of Xcode LLVM 14
        export USE_MKLDNN=OFF
        export USE_QNNPACK=OFF # not compatible with arm64 as of PyTorch 2.1.2
        export CMAKE_OSX_DEPLOYMENT_TARGET=11.00 # minimum needed for arm64 support
        ;;
    macosx-x86_64)
        export CC="clang"
        export CXX="clang++"
        export LDFLAGS="-undefined dynamic_lookup"
        export USE_MKLDNN=OFF
        sedinplace '/CHECK_FUNCTION_EXISTS(malloc_usable_size HAVE_MALLOC_USABLE_SIZE)/d' cmake/Dependencies.cmake aten/src/ATen/CMakeLists.txt
        sedinplace '/CHECK_FUNCTION_EXISTS(posix_fallocate HAVE_POSIX_FALLOCATE)/d' cmake/Dependencies.cmake aten/src/ATen/CMakeLists.txt
        # export PATH=$(brew --prefix llvm@18)/bin:$PATH # Use brew LLVM instead of Xcode LLVM 14
        ;;
    windows-x86_64)
        if which ccache.exe; then
            export CC="ccache.exe cl.exe"
            export CXX="ccache.exe cl.exe"
#            export CUDAHOSTCC="cl.exe"
#            export CUDAHOSTCXX="cl.exe"
        else
            export CC="cl.exe"
            export CXX="cl.exe"
        fi
        if [[ -n "${CUDA_PATH:-}" ]]; then
            export CUDACXX="$CUDA_PATH/bin/nvcc"
            export CUDA_HOME="$CUDA_PATH"
            export CUDNN_HOME="$CUDA_PATH"
        fi
        export USE_NCCL=0 # Not supported on Windows
        ;;
    *)
        echo "Error: Platform \"$PLATFORM\" is not supported"
        return 0
        ;;
esac

#sedinplace 's/,code=sm_.*)/,code=compute_60)/g' cmake/Modules_CUDA_fix/upstream/FindCUDA/select_compute_arch.cmake

# ★ 源码改写块只在**源码树存在**时执行。
#
# 下面每一条 sedinplace 都指向源码树里的文件（CMakeLists.txt / setup.py /
# aten/src/...）。无源码树时它们全部无意义，且 `sed -i` 在 BSD/GNU 两种
# 形式下都会因文件不存在而报错 —— 在 `set -e` 下直接终止整个构建，
# 于是明明 libtorch 已经预构建好，却报"打包失败"。
if [[ $HAS_SRC_TREE == 1 ]]; then
# work around issues with the build system
sedinplace '/Werror/d' CMakeLists.txt third_party/fbgemm/CMakeLists.txt third_party/fmt/CMakeLists.txt
sedinplace '/setuptools.command.bdist_wheel/d' setup.py
sedinplace 's/build_python=True/build_python=False/g' setup.py
sedinplace 's/    build_deps()/    build_deps(); sys.exit()/g' setup.py
sedinplace 's/AND NOT DEFINED ENV{CUDAHOSTCXX}//g' cmake/public/cuda.cmake
sedinplace 's/CMAKE_CUDA_FLAGS "/CMAKE_CUDA_FLAGS " --use-local-env /g' CMakeLists.txt
sedinplace 's/-Xcompiler  \/Zc:__cplusplus/-Xcompiler  \/Zc:__cplusplus -Xcompiler \/Zc:preprocessor/g' CMakeLists.txt

#sedinplace '/pycore_opcode.h/d' torch/csrc/dynamo/cpython_defs.c functorch/csrc/dim/dim*
sedinplace 's/using ExpandingArrayDouble/public: using ExpandingArrayDouble/g' ./torch/csrc/api/include/torch/nn/options/pooling.h

# allow setting the build directory and passing CUDA options
sedinplace "s/BUILD_DIR = .build./BUILD_DIR = os.environ['BUILD_DIR'] if 'BUILD_DIR' in os.environ else 'build'/g" tools/setup_helpers/env.py
sedinplace 's/var.startswith(("BUILD_", "USE_", "CMAKE_"))/var.startswith(("BUILD_", "USE_", "CMAKE_", "CUDA_"))/g' tools/setup_helpers/cmake.py

# allow resizing std::vector<at::indexing::TensorIndex> and std::vector<torch::optim::OptimizerParamGroup>
sedinplace 's/TensorIndex(c10::nullopt_t.*)/TensorIndex(c10::nullopt_t none = None)/g' aten/src/ATen/TensorIndexing.h
sedinplace 's/TensorIndex(std::nullopt_t.*)/TensorIndex(std::nullopt_t none = None)/g' aten/src/ATen/TensorIndexing.h
sedinplace '/OptimizerParamGroup& operator=(const OptimizerParamGroup& param_group) =/{N;d;}' torch/csrc/api/include/torch/optim/optimizer.h
sedinplace '/OptimizerParamGroup& operator=(OptimizerParamGroup&& param_group)/i\
  OptimizerParamGroup() {}\
  OptimizerParamGroup& operator=(const OptimizerParamGroup& param_group) {\
      params_ = param_group.params();\
      if (param_group.has_options())\
          options_ = param_group.options().clone();\
      return *this;\
  }\
' torch/csrc/api/include/torch/optim/optimizer.h

# add missing declarations
sedinplace '/using ExampleType = ExampleType_;/a\
  using BatchType = ChunkType;\
  using DataType = ExampleType;\
' torch/csrc/api/include/torch/data/datasets/chunk.h
# operator<< is already in pytorch-javacpp-headers.patch / patch_module_headers.sh;
# keep a guarded fallback for trees that only got partial sed fixes.
if ! grep -q 'operator<<(std::ostream& stream, const nn::Module& module)' torch/csrc/api/include/torch/nn/module.h; then
    sedinplace '/^};/a\
TORCH_API std::ostream& operator<<(std::ostream& stream, const nn::Module& module);\
' torch/csrc/api/include/torch/nn/module.h
fi

# Idempotent re-apply (script is the source of truth if patch is missing/stale).
# Safe on already-patched trees; needed when include is a symlink to external libtorch.
if [[ -x ../../../scripts/patch_module_headers.sh ]]; then
    bash ../../../scripts/patch_module_headers.sh .
elif [[ -f ../../../scripts/patch_module_headers.sh ]]; then
    bash ../../../scripts/patch_module_headers.sh .
fi
sedinplace 's/char(\(.*\))/\1/g' torch/csrc/jit/serialization/pickler.h

# some windows header defines a macro named "interface"
sedinplace 's/const std::string& interface)/const std::string\& interface_name)/g' torch/csrc/distributed/c10d/ProcessGroupGloo.hpp

# fix missing #include (Pytorch 2.4.0)
sedinplace 's/#include <stdexcept>/#include <stdexcept>\
#include <vector>\
#include <unordered_map>/'  torch/csrc/distributed/c10d/control_plane/Handlers.cpp

# Remove pytorch adaptations of FindOpenMP.cmake that.
# On Windows without iomp and with new versions of VS 2019, including -openmp:experimental and libomp, causes
# final binary to be linked to both libomp and vcomp and produce incorrect results.
# Wait for eventual upstream fix, or for cmake 2.30 that allows to choose between -openmp and -openmp:experimental
# and see if choosing experimental works. See Issue #1503.
# On Linux, pytorch FindOpenMP.cmake picks llvm libomp over libgomp. See Issue #1504.
# On MacOS CMake standard version works tooL
rm -f cmake/Modules/FindOpenMP.cmake
sedinplace 's/include(${CMAKE_CURRENT_LIST_DIR}\/Modules\/FindOpenMP.cmake)/find_package(OpenMP)/g' cmake/Dependencies.cmake

# delete broken CUDA kernels at least on Windows with CUDA 12.9
#rm -f aten/src/ATen/native/cuda/SegmentReduce.cu

fi # end of HAS_SRC_TREE source-mutation block

#USE_FBGEMM=0 USE_KINETO=0 USE_GLOO=0 USE_MKLDNN=0 \
#
# libtorch 的本体构建（setup.py build）耗时数小时。
# 当 libtorch 已经构建好（torch/lib/*.dylib 存在）且我们只想重编 JNI 胶水层时，
# 可以用 SKIP_TORCH_BUILD=1 跳过这一步 —— 大幅缩短迭代周期。
#
# 跳过前必须确认：torch/lib 下的库齐全，且 torch/include 存在。
if [[ $HAS_SRC_TREE == 0 ]]; then
    echo "无源码树，跳过 'setup.py build'（使用预构建的 libtorch）"
elif [[ -n "${SKIP_TORCH_BUILD:-}" ]]; then
    if [[ -f torch/lib/libtorch.dylib || -f torch/lib/libtorch.so ]] && [[ -d torch/include ]]; then
        echo "SKIP_TORCH_BUILD set; libtorch already built, skipping 'setup.py build'"
    else
        echo "SKIP_TORCH_BUILD set but libtorch is NOT built (torch/lib missing); building anyway"
        BLAS=OpenBLAS "$PYTHON_BIN_PATH" setup.py build
    fi
else
    BLAS=OpenBLAS "$PYTHON_BIN_PATH" setup.py build
fi

rm -Rf ../lib
if [[ ! -e torch/include/gloo ]]; then
    ln -sf ../../third_party/gloo/gloo torch/include
fi
# Always (re)point platform include/lib/bin at this build's torch install.
# A stale absolute symlink (e.g. /Users/.../Downloads/libtorch/include) breaks
# jnitorch_mpi / jnitorch rebuilds against the wrong headers.
rm -f ../include ../lib ../bin
ln -sfn pytorch/torch/include ../include
# Re-apply patches on the installed include tree (symlinked above).
if [[ -x ../../../scripts/patch_module_headers.sh ]]; then
    # resolve symlink target
    INC_REAL=$(cd ../include && pwd -P)
    bash ../../../scripts/patch_module_headers.sh "$INC_REAL"
fi
ln -sfn pytorch/torch/lib ../lib
ln -sfn pytorch/torch/bin ../bin

case $PLATFORM in
    macosx-arm64)
        # ★ libomp.dylib 是 libtorch_cpu 的运行时依赖（@loader_path/libomp.dylib）。
        #   之前这里无条件 `rm -f ../lib/libomp.dylib` 再从 brew 拷贝，但
        #   (a) homebrew 的 libomp keg 常常不存在（CI 容器、未 brew install），
        #       `brew ls libomp` 报错 → cp 拿不到文件；
        #   (b) 无条件 rm 会**先删掉** PyTorch 自带的 libomp.dylib，
        #       于是即便 cp 失败也已经把运行期依赖删干净了 ——
        #       表现为运行时 dlopen 报 "libomp.dylib not found"。
        #   现在：只在确实拿到源文件时才替换，否则保留原装的。
        _omp_src="$(brew ls libomp 2>/dev/null | grep 'libomp\.dylib$' | head -1 || true)"
        if [[ -n "$_omp_src" && -f "$_omp_src" ]]; then
            cp "$_omp_src" ../lib/
        elif [[ -f ../lib/libomp.dylib ]]; then
            echo "cppbuild: brew libomp 不可用，保留 PyTorch 自带的 ../lib/libomp.dylib"
        else
            echo "cppbuild: WARNING 未找到 libomp.dylib（brew libomp 未安装且 torch/lib 中也没有）"
        fi
        ;;
esac

# When USE_MPI=1, verify ProcessGroupMPI landed in libtorch_cpu so jnitorch_mpi can link.
if [[ "${USE_MPI}" == "1" ]]; then
    _CPU_LIB="../lib/libtorch_cpu.dylib"
    [[ -f "$_CPU_LIB" ]] || _CPU_LIB="../lib/libtorch_cpu.so"
    if [[ -f "$_CPU_LIB" ]] && nm -gU "$_CPU_LIB" 2>/dev/null | grep -q createProcessGroupMPI; then
        echo "cppbuild: libtorch_cpu exports createProcessGroupMPI (USE_MPI=1 OK)"
    else
        echo "cppbuild: WARNING USE_MPI=1 but createProcessGroupMPI not found in $_CPU_LIB"
    fi
fi

case $PLATFORM in
    macosx-arm64)
        # handled above (the libomp copy is done in the install-tree phase)
        ;;
    macosx-x86_64)
        # Disguise libomp as libiomp5 (they share the same codebase and have the same symbols)
        # This helps if user wants to link with MKL.
        # On linux, user linking with mkl would need to set
        # MKL_THREADING_LAYER=GNU
        cp "$(brew ls libomp 2>/dev/null | grep 'libomp\.dylib$' | head -1 || true)" ../lib/libiomp5.dylib 2>/dev/null || echo "cppbuild: WARNING brew libomp 不可用，跳过 libiomp5 伪装"
        if [[ -f ../lib/libiomp5.dylib ]]; then
            chmod +w ../lib/libiomp5.dylib
            install_name_tool -id @rpath/libiomp5.dylib ../lib/libiomp5.dylib
            codesign --force -s - ../lib/libiomp5.dylib
            old=$(otool -L ../lib/libtorch_cpu.dylib|grep libomp.dylib|awk '{print $1}')
            echo install_name_tool -change $old @rpath/libiomp5.dylib ../lib/libtorch_cpu.dylib
            install_name_tool -change $old @rpath/libiomp5.dylib ../lib/libtorch_cpu.dylib
            codesign --force -s - ../lib/libtorch_cpu.dylib
        fi
        ;;
    windows-*)
        cp ../libuv/dist/lib/Release/* ../lib
	;;
esac

cd ../..
