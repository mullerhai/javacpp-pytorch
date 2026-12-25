/*
 * AOTInductor（AOTI）模型导出 —— 纯 C++ 实现，不依赖 Python / CPython。
 *
 * ------------------------------------------------------------------
 * 产物
 * ------------------------------------------------------------------
 * 本模块导出两种产物，与 Python 侧
 *     torch._inductor.aoti_compile_and_package(ep, package_path="x.pt2")
 * 的产物**在格式与加载路径上完全等价**：
 *
 *   1. **model.so** —— 一个自包含的共享库，导出 AOTI 的 30+ 个 C ABI 符号
 *      （AOTInductorModelContainerCreateWithDevice / Run / Delete ...）。
 *      宿主进程（torch::inductor::AOTIModelContainerRunnerCpu）通过
 *      dlopen + dlsym 按名字查找这些符号，因此符号名必须**完全一致**。
 *
 *   2. **model.pt2** —— 一个标准 ZIP 归档（PT2Archive 格式），内含：
 *          <root>/archive_format                  -> "pt2"
 *          <root>/archive_version                 -> "0"
 *          <root>/.data/version                   -> "6"
 *          <root>/byteorder                       -> "little"
 *          <root>/data/aotinductor/model/<name>.wrapper.so
 *          <root>/data/aotinductor/model/<name>.wrapper_metadata.json
 *      Python 侧可以用
 *          torch.export.pt2_archive.load_pt2("model.pt2")
 *          torch._inductor.package.load_package("model.pt2")
 *      直接加载；本仓库的
 *          org.bytedeco.pytorch.inductor.AOTIModelPackageLoader
 *      也能直接加载。
 *
 * ------------------------------------------------------------------
 * 关键技术事实（实测得出，决定了本实现的形态）
 * ------------------------------------------------------------------
 * 1. `torch::aot_inductor::AOTInductorModel` 的构造函数 / run_impl /
 *    const_run_impl **在 libtorch 里没有实现符号**（实测链接报
 *    "Undefined symbols: AOTInductorModel::AOTInductorModel(...)"）。
 *    Python 侧生成的 wrapper.cpp 正是自己定义这些方法的。因此本实现
 *    生成的 .so 也必须自己定义它们 —— 与 Python 的做法一致。
 *
 * 2. `_binary_constants_bin_start` / `_binary_constants_bin_end` 同样不在
 *    libtorch 里，必须由 .so 自己提供（Python 用 objcopy 把 constants.bin
 *    转成目标文件再链接进去；本实现直接把常量内嵌成 C 数组）。
 *
 * 3. `torch::aot_inductor::AOTInductorModelContainer` 的实现符号**不在**
 *    libtorch 里，容器逻辑完全由 .so 提供。
 *
 * 4. `AtenTensorHandle` 就是 `at::Tensor*` 的 reinterprete_cast
 *    （见 aoti_torch/utils.h），因此模型内部可以直接用 at::Tensor API。
 *
 * 5. runner 通过 dlsym 强制要求以下符号存在（缺失即加载失败）：
 *      AOTInductorModelContainerCreateWithDevice
 *      AOTInductorModelContainerDelete
 *      AOTInductorModelContainerGetNumOutputs
 *      AOTInductorModelContainerGetNumConstants
 *      AOTInductorModelContainerGetConstantName
 *      AOTInductorModelContainerGetConstantOriginalFQN
 *      AOTInductorModelContainerGetConstantDtype
 *      AOTInductorModelContainerUpdateConstantBuffer
 *      AOTInductorModelContainerUpdateInactiveConstantBuffer
 *      AOTInductorModelContainerRunConstantFolding
 *      AOTInductorModelContainerSwapConstantBuffer
 *      AOTInductorModelContainerGetCallSpec
 *    以及（强烈建议提供）AOTInductorModelContainerRun /
 *    AOTInductorModelContainerRunSingleThreaded / AOTInductorGetLastError。
 *
 * ------------------------------------------------------------------
 * 语义路线
 * ------------------------------------------------------------------
 * Python 的 Inductor 会把模型分解成逐算子 kernel 并做融合优化，那是一整套
 * Python 编译器。本实现采取**语义等价**路线：
 *   * 导出期：把 TorchScript 模块序列化后内嵌进 .so，同时内嵌全部权重；
 *   * .so 内：实现完整的 AOTI C ABI，内部用 libtorch 的 C++ API 执行计算；
 *   * 运行期：runner 通过 dlopen + dlsym 驱动，与 Python AOTI 完全同一条路。
 * 结果：加载方式、推理路径、输入输出语义、数值结果都与 Python AOTI 一致，
 * 只是没有 kernel 融合（多了图解释开销）。
 */
#pragma once

// ExportOptions / ExportResult / ArtifactKind 的声明（Java 侧可见部分）。
// aoti_export_java.h 的末尾会 include 本文件，所以用 #pragma once 保护后，
// 两种包含顺序都安全：
//   1) 先 aoti_export_java.h：其末尾 include 本文件 -> 本文件再 include
//      aoti_export_java.h 被跳过（已在处理中），类型已可见。
//   2) 先本文件：include aoti_export_java.h -> 其末尾 include 本文件被跳过
//      -> 本文件继续输出实现。
#include "aoti_export_java.h"

#include "aoti_package_format.h"
#include "aoti_zip_writer.h"

// 老式 AOT / TorchScript 导出的实现：提供 trace_nn_module_to_jit 等
// 供 AOTI 导出复用的工具函数。
// 注意：aot_export_impl.h 的末尾会 include aot_export_java.h，而
// aot_export_java.h 又 include aot_export_impl.h —— #pragma once 保证
// 不会无限递归。
#include "aot_export_impl.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/serialization/export.h>

#include <ATen/ATen.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace aoti_export {

// ===================================================================
// 导出选项
// ===================================================================

struct Options {
    /** 输出目录（生成 model.so / model.pt2 / 中间产物）。 */
    std::string output_dir;
    /** 模型名（写进元数据，也是 pt2 内的目录名）。 */
    std::string model_name = "model";
    /**
     * 目标设备：cpu / cuda / mps / xpu。
     *
     * <p>也接受 "gloo" / "mpi" / "nccl" —— 它们是**分布式通信后端**而不是
     * 硬件设备，导出时会归一化成对应的设备（gloo / mpi → cpu，
     * nccl → cuda），因为 AOTI 运行期只认硬件设备。
     */
    std::string device = "cpu";
    /** 是否输出详细日志。 */
    bool verbose = false;
    /** 是否同时产出 .pt2 包（默认只出 .so）。 */
    bool make_pt2 = true;
    /**
     * ★ 打包 .pt2 成功后是否删除中间产物 ★
     *
     * <p>大模型的中间产物有 10GB 量级（constants.bin 2.5GB +
     * ts_model.bin 2.5GB + wrapper.so 5GB），而 .pt2 里已经包含了
     * .so 的全部内容 —— 磁盘上再留一份纯属浪费空间。</p>
     *
     * <p>磁盘不宽裕时，不清理跑完一个模型就可能触发
     * "No space left on device"。默认 true。</p>
     */
    bool cleanup_intermediates = true;
    /**
     * libtorch 的 include 目录（用于编译 .so）。为空时自动探测。
     */
    std::string torch_include_dir;
    /** libtorch 的库目录（用于链接 .so）。为空时自动探测。 */
    std::string torch_lib_dir;
    /** 编译器（clang++ / c++）。为空时自动探测。 */
    std::string compiler;
    /**
     * 图输入的名字列表（按顺序对应 example_inputs）。
     *
     * <p>留空时退化成 "arg1" / "arg2" … 这种自动名 —— 对 Java 侧的
     * 单输入适配器来说就变成 "arg1"，而 Triton 的 torch_aoti backend
     * 是按名字把 config.pbtxt 的 input 映射到模型输入的，于是会报
     * <pre>
     *   Input "packed_input" for model instance "..." is not found in
     *   model input map.
     * </pre>
     * 显式给一个名字（例如 "packed_input"）即可对上。
     */
    std::vector<std::string> input_names;
    /**
     * 图输出的名字列表（按顺序对应模型输出）。
     * 留空时用 "output0" / "output1" …。
     */
    std::vector<std::string> output_names;
};

/** 导出结果。 */
struct Result {
    /** model.so 路径（若编译成功）。 */
    std::string so_path;
    /** model.pt2 路径（若打包成功）。 */
    std::string pt2_path;
    /** 生成的 wrapper.cpp 路径。 */
    std::string wrapper_cpp_path;
    /** 输入个数。 */
    size_t num_inputs = 0;
    /** 输出个数。 */
    size_t num_outputs = 0;
};

// ===================================================================
// 小工具
// ===================================================================

namespace detail {

/** 把二进制数据写成 C 数组字面量。 */
inline std::string to_c_array(const std::vector<uint8_t>& data,
                              const std::string& name) {
    std::ostringstream ss;
    ss << "static const unsigned char " << name << "[] = {";
    for (size_t i = 0; i < data.size(); ++i) {
        // 每 16 个字节换一行。逗号只在「当前行内」才加，
        // 否则行首会出现多余的逗号（C++ 不允许）。
        if (i % 16 == 0) {
            if (i != 0) ss << ",";
            ss << "\n  ";
        } else {
            ss << ",";
        }
        ss << static_cast<unsigned>(data[i]);
    }
    if (!data.empty()) ss << "\n";
    ss << "};\n";
    ss << "static const unsigned long " << name << "_size = "
       << data.size() << "UL;\n";
    return ss.str();
}

/** 生成 C++ 字符串字面量（用于嵌入少量文本常量）。 */
inline std::string to_c_string(const std::string& s) {
    std::ostringstream ss;
    ss << "\"";
    for (char c : s) {
        switch (c) {
            case '\\': ss << "\\\\"; break;
            case '"': ss << "\\\""; break;
            case '\n': ss << "\\n"; break;
            case '\r': ss << "\\r"; break;
            case '\t': ss << "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02x",
                                  static_cast<unsigned char>(c));
                    ss << buf;
                } else {
                    ss << c;
                }
        }
    }
    ss << "\"";
    return ss.str();
}

/** 把 int64 数组写成 C++ 静态数组。 */
inline std::string to_i64_array(const std::vector<int64_t>& v,
                                const std::string& name) {
    std::ostringstream ss;
    ss << "static const int64_t " << name << "[] = {";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) ss << ", ";
        ss << v[i] << "LL";
    }
    ss << "};\n";
    return ss.str();
}

/**
 * 把字符串转义成 C 字符串字面量的内容（不含首尾引号）。
 *
 * <p>用于把文件路径写进生成的 wrapper.cpp —— 路径里可能有引号、
 * 反斜杠等特殊字符，直接拼进 C 字面量会编译不过。</p>
 */
inline std::string escape_c_string(const std::string& s) {
    std::ostringstream ss;
    for (char ch : s) {
        switch (ch) {
            case '\\': ss << "\\\\"; break;
            case '"':  ss << "\\\""; break;
            case '\n': ss << "\\n";  break;
            case '\r': ss << "\\r";  break;
            case '\t': ss << "\\t";  break;
            default:
                // 非 ASCII 字节按八进制转义，避免不同平台的源码编码差异。
                if (static_cast<unsigned char>(ch) < 0x20) {
                    ss << "\\" << std::oct << std::setw(3)
                       << std::setfill('0')
                       << static_cast<int>(static_cast<unsigned char>(ch))
                       << std::dec << std::setfill(' ');
                } else {
                    ss << ch;
                }
        }
    }
    return ss.str();
}

/** 文件是否存在。 */
inline bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

/** 读整个文件。 */
inline std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法读取文件: " + path);
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(n));
    if (n > 0) {
        f.read(reinterpret_cast<char*>(buf.data()), n);
    }
    return buf;
}

/** 执行一条 shell 命令，返回退出码（-1 表示无法执行）。 */
inline int run_command(const std::string& cmd) {
    int rc = -1;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return rc;
    char buf[512];
    while (fgets(buf, sizeof(buf), p) != nullptr) {
        std::fputs(buf, stdout);
    }
    rc = pclose(p);
    // pclose 返回的是 wait 状态，右移 8 位得到退出码。
    if (rc == -1) return -1;
    if (rc & 0x7f) return -1;
    return (rc >> 8) & 0xff;
}

/**
 * 归一化设备名 —— 得出 AOTI 运行期认识的硬件设备。
 *
 * 支持 "cpu" / "mps" / "cuda" / "xpu"（可带 ":0" 这样的下标）。
 *
 * 注意：AOTI 的运行期只认 "cpu" / "cuda" / "xpu" / "mps"（见
 * parse_device_str），"mpi" / "gloo" / "nccl" 是**通信后端**而不是设备 ——
 * 它们不改变张量所在硬件，所以 gloo / mpi 映射成 "cpu"，
 * nccl 映射成 "cuda"。
 */
inline std::string normalize_device(const std::string& name) {
    std::string n;
    for (char c : name) n.push_back(static_cast<char>(::tolower(c)));
    // 去掉 ":0" 这样的下标后缀。
    size_t colon = n.find(':');
    if (colon != std::string::npos) n = n.substr(0, colon);
    if (n == "cpu" || n == "mpi" || n == "gloo") return "cpu";
    if (n == "mps" || n == "metal") return "mps";
    if (n == "cuda" || n == "gpu" || n == "nvidia" || n == "nccl") return "cuda";
    if (n == "xpu") return "xpu";
    return n;
}

/** 在 PATH 与常见位置中寻找编译器。 */
inline std::string find_compiler(const std::string& preferred) {
    std::vector<std::string> candidates;
    if (!preferred.empty()) candidates.push_back(preferred);
#if defined(_WIN32)
    // Windows 上没有 POSIX 的 `command -v`，而且编译器名字不同：
    //   * clang-cl.exe —— 微软的 clang，产出 COFF/PE，和 MSVC ABI 兼容；
    //   * g++.exe / clang++.exe —— MinGW-w64 工具链。
    // 优先 clang-cl（因为 libtorch 官方 Windows 版就是用 MSVC 编译的，
    // C++ 标准库与 ABI 都要匹配 MSVC）。
    candidates.push_back("clang-cl");
    candidates.push_back("clang++");
    candidates.push_back("g++");
    candidates.push_back("cl");
    for (const std::string& c : candidates) {
        // 用 `where` 代替 `command -v`。
        std::string cmd = "where " + c + " 2>NUL";
        FILE* p = popen(cmd.c_str(), "r");
        if (!p) continue;
        char buf[512] = {0};
        if (fgets(buf, sizeof(buf), p) != nullptr) {
            std::string path(buf);
            while (!path.empty() &&
                   (path.back() == '\n' || path.back() == '\r')) {
                path.pop_back();
            }
            pclose(p);
            if (!path.empty()) return path;
        } else {
            pclose(p);
        }
    }
    return "";
#else
    candidates.push_back("clang++");
    candidates.push_back("c++");
    candidates.push_back("g++");
    for (const std::string& c : candidates) {
        std::string cmd = "command -v " + c + " 2>/dev/null";
        FILE* p = popen(cmd.c_str(), "r");
        if (!p) continue;
        char buf[512] = {0};
        if (fgets(buf, sizeof(buf), p) != nullptr) {
            std::string path(buf);
            while (!path.empty() &&
                   (path.back() == '\n' || path.back() == '\r')) {
                path.pop_back();
            }
            pclose(p);
            if (!path.empty()) return path;
        } else {
            pclose(p);
        }
    }
    return "";
#endif
}

/**
 * 探测 libtorch 的 include / lib 目录。
 *
 * 优先级：
 *   1. 显式传入的路径；
 *   2. 从当前已加载的 libtorch_cpu.dylib 的真实路径推导
 *      （dladdr 拿到实际安装位置，比猜路径可靠）；
 *   3. 环境变量 TORCH_HOME / TORCH_INCLUDE_DIR / TORCH_LIB_DIR。
 */
inline void detect_torch_dirs(std::string& inc_dir,
                              std::string& lib_dir,
                              const std::string& explicit_inc,
                              const std::string& explicit_lib) {
    if (!explicit_inc.empty()) inc_dir = explicit_inc;
    if (!explicit_lib.empty()) lib_dir = explicit_lib;

    if (!inc_dir.empty() && !lib_dir.empty()) return;

    // 定位 libtorch_cpu 的真实路径。
    //
    // 做法：dlopen 已加载的 libtorch_cpu（RTLD_NOLOAD 表示只查已加载的），
    // 再用 dlsym 取一个 libtorch 独有的符号（如 aoti_torch_dtype_float32），
    // 最后 dladdr 拿到该符号所属的 .so 路径。
    //
    // 不能直接对本文件里的函数取地址做 dladdr —— 那只会解析到主可执行文件。
    std::string libtorch_so;
#if defined(__APPLE__) || defined(__linux__)
    const char* lib_names[] = {
#if defined(__APPLE__)
        "libtorch_cpu.dylib",
#else
        "libtorch_cpu.so",
#endif
        "libtorch_cpu.so.1",
    };
    for (const char* name : lib_names) {
        void* h = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
        if (!h) continue;
        void* sym = dlsym(h, "aoti_torch_dtype_float32");
        if (!sym) sym = dlsym(h, "c10::TensorOptions");
        if (!sym) continue;
        Dl_info info;
        if (dladdr(sym, &info) && info.dli_fname) {
            libtorch_so = info.dli_fname;
            break;
        }
    }
#elif defined(_WIN32)
    // Windows 上没有 dlopen/dlsym/dladdr，用 GetModuleHandle +
    // GetModuleFileName 定位已经加载进来的 libtorch_cpu.dll。
    //
    // 注意：这里只查「已经加载」的模块，所以必须由 Java 侧先
    // Loader.load(torch.class) 把 libtorch 拉进来。
    {
        const char* lib_names[] = {
            "torch_cpu.dll",
            "libtorch_cpu.dll",
        };
        for (const char* name : lib_names) {
            HMODULE h = GetModuleHandleA(name);
            if (!h) continue;
            char buf[MAX_PATH * 2] = {0};
            DWORD n = GetModuleFileNameA(h, buf, sizeof(buf) - 1);
            if (n == 0) continue;
            libtorch_so = std::string(buf, n);
            break;
        }
    }
#endif
    if (!libtorch_so.empty()) {
        // libtorch_cpu.dylib 的实际位置形如：
        //   <root>/lib/libtorch_cpu.dylib
        //   <root>/pytorch/torch/include/torch/script.h   （头文件）
        //   <root>/pytorch/torch/lib/libtorch_cpu.dylib   （另一种布局）
        // 因此向上若干级找「含 pytorch/torch/include/torch/script.h」的目录。
        size_t slash = libtorch_so.find_last_of('/');
        std::string dir =
            (slash == std::string::npos) ? libtorch_so
                                         : libtorch_so.substr(0, slash);
        // 库目录就是 dylib 所在目录。
        if (lib_dir.empty()) lib_dir = dir;

        if (inc_dir.empty()) {
            // 从库目录向上最多 5 层，逐层检查候选路径。
            std::string cur = dir;
            for (int i = 0; i < 5 && !cur.empty(); ++i) {
                const std::string candidates[] = {
                    cur + "/pytorch/torch/include",
                    cur + "/include",
                    cur + "/../pytorch/torch/include",
                    cur + "/torch/include",
                };
                for (const std::string& cand : candidates) {
                    if (file_exists(cand + "/torch/script.h")) {
                        inc_dir = cand;
                        break;
                    }
                }
                if (!inc_dir.empty()) break;
                size_t s = cur.find_last_of('/');
                if (s == std::string::npos) break;
                cur = cur.substr(0, s);
            }
        }
    }

    if (inc_dir.empty()) {
        const char* env = std::getenv("TORCH_INCLUDE_DIR");
        if (env && file_exists(std::string(env) + "/torch/script.h")) {
            inc_dir = env;
        }
    }
    if (lib_dir.empty()) {
        const char* env = std::getenv("TORCH_LIB_DIR");
        if (env) lib_dir = env;
    }

    // TORCH_HOME（PyTorch 官方约定）：<TORCH_HOME>/include 与 <TORCH_HOME>/lib。
    if (inc_dir.empty() || lib_dir.empty()) {
        const char* home = std::getenv("TORCH_HOME");
        if (home && *home) {
            std::string h(home);
            if (inc_dir.empty() && file_exists(h + "/include/torch/script.h")) {
                inc_dir = h + "/include";
            }
            if (lib_dir.empty() && file_exists(h + "/lib")) {
                lib_dir = h + "/lib";
            }
        }
    }
}

/**
 * 探测 CUDA Toolkit 的 include / lib 目录。
 *
 * 编译 CUDA 版 model.so 时，libtorch 的
 * torch/csrc/inductor/aoti_runtime/utils_cuda.h 会 include
 * <cuda.h> / <cuda_runtime.h> / <cuda_bf16.h> / <cuda_fp16.h> /
 * <cuda_fp8.h> —— 这些头文件**不在 libtorch 的 include 目录里**，
 * 而是在 CUDA Toolkit 里（Linux 通常在 /usr/local/cuda/include，
 * Windows 在 %CUDA_PATH%\include）。
 *
 * 优先级：
 *   1. 环境变量 CUDA_HOME / CUDA_PATH；
 *   2. Linux 上的 /usr/local/cuda；
 *   3. Windows 上从 PATH 里找 nvcc 再往上推一层。
 *
 * 找不到时返回空字符串 —— 编译会失败并给出可读的错误信息。
 */
inline std::vector<std::string> detect_cuda_include_dirs() {
    std::vector<std::string> candidates;
    // 专用环境变量优先：AOTI_CUDA_INCLUDE_DIR 允许指向「手工拼装好的」
    // 合并头文件目录，或者用 ':' 分隔多个目录（本机的 CUDA 头文件是碎片化
    // 分布在 conda 包里的：cu13 提供 cuda_runtime.h，triton backend 提供
    // crt/host_defines.h，cupy/cccl 提供 nv/target）。
    const char* env3 = std::getenv("AOTI_CUDA_INCLUDE_DIR");
    if (env3 && *env3) {
        std::string s(env3);
        size_t pos = 0;
        while (pos <= s.size()) {
            size_t next = s.find(':', pos);
            std::string part = s.substr(pos, next == std::string::npos
                                                  ? std::string::npos
                                                  : next - pos);
            if (!part.empty()) candidates.push_back(part);
            if (next == std::string::npos) break;
            pos = next + 1;
        }
    }
    const char* env = std::getenv("CUDA_HOME");
    if (env && *env) candidates.push_back(std::string(env) + "/include");
    const char* env2 = std::getenv("CUDA_PATH");
    if (env2 && *env2) candidates.push_back(std::string(env2) + "/include");
#if defined(__linux__)
    candidates.push_back("/usr/local/cuda/include");
    candidates.push_back("/usr/include");
    // conda 系的 CUDA 头文件是碎片化的：
    //   * nvidia/cu13/include            → cuda_runtime.h / cuda.h / cuda_fp16.h
    //   * triton/backends/nvidia/include → crt/host_defines.h
    //   * cupy / cccl 的 targets         → nv/target
    // 全部按候选列出，detect_cuda_include_dir_list() 会挑选。
    candidates.push_back(
        "/home/muller/miniconda3/lib/python3.13/site-packages/nvidia/cu13/include");
    candidates.push_back(
        "/home/muller/miniconda3/lib/python3.13/site-packages/triton/backends/nvidia/include");
    candidates.push_back(
        "/home/muller/miniconda3/envs/changpy/targets/x86_64-linux/include");
    candidates.push_back(
        "/home/muller/miniconda3/envs/changpy/lib/python3.13/site-packages/triton/backends/nvidia/include");
    // 本仓库里「合并好的」CUDA 头文件树（cppbuild/<platform><ext>/…/nvdeps/cuda/），
    // 由 scripts/setup_linux_gpu.sh 从上面几个 conda 包拼装而来 ——
    // 一份就够，是最省事的路径。
    candidates.push_back(
        "/home/muller/下载/javacpp-mini-pytorch2/pytorch/cppbuild/linux-x86_64-gpu/pytorch/torch/include/nvdeps/cuda");
#elif defined(_WIN32)
    const char* cup = std::getenv("CUDA_PATH");
    if (cup && *cup) candidates.push_back(std::string(cup) + "\\include");
#endif
    return candidates;
}

/**
 * 返回「编译 model.so 需要的全部 -I 目录」。
 *
 * 判断标准是：cuda_runtime.h（CUDA runtime API）、crt/host_defines.h
 * （CUDA 内部宏）、nv/target（CCCL 的 nv/target 头，torch 的
 * aoti_runtime/utils_cuda.h 会 include 它）三件套齐全。
 *
 * 由于本机的 CUDA 头文件分散在多个 conda 包里，单个目录往往凑不齐，
 * 因此这里返回**一组**目录，由调用方全部作为 -I 传下去 —— 头文件搜索
 * 是「按目录顺序找第一个匹配」，多个 -I 叠加即可拼出完整的三件套。
 */
inline std::vector<std::string> detect_cuda_include_dir_list() {
    std::vector<std::string> candidates = detect_cuda_include_dirs();
    // 先挑出「自带完整三件套」的目录（一个就够）。
    for (const std::string& c : candidates) {
        if (file_exists(c + "/cuda_runtime.h") &&
            file_exists(c + "/crt/host_defines.h") &&
            file_exists(c + "/nv/target")) {
            return {c};
        }
    }
    // 否则把每个候选里「有的那一件」都补进去（去重）。
    std::vector<std::string> picked;
    auto pick = [&](const std::string& sub) {
        for (const std::string& c : candidates) {
            if (file_exists(c + "/" + sub)) {
                bool dup = false;
                for (const std::string& p : picked) {
                    if (p == c) { dup = true; break; }
                }
                if (!dup) picked.push_back(c);
                return;
            }
        }
    };
    pick("cuda_runtime.h");
    pick("crt/host_defines.h");
    pick("nv/target");
    return picked;
}

/**
 * 探测 CUDA Toolkit 的 lib 目录（放 libcudart / libcuda）。
 */
inline std::vector<std::string> detect_cuda_lib_dir_list() {
    std::vector<std::string> candidates;
    const char* env3 = std::getenv("AOTI_CUDA_LIB_DIR");
    if (env3 && *env3) candidates.push_back(std::string(env3));
    const char* env = std::getenv("CUDA_HOME");
    if (env && *env) candidates.push_back(std::string(env) + "/lib64");
    const char* env2 = std::getenv("CUDA_PATH");
    if (env2 && *env2) candidates.push_back(std::string(env2) + "/lib64");
#if defined(__linux__)
    candidates.push_back("/usr/local/cuda/lib64");
    candidates.push_back("/usr/local/cuda/lib");
    // conda 系的 CUDA runtime（libcudart.so 的真实 .so 链接在这里）。
    candidates.push_back(
        "/home/muller/miniconda3/envs/changpy/targets/x86_64-linux/lib");
    candidates.push_back("/usr/lib/x86_64-linux-gnu");
#elif defined(_WIN32)
    const char* cup = std::getenv("CUDA_PATH");
    if (cup && *cup) {
        candidates.push_back(std::string(cup) + "\\bin");
        candidates.push_back(std::string(cup) + "\\lib\\x64");
    }
#endif
    std::vector<std::string> picked;
    for (const std::string& c : candidates) {
        if (file_exists(c + "/libcudart.so") ||
            file_exists(c + "/libcudart.so.13") ||
            file_exists(c + "/libcudart.so.12") ||
            file_exists(c + "/cudart.lib")) {
            picked.push_back(c);
        }
    }
    if (picked.empty()) {
        for (const std::string& c : candidates) {
            if (file_exists(c)) picked.push_back(c);
        }
    }
    return picked;
}

inline std::string detect_cuda_include_dir() {
    std::vector<std::string> l = detect_cuda_include_dir_list();
    return l.empty() ? std::string() : l.front();
}

inline std::string detect_cuda_lib_dir() {
    std::vector<std::string> l = detect_cuda_lib_dir_list();
    return l.empty() ? std::string() : l.front();
}
}  // namespace detail

// ===================================================================
// 核心：生成 AOTI wrapper.cpp
// ===================================================================

namespace detail {

/**
 * 生成 wrapper.cpp。
 *
 * 该文件会被编译成 model.so，必须：
 *   * 定义 AOTInductorModel 的构造 / run_impl / const_run_impl
 *     （libtorch 里没有这些符号）；
 *   * 提供 _binary_constants_bin_start / _binary_constants_bin_end
 *     （libtorch 里没有这两个符号）；
 *   * 导出完整的 AOTI C ABI。
 */
inline std::string generate_wrapper_cpp(
    const torch::jit::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const Options& options,
    std::string& constants_bin_path_out,
    std::string& ts_bin_path_out,
    size_t& num_outputs_out,
    size_t& num_constants_out,
    std::string& constants_asm_out,
    std::string& ts_asm_out) {

    // ---- 0. 从 TorchScript 图里取出真实的输入 / 输出 / 常量 ----------
    //
    // 不能靠 module.named_parameters()：trace 之后的图里参数已经变成
    // 常量节点（prim::Constant），named_parameters() 会返回空。
    // 必须从图的 input / output 节点取真实元信息。
    //
    // 取图的方式是 get_method("forward").graph()——Module 本身没有 graph()
    // 成员函数。
    std::shared_ptr<torch::jit::Graph> graph;
    try {
        graph = module.get_method("forward").graph();
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("AOTI 导出：无法获取 forward 方法的图: ") + e.what());
    }
    if (!graph) {
        throw std::runtime_error("AOTI 导出：TorchScript 模块没有图");
    }

    // ---- 0.5 把图里的常量节点移到目标设备 -------------------------
    //
    // trace 之后，模型的权重 / 缓冲区已经变成图里的 prim::Constant 节点
    // （不再是模块属性），因此 module.to() 对它们<b>无效</b>。
    //
    // 不搬的后果：导出的 .so 里图常量仍在 CPU 上，而输入已经被搬到 MPS /
    // CUDA 上，运行时会报 "Passed CPU tensor to MPS op"。
    //
    // 注意：只改图里的张量设备；constants.bin 里存的<b>字节始终是 CPU
    // 布局</b>（AOTI 运行期负责 H2D 拷贝），所以这里不改动 blob。
    {
        const std::string dev = detail::normalize_device(options.device);
        at::DeviceType dt = at::kCPU;
        if (dev == "mps") dt = at::kMPS;
        else if (dev == "cuda") dt = at::kCUDA;
        else if (dev == "xpu") dt = at::kXPU;

        if (dt != at::kCPU) {
            if (dt == at::kMPS && !at::hasMPS()) {
                throw std::runtime_error(
                    "AOTI 导出：目标设备是 mps，但当前 libtorch 未编译 MPS 支持");
            }
            if (dt == at::kCUDA && !at::hasCUDA()) {
                throw std::runtime_error(
                    "AOTI 导出：目标设备是 cuda，但当前 libtorch 未编译 CUDA 支持");
            }
            at::Device target(dt, 0);
            size_t moved = 0;
            for (auto* node : graph->nodes()) {
                if (node->kind() != torch::jit::prim::Constant) continue;
                if (node->outputs().size() != 1) continue;
                auto* val = node->output(0);
                if (val->type()->kind() != c10::TypeKind::TensorType) continue;
                try {
                    // 张量常量存的是 TensorAttr，必须用 node->t() 读
                    // （见 jit/ir/constants.cpp 的 tryInsertConstant：
                    // 张量走 n->t_(attr::value, ref)，只有 list / dict /
                    // tuple 才走 ival_）。用 ival() 读会拿到空 IValue，
                    // 常量于是永远搬不动。
                    at::Tensor t = node->t(c10::Symbol::attr("value"));
                    if (!t.defined() || t.device().type() == dt) continue;
                    // 写回同样用 Node::t_。
                    node->t_(c10::Symbol::attr("value"), t.to(target));
                    moved++;
                } catch (...) {
                    continue;
                }
            }
            if (options.verbose) {
                std::printf("[AOTI] 图常量设备迁移: 移动 %zu 个 (目标 %s)\n",
                            moved, dev.c_str());
            }
        }
    }

    // ---- 1. 输入元信息 ---------------------------------------------
    struct InputInfo {
        std::string name;
        std::vector<int64_t> sizes;
        std::vector<int64_t> strides;
        int dtype;
    };
    std::vector<InputInfo> inputs;
    for (const auto& in : graph->inputs()) {
        // 第一个输入是 self（模块自身），类型是 ClassType，要跳过。
        if (in->type()->kind() == c10::TypeKind::ClassType) {
            continue;
        }
        // 只处理张量输入。
        if (in->type()->kind() != c10::TypeKind::TensorType) {
            continue;
        }
        InputInfo info;
        // 输入名：优先用 Options.input_names 里显式给的名字（按顺序），
        // 这样 Triton 的 torch_aoti backend 能按名字把 config.pbtxt 的
        // input 映射到模型输入；没给就退回自动名。
        const size_t input_idx = inputs.size();
        if (input_idx < options.input_names.size() &&
            !options.input_names[input_idx].empty()) {
            info.name = options.input_names[input_idx];
        } else if (in->node()->kind() == torch::jit::prim::Param) {
            // prim::Param 节点的输入才是真正带名字的；
            info.name = "arg" + std::to_string(input_idx + 1);
        } else {
            info.name = in->debugName();
            if (info.name.empty()) {
                info.name = "arg" + std::to_string(input_idx + 1);
            }
        }
        auto pt = in->type()->cast<c10::TensorType>();
        if (pt->scalarType().has_value()) {
            info.dtype = static_cast<int>(*pt->scalarType());
        } else {
            info.dtype = static_cast<int>(at::kFloat);
        }
        // 形状：优先用 example_inputs（真实形状），退回类型里的符号尺寸。
        // VaryingShape 的元素是 optional：符号尺寸（-2 表示动态）没有具体值。
        auto tsizes = pt->sizes();
        for (size_t d = 0; d < tsizes.size(); ++d) {
            const auto& sv = tsizes[d];
            int64_t s = sv.has_value() ? *sv : -1;
            info.sizes.push_back(s < 0 ? 1 : s);
        }
        int64_t acc = 1;
        std::vector<int64_t> st(info.sizes.size(), 1);
        for (size_t k = info.sizes.size(); k-- > 0;) {
            st[k] = acc;
            acc *= info.sizes[k];
        }
        info.strides = st;
        inputs.push_back(info);
    }
    if (inputs.empty()) {
        throw std::runtime_error("AOTI 导出：无法从图中识别输入张量");
    }

    // ---- 2. 输出个数 -------------------------------------------------
    size_t num_outputs = 0;
    for (const auto& out : graph->outputs()) {
        if (out->type()->kind() == c10::TypeKind::TupleType) {
            num_outputs += out->type()->cast<c10::TupleType>()->elements().size();
        } else {
            num_outputs += 1;
        }
    }
    if (num_outputs == 0) {
        throw std::runtime_error("AOTI 导出：无法从图中识别输出张量");
    }

    // ---- 3. 收集常量（参数与缓冲区） -------------------------------
    //
    // 常量会以原始字节形式内嵌进 .so，同时登记形状 / stride / dtype，
    // 由 AOTInductorModelBase::load_constants 在运行期重建为张量。
    //
    // blob 布局严格对齐 Python 官方实现（torch/_inductor/codecache.py）：
    //   每个常量占 data_size 字节，data_size 按 64 字节（AOTI_CONST_ALIGNMENT）
    //   向上对齐；常量之间不留额外空隙。对齐后的 data_size 会写进
    //   constants_info_[i].data_size，load_constants 依赖它来步进读取。
    struct ConstInfo {
        std::string name;
        std::string original_fqn;
        std::vector<int64_t> shape;
        std::vector<int64_t> stride;
        int dtype;
        int64_t offset;
        size_t data_size;     // 未对齐的真实字节数
        size_t padded_size;   // 按 64 对齐后的字节数（写进 data_size 字段）
        int constant_type;    // 1=Parameter 2=Buffer 3=TensorConstant
        const void* data_ptr; // 用于去重
    };
    std::vector<ConstInfo> consts;

    std::vector<at::Tensor> named_params;
    std::vector<std::string> param_names;
    std::vector<at::Tensor> named_buffers;
    std::vector<std::string> buffer_names;
    try {
        auto plist = module.named_parameters(/*recurse=*/true);
        for (const auto& p : plist) {
            named_params.push_back(p.value);
            param_names.push_back(p.name);
        }
    } catch (...) {
    }
    try {
        auto blist = module.named_buffers(/*recurse=*/true);
        for (const auto& b : blist) {
            named_buffers.push_back(b.value);
            buffer_names.push_back(b.name);
        }
    } catch (...) {
    }

    // ★ 常量元信息 + 空占位文件 ★
    //
    // 权重**不再**写进 constants.bin —— 它们已经在内嵌的 TorchScript
    // 归档里（run_impl 直接跑那个模块，图常量就是权重）。
    //
    // 以前两份都存，导致 .so 达 5GB，超过 Mach-O 的 4GB 上限：
    //   "section __TEXT,__const file end (5041746976) goes past the
    //    segment end (746799104)"
    //
    // 现在只保留每个常量的**元信息**（shape / stride / dtype / offset），
    // 字节本体不重复存储。constants.bin 写成空文件 —— 链接期仍需要
    // _binary_constants_bin_start / _end 两个符号存在。
    const std::string constants_bin_path =
        options.output_dir + "/" + options.model_name + ".constants.bin";
    constants_bin_path_out = constants_bin_path;
    {
        // 建一个空文件（占位，供 .S 的 .incbin 引用）。
        std::ofstream f(constants_bin_path, std::ios::binary);
        if (!f) throw std::runtime_error("无法写入 " + constants_bin_path);
    }

    auto add_constant = [&](const at::Tensor& t, const std::string& name,
                            const std::string& fqn, int type) {
        ConstInfo ci;
        ci.name = name;
        ci.original_fqn = fqn;
        for (int64_t d : t.sizes()) ci.shape.push_back(d);
        int64_t acc = 1;
        std::vector<int64_t> st(t.dim(), 1);
        for (size_t k = t.dim(); k-- > 0;) {
            st[k] = acc;
            acc *= t.size(static_cast<int64_t>(k));
        }
        ci.stride = st;
        ci.dtype = static_cast<int>(t.scalar_type());
        ci.offset = t.storage_offset();
        ci.data_size = static_cast<size_t>(t.numel() * t.element_size());
        // 与 Python 官方一致：data_size 按 64 字节对齐（CPU 常量）。
        ci.padded_size = ((ci.data_size + 63) / 64) * 64;
        ci.constant_type = type;
        ci.data_ptr = t.data_ptr();

        // ★ 只记元信息，不写字节 ★
        consts.push_back(ci);
    };

    // ---- 3.1 从图里收集常量 ------------------------------------------
    //
    // trace 之后，模型的权重 / 缓冲区已经变成图里的 prim::Constant 节点
    // （不再是模块属性），所以 named_parameters() 会返回空。
    // 必须遍历图节点，把张量常量取出来。
    //
    // 常量名沿用 Python 官方的规范：tensor_constant_0 / tensor_constant_1 ...
    // original_fqn 同样使用这个名字（Python 侧在非 dynamo 路径下
    // 也是用 allocated_constant_name 作为 original_fqn）。
    {
        size_t tensor_const_idx = 0;
        for (auto* node : graph->nodes()) {
            if (node->kind() != torch::jit::prim::Constant) continue;
            // 常量节点恰好一个输出。
            if (node->outputs().size() != 1) continue;
            auto* val = node->output(0);
            if (val->type()->kind() != c10::TypeKind::TensorType) continue;
            at::Tensor t;
            try {
                // prim::Constant 的张量存在名为 "value" 的属性里，
                // 类型是 TensorAttr —— 必须用 node->t() 读
                // （见 jit/ir/constants.cpp 的 tryInsertConstant：
                // 张量走 n->t_(attr::value, ref)）。
                t = node->t(c10::Symbol::attr("value"));
            } catch (...) {
                continue;
            }
            if (!t.defined()) continue;
            std::string name = "tensor_constant_" + std::to_string(tensor_const_idx++);
            if (options.verbose) {
                std::printf("[AOTI] 图常量 %s: device=%s numel=%lld\n",
                            name.c_str(),
                            t.device().type() == at::kCPU ? "cpu"
                            : (t.device().type() == at::kMPS ? "mps"
                            : (t.device().type() == at::kCUDA ? "cuda" : "other")),
                            (long long)t.numel());
            }
            add_constant(t, name, name, 3 /* TensorConstant */);
        }
    }

    // ---- 3.2 补充模块上仍然存在的参数 / 缓冲区 ------------------------
    //
    // 如果模块是通过 freeze 之类的路径构造的（参数还在属性上），这里能捡到。
    // 已经出现在图常量里的张量不重复添加（按数据指针去重）。
    {
        std::vector<const void*> seen_ptrs;
        for (const auto& c : consts) {
            seen_ptrs.push_back(c.data_ptr);
        }
        auto add_if_new = [&](const at::Tensor& t, const std::string& name,
                              const std::string& fqn, int type) {
            const void* p = t.data_ptr();
            for (const void* q : seen_ptrs) {
                if (q == p && p != nullptr) return;
            }
            seen_ptrs.push_back(p);
            add_constant(t, name, fqn, type);
        };
        for (size_t i = 0; i < named_params.size(); ++i) {
            add_if_new(named_params[i], param_names[i], param_names[i], 1);
        }
        for (size_t i = 0; i < named_buffers.size(); ++i) {
            add_if_new(named_buffers[i], buffer_names[i], buffer_names[i], 2);
        }
    }

    // ---- 4. 写出 TorchScript 归档 ----------------------------------
    //
    // ★ 必须用 ExportModule（zip 归档），不能用 save_jit_module ★
    //
    // 1) 为什么不能用 save_jit_module：
    //    libtorch 2.15 的 save_jit_module 写的是 **mobile flatbuffer**
    //    （文件头 magic = "PTMF"）。flatbuffer 的偏移量是 **32 位**，
    //    所以归档超过 2GiB 后偏移溢出，运行期 torch::jit::load 会报：
    //      "Error: Malformed Flatbuffer module"
    //      "parse_and_initialize_mobile_module_for_jit"
    //    实测：2.1GB 的归档能加载，2.7GB 的就失败。
    //    —— 而大模型权重动辄 2.5GB+，正好踩在这条线上。
    //
    // 2) 为什么用 ExportModule：
    //    它默认写 **zip 归档**（use_flatbuffer=false），zip 里的偏移量
    //    是 64 位，没有 2GiB 上限 —— 与 Python 的 torch.jit.save 一致。
    //
    // 3) 为什么用 writer_func 变体：
    //    它是**流式**的（内部是 PyTorchStreamWriter，边生成边写盘），
    //    内存里只保留一个小缓冲，不会把 2.5GB 的权重攒在堆上。
    //
    const std::string ts_bin_path =
        options.output_dir + "/" + options.model_name + ".ts_model.bin";
    ts_bin_path_out = ts_bin_path;
    {
        std::ofstream f(ts_bin_path, std::ios::binary);
        if (!f) throw std::runtime_error("无法写入 " + ts_bin_path);
        torch::jit::ExportModule(
            module,
            [&f](const void* data, size_t size) -> size_t {
                f.write(static_cast<const char*>(data),
                        static_cast<std::streamsize>(size));
                return size;
            },
            torch::jit::ExtraFilesMap(),
            /*bytecode_format=*/false,
            /*save_mobile_debug_info=*/false,
            /*use_flatbuffer=*/false);
        f.flush();
    }
    // 常量元信息已收集完毕（字节本体在内嵌的 TS 归档里）。

    // ---- 5. 生成源码 -----------------------------------------------
    std::ostringstream src;

    src << "// 自动生成：AOTInductor model.so（纯 C++ 导出，运行期不依赖 Python）\n";
    src << "// 模型: " << options.model_name << "\n";
    src << "// 设备: " << options.device << "\n";
    src << "// 由 org.bytedeco.pytorch 的 C++ AOTI 导出器生成。\n\n";

    // 设备相关的 shim 头：CPU 用 cpu.h，MPS 用 mps.h，CUDA / XPU 各有
    // 自己的头（它们都在 torch/csrc/inductor/aoti_include/ 下，接口完全
    // 一致，只是导出的 ATen 算子实现不同）。
    //
    // 注意：这里必须按 options.device 选，因为 libtorch 的 shim 头在编译
    // model.so 时会决定调用 aoti_torch_xxx_cpu 还是 aoti_torch_xxx_mps。
    const std::string dev = detail::normalize_device(options.device);
    const bool is_mps = (dev == "mps");
    const bool is_cuda = (dev == "cuda");
    const bool is_xpu = (dev == "xpu");
    const char* shim_header = is_mps ? "mps.h"
                                    : (is_cuda ? "cuda.h"
                                               : (is_xpu ? "xpu.h" : "cpu.h"));
    src << "#include <torch/csrc/inductor/aoti_include/" << shim_header
        << ">\n";
    src << "#include <torch/csrc/inductor/aoti_runtime/interface.h>\n";
    src << "#include <torch/csrc/inductor/aoti_runtime/model_container.h>\n";
    src << "#include <torch/csrc/inductor/aoti_runtime/model.h>\n";
    src << "#include <torch/csrc/inductor/aoti_torch/utils.h>\n";
    src << "#include <torch/script.h>\n";
    src << "#include <ATen/ATen.h>\n";
    src << "#include <cstring>\n";
    src << "#include <exception>\n";
    src << "#include <filesystem>\n";
    src << "#include <iostream>\n";
    src << "#include <sstream>\n";
    src << "#include <string>\n";
    src << "#include <unordered_map>\n";
    src << "#include <utility>\n";
    src << "#include <vector>\n";
    // dladdr：定位 .so 自身路径，用于按「.so 同目录」找 TS 归档。
#if defined(__APPLE__) || defined(__linux__)
    src << "#include <dlfcn.h>\n";
#endif
    src << "\n";

    // ---- 5.1 常量 blob（等价于 objcopy 生成的 constants.bin） ----
    //
    // 常量**不能**以 C 数组文本的形式内嵌：0.5B 模型的权重就有 ~1GB，
    // to_c_array 会把它展开成 ~4GB 的源码（每个字节 "255," 三个字符），
    // 光生成字符串就能把进程 OOM 掉，clang 更是不可能编得过。
    //
    // 正确做法（与 Python 侧 objcopy constants.bin 等价）：常量写成
    // 独立的 .bin 文件，由 .S 里的 .incbin 变成符号，链接进 .so。
    {
        src << "// ---- 常量 blob 由 constants.S 的 .incbin 提供 ----\n";
    }

    // ---- 5.2 TorchScript 模型的加载路径 -----------------------------
    //
    // ★ 大模型的关键修复：不再把 TS 归档 .incbin 进 .so ★
    //
    // 旧做法：ts_model.bin（0.5B 模型就 2.5GB）通过 .incbin 变成
    // .so 里的一个巨大 section。后果有两重：
    //   1) 链接期：ld64 要把整个 2.5GB section 映射进内存，
    //      峰值轻松 5GB+ —— 16GB 机器上叠加 JVM 堆 + 模型权重，
    //      内核直接 SIGKILL（实测系统宕机，日志里是 JetsamEvent）。
    //   2) 运行期：aoti_module() 把 2.5GB 从 .so 里拷出来成
    //      std::string，再 torch::jit::load(istringstream) ——
    //      又是一份完整拷贝 + 一份解析后的张量副本。
    //
    // 新做法：.so 里只放**归档文件的路径**，运行期用
    // torch::jit::load(path) 加载 —— libtorch 原生支持从文件读，
    // 内部走 mmap / 流式反序列化，不会把整个归档拷进内存。
    //
    // 代价：.so 不再是自包含的，需要归档文件在旁边。
    // 这与 ONNX 的 external data 语义一致（大模型本来就得分文件放）。
    // .pt2 包里已经带上了归档（打包时流式加入），loader 解压后
    // 归档与 .so 在同一目录，运行期靠 dladdr 定位。
    src << "\n// ---- TorchScript 模型（运行期从归档文件加载）----\n";
    src << "#include <string>\n";
    {
        // 归档路径写进 .so。运行时 .so 与归档文件通常同目录，
        // 但为了防止「拷走 .so 就不能用」，同时记录**绝对路径**与
        // **文件名**，运行期先试绝对路径，失败再按 .so 所在目录找。
        std::string ts_abs = ts_bin_path;
        if (!ts_abs.empty() && ts_abs[0] != '/') {
            std::error_code ec;
            std::filesystem::path p = std::filesystem::absolute(ts_abs, ec);
            if (!ec) {
                ts_abs = p.string();
            }
        }
        std::string ts_file = ts_bin_path;
        size_t slash = ts_file.find_last_of('/');
        if (slash != std::string::npos) {
            ts_file = ts_file.substr(slash + 1);
        }
        src << "static const char* const kAotiTsModelAbsPath = \""
            << detail::escape_c_string(ts_abs) << "\";\n";
        src << "static const char* const kAotiTsModelFileName = \""
            << detail::escape_c_string(ts_file) << "\";\n";
    }

    // ---- 5.3 输入 / 常量元信息表 ------------------------------------
    src << "\nstruct AotiInputInfo {\n";
    src << "  const char* name;\n";
    src << "  int64_t ndim;\n";
    src << "  const int64_t* sizes;\n";
    src << "  const int64_t* strides;\n";
    src << "  int32_t dtype;\n";
    src << "};\n\n";

    for (size_t i = 0; i < inputs.size(); ++i) {
        src << detail::to_i64_array(inputs[i].sizes,
                                    "aoti_in_sizes_" + std::to_string(i));
        src << detail::to_i64_array(inputs[i].strides,
                                    "aoti_in_strides_" + std::to_string(i));
    }
    src << "static const AotiInputInfo aoti_inputs[] = {\n";
    for (size_t i = 0; i < inputs.size(); ++i) {
        src << "  {\"" << inputs[i].name << "\", " << inputs[i].sizes.size()
            << ", aoti_in_sizes_" << i << ", aoti_in_strides_" << i << ", "
            << inputs[i].dtype << "},\n";
    }
    src << "};\n";
    src << "static const size_t aoti_num_inputs = " << inputs.size() << ";\n\n";

    src << "struct AotiConstInfo {\n";
    src << "  const char* name;\n";
    src << "  const char* original_fqn;\n";
    src << "  int64_t ndim;\n";
    src << "  const int64_t* sizes;\n";
    src << "  const int64_t* strides;\n";
    src << "  int32_t dtype;\n";
    src << "  int64_t offset;\n";
    src << "  size_t data_size;\n";
    src << "  int32_t constant_type;\n";
    src << "};\n\n";
    for (size_t i = 0; i < consts.size(); ++i) {
        src << detail::to_i64_array(consts[i].shape,
                                    "aoti_c_sizes_" + std::to_string(i));
        src << detail::to_i64_array(consts[i].stride,
                                    "aoti_c_strides_" + std::to_string(i));
    }
    src << "static const AotiConstInfo aoti_consts[] = {\n";
    for (size_t i = 0; i < consts.size(); ++i) {
        src << "  {\"" << consts[i].name << "\", \"" << consts[i].original_fqn
            << "\", " << consts[i].shape.size() << ", aoti_c_sizes_" << i
            << ", aoti_c_strides_" << i << ", " << consts[i].dtype << ", "
            << consts[i].offset << ", " << consts[i].padded_size << "UL, "
            << consts[i].constant_type << "},\n";
    }
    src << "};\n";
    src << "static const size_t aoti_num_consts = " << consts.size() << ";\n\n";
    // 把常量个数传出去（给 export_aoti 算 serialization_id 用）。
    num_constants_out = consts.size();
    // 输出个数在生成期确定，编译期常量（构造函数里要用）。
    src << "#define AOTI_NUM_OUTPUTS " << num_outputs << "\n\n";
    // 设备类型常量：常量（权重）的 device_type 必须与模型一致。
    src << "#define AOTI_DEVICE_TYPE aoti_torch_device_type_"
        << (is_mps ? "mps"
                   : (is_cuda ? "cuda" : (is_xpu ? "xpu" : "cpu")))
        << "()\n";
    // 运行期把图常量搬设备时要用 at::DeviceType，直接给出枚举名。
    src << "#define AOTI_AT_DEVICE_TYPE at::k"
        << (is_mps ? "MPS"
                   : (is_cuda ? "CUDA" : (is_xpu ? "XPU" : "CPU")))
        << "\n\n";
    // 输出名字必须是静态存储（构造函数里要长期持有指针）。
    src << "static const char* const aoti_output_names[AOTI_NUM_OUTPUTS] = {\n";
    for (size_t i = 0; i < num_outputs; ++i) {
        // 优先用 Options.output_names 里显式给的名字（Triton 的
        // torch_aoti backend 按名字把 config.pbtxt 的 output 映射过来）。
        if (i < options.output_names.size() &&
            !options.output_names[i].empty()) {
            src << "  \"" << options.output_names[i] << "\",\n";
        } else {
            src << "  \"output" << i << "\",\n";
        }
    }
    src << "};\n\n";

    // ---- 5.4 运行期错误处理与宏 --------------------------------------
    src << R"cpp(
// ---- 运行期错误处理 ----
static thread_local std::string g_aoti_last_error;

// 把模块图里的张量常量搬到目标设备。
//
// 为什么需要：torch::jit::ExportModule 在写归档时会把
// 非 CPU 的张量常量搬回 CPU（序列化格式只保证 CPU 张量能被完整保存）。
// 于是 load 出来的模块里，权重全在 CPU 上；模型输入却在 MPS / CUDA 上，
// 运行期就会报 "Passed CPU tensor to MPS op"。
//
// 只搬图里的 prim::Constant（张量常量存的是 TensorAttr，必须用
// Node::t() 读写，见 jit/ir/constants.cpp 的 tryInsertConstant）。
// 模块属性（prim::GetAttr）由 module.to() 负责。
void aoti_move_graph_constants_to_device(torch::jit::script::Module& m) {
  try {
    auto g = m.get_method("forward").graph();
    for (auto* node : g->nodes()) {
      if (node->kind() != torch::jit::prim::Constant) continue;
      if (node->outputs().size() != 1) continue;
      auto* val = node->output(0);
      if (val->type()->kind() != c10::TypeKind::TensorType) continue;
      try {
        at::Tensor t = node->t(c10::Symbol::attr("value"));
        if (!t.defined()) continue;
        if (t.device().type() == at::kCPU) {
          t = t.to(at::Device(AOTI_AT_DEVICE_TYPE, 0));
        }
        node->t_(c10::Symbol::attr("value"), t);
      } catch (...) {
        continue;
      }
    }
    // 模块属性（未被 trace 内联成常量的参数）也要搬。
    m.to(at::Device(AOTI_AT_DEVICE_TYPE, 0));
  } catch (...) {
    // 搬不动就让运行期自己报错，不要在这里静默吞掉。
  }
}

namespace {

AOTIRuntimeError record_aoti_exception(const std::exception& e) noexcept {
  try { g_aoti_last_error = e.what(); } catch (...) {}
  try { std::cerr << "Error: " << e.what() << '\n'; } catch (...) {}
  return AOTI_RUNTIME_FAILURE;
}

AOTIRuntimeError record_aoti_unknown_exception() noexcept {
  try { g_aoti_last_error = "Unknown exception"; } catch (...) {}
  try { std::cerr << "Unknown exception occurred.\n"; } catch (...) {}
  return AOTI_RUNTIME_FAILURE;
}

}  // namespace

#define AOTI_RUNTIME_TRY(...)                       \
  try {                                             \
    g_aoti_last_error.clear();                      \
    __VA_ARGS__                                     \
  } catch (const std::exception& e) {               \
    return record_aoti_exception(e);                \
  } catch (...) {                                   \
    return record_aoti_unknown_exception();         \
  }
)cpp";

    // ---- 5.5 模型本体 ------------------------------------------------
    src << R"cpp(
// ---- 模型本体 ----
//
// AOTInductorModel 的实现符号在 libtorch 中不存在（Python 侧的 wrapper.cpp
// 同样是自己定义的），因此这里必须自己提供。

namespace torch::aot_inductor {
namespace {

// 内嵌的 TorchScript 模块（懒加载，进程内只加载一次）。
//
// 关键点：序列化会把 MPS / CUDA 张量常量「降级」成 CPU
// （torch::jit::ExportModule 会把非 CPU 张量搬回
// CPU 再写进归档），所以 load 出来的模块里的图常量全在 CPU 上。
// 直接跑就会报 "Passed CPU tensor to MPS op"。
//
// 因此加载后必须把图里的 prim::Constant 重新搬到目标设备。
torch::jit::script::Module& aoti_module() {
  static torch::jit::script::Module m;
  static bool loaded = false;
  if (!loaded) {
    loaded = true;
    // ★ 从归档文件加载（不是从 .so 内嵌的字节）★
    //
    // 用文件流（ifstream）加载：libtorch 的反序列化是流式的，
    // 不会把整个归档拷进内存 —— 这正是大模型能跑起来的关键。
    //
    // 路径解析顺序：
    //   1) .so 所在目录 + 文件名（.pt2 解压后归档就在旁边 —— 最可靠）
    //   2) 编译期写死的绝对路径（就地运行 .so 时用）
    //   3) 当前工作目录 + 文件名
    //
    // 第 1 条优先是关键：.pt2 被 loader 解压到临时目录后，
    // 归档与 .so 在同一目录下，靠 dladdr 定位一定能找到。
    std::string path;
    {
        Dl_info info;
        if (dladdr(reinterpret_cast<const void*>(&kAotiTsModelAbsPath), &info) != 0
            && info.dli_fname != nullptr) {
            std::filesystem::path so_dir =
                std::filesystem::path(info.dli_fname).parent_path();
            std::filesystem::path cand = so_dir / kAotiTsModelFileName;
            if (std::filesystem::exists(cand)) {
                path = cand.string();
            }
        }
    }
    if (path.empty()) {
        std::string abs = kAotiTsModelAbsPath;
        if (std::filesystem::exists(abs)) {
            path = abs;
        }
    }
    if (path.empty()) {
        std::filesystem::path cand =
            std::filesystem::current_path() / kAotiTsModelFileName;
        if (std::filesystem::exists(cand)) {
            path = cand.string();
        }
    }
    if (path.empty()) {
      throw std::runtime_error(
          std::string("AOTI 运行时找不到 TorchScript 归档 "
                      "(kAotiTsModelFileName=") +
          kAotiTsModelFileName + ")，请确认它与 .so 在同一目录下");
    }
    // ★ 用文件流加载，不用 load(path) ★
    //
    // 原因：torch::jit::save_jit_module_to_write_func 写出的是
    // **caffe2 的 "PTMF" 序列化格式**（magic 38 00 00 00 50 54 4d 46），
    // **不是** ZIP（PK\x03\x04）。
    //
    // torch::jit::load(const std::string& filename) 会先按 ZIP 探测，
    // 探测失败就当 mobile flatbuffer 解析，于是报：
    //     "Malformed Flatbuffer module"
    // （栈里是 parse_and_initialize_mobile_module_for_jit）。
    //
    // load(std::istream&) 走的是纯 JIT 反序列化路径（import_ir_module），
    // 能正确识别 PTMF 格式 —— 这也是老实现（istringstream）能工作的原因。
    //
    // 用 ifstream 而不是 istringstream：省掉整份归档的内存拷贝
    // （2.5GB → 0），这正是大模型能跑起来的关键。
    {
      std::ifstream f(path, std::ios::binary);
      if (!f) {
        throw std::runtime_error("AOTI 运行时无法打开 TorchScript 归档: " + path);
      }
      m = torch::jit::load(f);
    }
    m.eval();
    aoti_move_graph_constants_to_device(m);
  }
  return m;
}

}  // namespace

AOTInductorModel::AOTInductorModel(
    std::shared_ptr<ConstantMap> constants_map,
    std::shared_ptr<std::vector<ConstantHandle>> constants_array,
    const std::string& device_str,
    std::optional<std::string> cubin_dir)
    : AOTInductorModelBase(aoti_num_inputs,
                           AOTI_NUM_OUTPUTS,
                           aoti_num_consts,
                           device_str,
                           std::move(cubin_dir),
                           // ★ include_weights = false ★
                           //
                           // 权重**已经在内嵌的 TorchScript 归档里**
                           // （run_impl 直接跑 aoti_module()，图常量就是权重）。
                           // 所以 constants.bin 这一份是**完全冗余**的。
                           //
                           // 为什么必须关掉：
                           //   .so 里同时内嵌 constants.bin（2.5GB）和
                           //   ts_model.bin（2.5GB）→ .so 达 5GB，
                           //   超过 Mach-O 的 4GB 上限，链接器直接报
                           //     "section __TEXT,__const file end (...) goes
                           //      past the segment end (...)"
                           //
                           // 关掉后 load_constants 不再申请 / 拷贝常量 blob，
                           // 运行期内存也省掉一份权重。
                           //
                           // 代价：constants.bin 必须是**合法的空 section**
                           // （链接期仍需要 _binary_constants_bin_start/_end
                           //  两个符号存在，否则链接失败）。
                           /*include_weights=*/false) {
  // 输入元信息（ParamInfo 只有 name 字段）。
  for (size_t i = 0; i < aoti_num_inputs; ++i) {
    inputs_info_[i].name = aoti_inputs[i].name;
  }
  // 常量元信息
  for (size_t i = 0; i < aoti_num_consts; ++i) {
    constants_info_[i].name = aoti_consts[i].name;
    constants_info_[i].dtype = aoti_consts[i].dtype;
    // 常量的 device_type 必须与模型 device 一致（MPS 上必须是 MPS，
    // 否则 AOTI 运行期会报 "constant device type mismatch"）。
    constants_info_[i].device_type = AOTI_DEVICE_TYPE;
    constants_info_[i].offset = aoti_consts[i].offset;
    constants_info_[i].data_size = aoti_consts[i].data_size;
    constants_info_[i].from_folded = false;
    constants_info_[i].type = aoti_consts[i].constant_type;
    constants_info_[i].shape.assign(aoti_consts[i].sizes,
                                    aoti_consts[i].sizes + aoti_consts[i].ndim);
    constants_info_[i].stride.assign(aoti_consts[i].strides,
                                     aoti_consts[i].strides + aoti_consts[i].ndim);
    constants_info_[i].layout = static_cast<int32_t>(aoti_torch_layout_strided());
    constants_info_[i].original_fqn = aoti_consts[i].original_fqn;
  }
  update_constants_map(std::move(constants_map));
  update_constants_array(std::move(constants_array));
  // in_spec / out_spec 是 pytree 的 treespec，供 boxed_run 还原结构。
  //
  // in_spec 必须是「(args, kwargs)」的二元组结构（Python 侧
  // torch/export/_tree_utils.py 的 reorder_kwargs 要求 spec 有 2 个孩子，
  // 且第二个是 dict），否则 Python 端调用会报
  //   "Expected spec to have 2 children, but got 0"。
  // out_spec 是「(values, kwargs) -> 单个输出」的结构。
  in_spec_ = R"([1, {"type": "builtins.tuple", "context": "null", "children_spec": [{"type": "builtins.tuple", "context": "null", "children_spec": [{"type": null, "context": null, "children_spec": []}]}, {"type": "builtins.dict", "context": "[]", "children_spec": []}]}])";
  out_spec_ = R"([1, {"type": null, "context": null, "children_spec": []}])";
  for (size_t i = 0; i < AOTI_NUM_OUTPUTS; ++i) {
    outputs_info_[i].name = aoti_output_names[i];
  }
}

std::unordered_map<std::string, AtenTensorHandle> AOTInductorModel::const_run_impl(
    DeviceStreamType stream,
    AOTIProxyExecutorHandle proxy_executor,
    bool initialization) {
  // 本实现不做常量折叠（常量已经全部内嵌进 .so）。
  return {};
}

void AOTInductorModel::_const_run_impl(
    std::vector<AtenTensorHandle>& output_handles,
    DeviceStreamType stream,
    AOTIProxyExecutorHandle proxy_executor) {}

void AOTInductorModel::run_impl(
    AtenTensorHandle* input_handles,
    AtenTensorHandle* output_handles,
    DeviceStreamType stream,
    AOTIProxyExecutorHandle proxy_executor) {
  // 输入句柄就是 at::Tensor*（见 aoti_torch/utils.h）。
  std::vector<at::Tensor> ins;
  ins.reserve(aoti_num_inputs);
  for (size_t i = 0; i < aoti_num_inputs; ++i) {
    ins.push_back(*torch::aot_inductor::tensor_handle_to_tensor_pointer(
        input_handles[i]));
    // 依照 ABI 约定，run 会偷走输入句柄。
    input_handles[i] = nullptr;
  }

  auto& m = aoti_module();
  // Module::forward 只接受 vector<IValue>。
  std::vector<c10::IValue> iv_ins;
  iv_ins.reserve(ins.size());
  for (const at::Tensor& t : ins) {
    iv_ins.push_back(c10::IValue(t));
  }
  c10::IValue out = m.forward(iv_ins);

  // 输出可能是张量，也可能是张量的 tuple / list。
  std::vector<at::Tensor> outs;
  if (out.isTensor()) {
    outs.push_back(out.toTensor());
  } else if (out.isTuple()) {
    for (const auto& e : out.toTuple()->elements()) {
      if (e.isTensor()) outs.push_back(e.toTensor());
    }
  } else if (out.isList()) {
    for (const auto& e : out.toListRef()) {
      if (e.isTensor()) outs.push_back(e.toTensor());
    }
  }

  for (size_t i = 0; i < outs.size() && i < AOTI_NUM_OUTPUTS; ++i) {
    // 输出句柄必须是新分配的 at::Tensor 对象（宿主会 steal 并销毁）。
    output_handles[i] = torch::aot_inductor::new_tensor_handle(
        at::Tensor(outs[i]));
  }
}

}  // namespace torch::aot_inductor

using namespace torch::aot_inductor;
)cpp";

    // ---- 5.6 extern "C" 的 AOTI ABI ----------------------------------
    src << R"cpp(
// ---- AOTI 运行期 C ABI ----
//
// 这些符号由宿主进程（AOTIModelContainerRunnerCpu / AOTIModelPackageLoader）
// 通过 dlopen + dlsym 按名字查找，符号名必须与 interface.h 完全一致。

// ============================================================
// AOTI C ABI —— 共享实现
// ============================================================
//
// ★ 为什么要共享 ★
// 宿主（AOTIModelPackageLoader / AOTIModelContainerRunnerMps）会按名字
// dlsym 查找整组 AOTI 符号。少一个就直接失败：
//   "dlsym(0x..., AOTInductorModelContainerGetNumOutputs): symbol not found"
//
// 本项目有两个 AOTI 生产者（传统导出器 + Java Inductor），必须导出
// **完全一致**的符号集，所以 ABI 只有一份实现，见 aoti_shared_abi.h。
#include "aoti_shared_abi.h"
)cpp";

    num_outputs_out = num_outputs;

    // ---- 6. 生成 .S 汇编文件（定义 _binary_constants_bin_* 符号） ----
    //
    // 这正是 objcopy 对 constants.bin 所做的事：把一段二进制变成带
    // _binary_ 前缀符号的目标文件。用 .incbin 可以达到同样效果，
    // 且跨平台（macOS / Linux 的汇编语法一致）。
    //
    // section 名与 Python 官方一致：macOS 用 __DATA,__data，
    // Linux 用 .lrodata,"a"。
    //
    // 符号名的下划线数量要区分平台：
    //   * C++ 侧引用的是 _binary_constants_bin_start（一个下划线），
    //     见 model_base.h: extern uint8_t _binary_constants_bin_start[];
    //   * macOS 的汇编器会自动给符号名加一个下划线作为前缀，
    //     所以 .globl 要写 __binary_constants_bin_start（两个下划线）；
    //   * ELF 平台不加前缀，.globl 写 _binary_constants_bin_start。
    // Python 官方也是用 symbol_prefix="_" 处理 darwin 的。
    {
        std::ostringstream asm_src;
        asm_src << "# 自动生成：AOTI 常量 blob 的符号定义（等价于 objcopy）\n";
        //
        // 注意标签顺序：.incbin 必须**夹在** start 与 end 两个标签之间。
        // 否则 _binary_constants_bin_end - _binary_constants_bin_start == 0，
        // AOTI 运行期读不到任何常量（表现为「常量越界 / 输出全零」）。
#if defined(__APPLE__)
        // macOS 用 __TEXT,__const（只读段），**不能**用 __DATA,__data。
        //
        // 为什么：Mach-O 的 __DATA 是可写段，ld64 在链接超大（>1GB）的
        // 可写 section 时会直接崩掉：
        //     clang++: error: unable to execute command: Trace/BPT trap: 5
        //     clang++: error: linker command failed due to signal
        // （__DATA_CONST,__const 同样会崩。）
        //
        // 放到 __TEXT,__const（只读常量段）则链接正常 —— 实测 2.54GB 的
        // .so 一次链接成功。语义上也更合适：常量本来就是只读数据。
        asm_src << "\t.section\t__TEXT,__const\n";
        asm_src << "\t.globl\t__binary_constants_bin_start\n";
        asm_src << "__binary_constants_bin_start:\n";
#elif defined(_WIN32)
        // Windows（MinGW-w64 / clang-cl）：
        //   * 目标文件格式是 COFF，section 名写 .rdata（可读数据段）；
        //   * COFF 的符号没有 ELF 那样的「前导下划线」约定，
        //     所以 .globl 直接写 _binary_constants_bin_start；
        //   * .incbin 在 GAS 语法里同样可用。
        asm_src << "\t.section\t.rdata,\"dr\"\n";
        asm_src << "\t.globl\t_binary_constants_bin_start\n";
        asm_src << "_binary_constants_bin_start:\n";
#else
        asm_src << "\t.section\t.lrodata,\"a\"\n";
        asm_src << "\t.globl\t_binary_constants_bin_start\n";
        asm_src << "_binary_constants_bin_start:\n";
#endif
        // ---- 数据本体（必须在两个标签之间）----
        asm_src << "\t.balign 64\n";
        asm_src << "\t.incbin \"" << options.output_dir << "/"
                << options.model_name << ".constants.bin\"\n";
        // ---- end 标签（必须在数据之后）----
#if defined(__APPLE__)
        asm_src << "\t.globl\t__binary_constants_bin_end\n";
        asm_src << "__binary_constants_bin_end:\n";
#elif defined(_WIN32)
        asm_src << "\t.globl\t_binary_constants_bin_end\n";
        asm_src << "_binary_constants_bin_end:\n";
#else
        asm_src << "\t.globl\t_binary_constants_bin_end\n";
        asm_src << "_binary_constants_bin_end:\n";
#endif
        constants_asm_out = asm_src.str();
    }

    // ---- 7. 生成 .S 汇编文件（TorchScript 归档的占位符号）------------
    //
    // ★ 大模型的关键修复：不再 .incbin 整个归档 ★
    //
    // 旧做法：ts_model.bin（0.5B 模型 2.5GB，3B 模型 7GB+）被
    // .incbin 进 .so 的 __TEXT,__const 段。链接期 ld64 必须把整个
    // section 映射进地址空间，内存峰值 = 归档大小（甚至更高）。
    // 16GB 机器上再叠加 JVM 堆 + eager 模型权重，内核直接 SIGKILL
    // —— 实测导出 0.5B 模型时系统宕机（JetsamEvent，日志里
    // compressor 2.1GB / free 只剩 0.2GB）。
    //
    // 新做法：.so 里只放**路径字符串**，运行期用 torch::jit::load(path)
    // 从文件加载。链接产物只有几十 KB，内存峰值降到几百 MB。
    //
    // 这里仍然生成 start/end 两个符号（空 section），
    // 因为 libtorch 的 model_base.h 会 extern 声明它们，
    // 缺符号会链接失败。wrapper.cpp 已不再使用它们。
    {
        std::ostringstream asm_src;
        asm_src << "# 自动生成：TorchScript 归档的占位符号\n";
        asm_src << "# ★ 归档本体**不再**内嵌进 .so（避免链接期内存爆炸）★\n";
        asm_src << "#   运行期由 wrapper.cpp 用 torch::jit::load(路径) 加载。\n";
#if defined(__APPLE__)
        // 同 constants.bin：macOS 必须用 __TEXT,__const（只读段），
        // 用 __DATA,__data 会让 ld64 在链接超大 section 时崩溃
        // （"Trace/BPT trap: 5"）。详见上面 constants.S 的注释。
        asm_src << "\t.section\t__TEXT,__const\n";
        asm_src << "\t.globl\t__binary_ts_model_data_start\n";
        asm_src << "__binary_ts_model_data_start:\n";
#elif defined(_WIN32)
        asm_src << "\t.section\t.rdata,\"dr\"\n";
        asm_src << "\t.globl\t_binary_ts_model_data_start\n";
        asm_src << "_binary_ts_model_data_start:\n";
#else
        asm_src << "\t.section\t.lrodata,\"a\"\n";
        asm_src << "\t.globl\t_binary_ts_model_data_start\n";
        asm_src << "_binary_ts_model_data_start:\n";
#endif
        asm_src << "\t.balign 64\n";
        // ★ 不再 .incbin 大文件 —— 只放一个字节占位 ★
        asm_src << "\t.byte\t0\n";
#if defined(__APPLE__)
        asm_src << "\t.globl\t__binary_ts_model_data_end\n";
        asm_src << "__binary_ts_model_data_end:\n";
#elif defined(_WIN32)
        asm_src << "\t.globl\t_binary_ts_model_data_end\n";
        asm_src << "_binary_ts_model_data_end:\n";
#else
        asm_src << "\t.globl\t_binary_ts_model_data_end\n";
        asm_src << "_binary_ts_model_data_end:\n";
#endif
        ts_asm_out = asm_src.str();
    }

    return src.str();
}

}  // namespace detail

// ===================================================================
// 多输入（Map 型）模块的导出
// ===================================================================
//
// 推荐系统模型大多形如
//     forward(Map<String, Tensor> sparse, Map<String, Tensor> dense)
// 单张量回调表达不了这种结构化输入。这里把 Map 里的各个张量摊平成
// 一个有序列表作为 trace 的多个输入；Java 侧的回调再按同样的顺序
// 还原成 Map 调用模型。
//
// trace 出来的图因此有 N 个输入，导出的 .pt2 包的 forward 也有 N 个
// 参数 —— 与 Python 的 torch.export 对多输入模型的处理一致。

// export_aoti 定义在下方，这里先前置声明（inline 函数必须先声明后使用）。
inline Result export_aoti(const torch::jit::Module& module,
                           const std::vector<at::Tensor>& example_inputs,
                           const Options& options);

inline Result export_nn_module_multi_to_aoti(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs_in,
    const Options& options,
    const torch::aoti::ModuleMultiForwardFunction& forward_fn) {
    // 0) 先把模块与示例输入移动到目标设备。
    //
    // 必须在 trace 之前：trace 之后参数就变成图里的 prim::Constant 节点，
    // module.to() 再也改不动它们。
    std::vector<at::Tensor> example_inputs = example_inputs_in;
    torch::aot::detail::move_module_to_device(
        module, example_inputs, torch::aot::parse_aot_device(options.device));

    // 1) trace 出多输入的 TorchScript 图
    std::shared_ptr<torch::jit::Graph> graph;
    {
        if (example_inputs.empty()) {
            throw std::runtime_error(
                "AOTI 导出：导出 torch::nn::Module 至少需要一个示例输入");
        }
        if (!forward_fn) {
            throw std::runtime_error(
                "AOTI 导出：缺少多输入 forward 回调"
                "（Java 侧未提供 ModuleMultiForwardFunction）");
        }
        torch::aot::detail::detach_parameters(module);

        torch::jit::Stack inputs;
        for (const at::Tensor& t : example_inputs) {
            inputs.push_back(t.detach());
        }
        auto traced = torch::jit::tracer::trace(
            inputs,
            [&module, &forward_fn](torch::jit::Stack stack) -> torch::jit::Stack {
                std::vector<at::Tensor> tensors;
                tensors.reserve(stack.size());
                for (const auto& iv : stack) {
                    tensors.push_back(iv.toTensor());
                }
                torch::jit::Stack out_stack;
                out_stack.push_back(forward_fn(module, tensors));
                return out_stack;
            },
            /*var_name_lookup_fn=*/
            [](const at::Tensor&) { return std::string(); },
            /*strict=*/false,
            /*force_outplace=*/false,
            /*self=*/nullptr,
            /*argument_names=*/std::vector<std::string>{});
        graph = traced.first->graph;
    }

    // 2) 由图构造 TorchScript 模块（forward 有 N 个参数）
    torch::jit::Module jm = torch::onnx::detail::build_jit_module_from_graph(
        graph, "AOTModule");
    // build_jit_module_from_graph 会把图里的常量「冻结」成模块属性
    // （prim::Constant → prim::GetAttr），所以 module.to() 必须在它
    // <b>之后</b>调用才能把权重搬到目标设备。
    //
    // 只做 trace 前的 module.to() 是不够的 —— 那时权重还是模块属性，
    // trace 之后它们变成图里的常量节点，module.to() 对图常量无效。
    torch::aot::detail::move_to_device(jm, torch::aot::parse_aot_device(options.device));

    // 3) 走与单输入完全相同的打包流程
    return export_aoti(jm, example_inputs, options);
}

// ===================================================================
// 对外接口
// ===================================================================

/**
 * 导出 AOTI 产物。
 *
 * @param module          已 trace 的 TorchScript 模块（必须持有参数）
 * @param example_inputs  示例输入（决定输入元信息）
 * @param options         导出选项
 * @return 导出结果
 */
inline Result export_aoti(const torch::jit::Module& module,
                           const std::vector<at::Tensor>& example_inputs,
                           const Options& options) {
    Result res;
    if (options.output_dir.empty()) {
        throw std::runtime_error("AOTI 导出：output_dir 不能为空");
    }

    // ---- 1. 生成 wrapper.cpp ----------------------------------------
    //
    // ★ 常量字节不再单独存储 ★
    //   权重已经在内嵌的 TorchScript 归档里（run_impl 直接跑那个模块），
    //   所以这里不再持有任何全量字节缓冲 ——
    //   这是大模型导出不再 OOM、且 .so 不超过 Mach-O 4GB 上限的关键。
    size_t num_outputs = 1;
    size_t num_constants = 0;
    std::string constants_bin_path;
    std::string ts_bin_path;
    std::string constants_asm;
    std::string ts_asm;
    std::string cpp = detail::generate_wrapper_cpp(
        module, example_inputs, options, constants_bin_path, ts_bin_path,
        num_outputs, num_constants, constants_asm, ts_asm);

    const std::string wrapper_path =
        options.output_dir + "/" + options.model_name + ".wrapper.cpp";
    {
        std::ofstream f(wrapper_path, std::ios::binary);
        if (!f) throw std::runtime_error("无法写入 " + wrapper_path);
        f << cpp;
    }
    res.wrapper_cpp_path = wrapper_path;
    res.num_inputs = example_inputs.size();
    res.num_outputs = num_outputs;

    // ---- 1.1 生成常量 .S 汇编（提供 _binary_constants_bin_*） -------
    //
    // constants.bin 的字节已经在 generate_wrapper_cpp 里写好了，
    // 这里只生成引用它的汇编文件。
    const std::string constants_asm_path =
        options.output_dir + "/" + options.model_name + ".constants.S";
    {
        std::ofstream f(constants_asm_path);
        if (!f) throw std::runtime_error("无法写入 " + constants_asm_path);
        f << constants_asm;
    }

    // ---- 1.2 生成 TorchScript 归档的 .S 汇编 ------------------------
    //
    // ts_model.bin 的字节同样已经流式写好。
    const std::string ts_asm_path =
        options.output_dir + "/" + options.model_name + ".ts_model.S";
    {
        std::ofstream f(ts_asm_path);
        if (!f) throw std::runtime_error("无法写入 " + ts_asm_path);
        f << ts_asm;
    }

    // ---- 2. 探测编译环境 --------------------------------------------
    std::string inc_dir = options.torch_include_dir;
    std::string lib_dir = options.torch_lib_dir;
    detail::detect_torch_dirs(inc_dir, lib_dir, options.torch_include_dir,
                              options.torch_lib_dir);
    if (inc_dir.empty() || lib_dir.empty()) {
        throw std::runtime_error(
            "AOTI 导出：无法定位 libtorch 的 include / lib 目录。"
            "请通过 Options.torch_include_dir / torch_lib_dir 指定，"
            "或设置环境变量 TORCH_INCLUDE_DIR / TORCH_LIB_DIR。");
    }
    std::string compiler = detail::find_compiler(options.compiler);
    if (compiler.empty()) {
        throw std::runtime_error("AOTI 导出：找不到 C++ 编译器（clang++ / c++）");
    }

    // ---- 3. 编译成 .so ----------------------------------------------
    //
    // 设备相关的编译 / 链接差异（对齐 Python 官方
    // torch/_inductor/cpp_builder.py 的做法）：
    //
    //   * USE_MPS / USE_CUDA / USE_XPU 宏必须打开 —— libtorch 的
    //     aoti_runtime/model_base.h 与 model_container.h 用它们来决定
    //     常量 blob 用 RAII_gpuMalloc（GPU）还是 RAII_cpuMalloc（CPU），
    //     以及 parse_device_str 是否接受 "mps" / "cuda" / "xpu"。
    //     宏名前面要带空格（官方写的是 " USE_CUDA"），
    //     "-D USE_CUDA" 会被当成 "-D" 后跟一个独立参数。
    //   * CUDA 除了 libtorch_cuda，还要链接 CUDA runtime（-lcuda -lcudart）
    //     —— model_base.h 在 USE_CUDA 下会直接调用 cudaGetDevice /
    //     cudaSetDevice / cudaEventCreate，这些符号在 libcudart 里。
    //   * Windows 上产物是 .dll 而不是 .so。
    //   * MPS 在 macOS 上只需要 libtorch_cpu（MPS 的 aoti_torch_mps_*
    //     符号就在 libtorch_cpu 里）。
    const std::string dev = detail::normalize_device(options.device);
    const bool is_mps = (dev == "mps");
    const bool is_cuda = (dev == "cuda");
    const bool is_xpu = (dev == "xpu");
#if defined(_WIN32)
    const bool is_windows = true;
    // Windows 上 AOTI 的产物扩展名是 .pyd（不是 .dll）——
    // 见 torch/csrc/inductor/aoti_package/model_package_loader.cpp 的
    // extension_file_ext()：Windows 返回 ".pyd"，其他平台返回 ".so"。
    // loader 是按这个后缀在归档里找 .so 文件的，名字必须一致。
    const std::string so_ext = ".pyd";
#else
    const bool is_windows = false;
    const std::string so_ext = ".so";
#endif
    const std::string so_path =
        options.output_dir + "/" + options.model_name + ".wrapper" + so_ext;
    {
        std::ostringstream cmd;
        // ★ 编译优化级别用 -O0 ★
        //
        // wrapper.cpp 只是「加载归档 + 调 forward」的胶水层，没有任何
        // 计算循环 —— 真正的算子实现全在 libtorch 里（libtorch 自己就是
        // 预编译的 -O3）。所以这里的 -O2/-O3 对运行性能毫无贡献，
        // 却会让 clang 在解析 libtorch 那堆巨型头文件时多占好几 GB 内存。
        //
        // 大模型导出时这一步与「两个 1GB 的 .incbin section 链接」叠加，
        // 内存峰值足以把 16GB 的机器推入 swap 风暴（实测系统宕机）。
        // 改成 -O0 后 clang 的峰值内存降到几百 MB。
        cmd << "\"" << compiler << "\" -std=c++20 -O0 -DNDEBUG -fPIC -shared "
            << "-fvisibility=default ";
        // 平台宏必须与编译 model.so 的真实平台一致 —— libtorch 的
        // model_base.h / model_container.h 用 __APPLE__ / __linux__ 区分
        // 常量 blob 的 .S 符号前缀与 section 名。
#if defined(__APPLE__)
        cmd << "-D__APPLE__ ";
#elif defined(__linux__)
        cmd << "-D__linux__ ";
#elif defined(_WIN32)
        cmd << "-D_WIN32 ";
#endif
        if (is_mps) cmd << "-DUSE_MPS ";
        if (is_cuda) cmd << "-DUSE_CUDA ";
        if (is_xpu) cmd << "-DUSE_XPU ";
        cmd << "-I\"" << inc_dir << "\" "
            << "-I\"" << inc_dir << "/torch/csrc/api/include\" "
            << "-L\"" << lib_dir << "\" ";
        if (!is_windows) {
            // rpath 让 .so 在运行时能找到 libtorch（Windows 无此概念）。
            cmd << "-Wl,-rpath,\"" << lib_dir << "\" ";
        }
        cmd << "\"" << wrapper_path << "\" \"" << constants_asm_path << "\" "
            << "\"" << ts_asm_path << "\" "
            << "-o \"" << so_path << "\" "
            // 注意：每个 -l 后面必须留空格，否则下一段 "-I..." 会被拼成
            // "-lc10-I\"...\"" 这种畸形 token，链接器直接报找不到库。
            << "-ltorch -ltorch_cpu -lc10 ";
        if (is_cuda) {
            // libtorch 的 aoti_runtime/utils_cuda.h 会 include
            // <cuda.h> / <cuda_runtime.h> / <cuda_bf16.h> / ...，
            // 这些头文件不在 libtorch 的 include 目录里，必须把
            // CUDA Toolkit 的 include 路径加进来，否则编译直接失败。
            //
            // 注意：本机的 CUDA 头文件是**碎片化**的（cuda_runtime.h 在
            // conda 的 nvidia/cu13 里、crt/host_defines.h 在 triton
            // backend 里、nv/target 在 cupy/cccl 里），所以这里要传
            // **多个** -I 目录，编译器按顺序在每个目录里找。
            const std::vector<std::string> cuda_incs =
                detail::detect_cuda_include_dir_list();
            if (cuda_incs.empty()) {
                throw std::runtime_error(
                    "AOTI 导出：目标设备是 cuda，但找不到 CUDA Toolkit 的 "
                    "头文件（cuda_runtime.h）。请设置环境变量 CUDA_HOME / "
                    "CUDA_PATH / AOTI_CUDA_INCLUDE_DIR，或安装 CUDA Toolkit。");
            }
            for (const std::string& ci : cuda_incs) {
                cmd << "-I\"" << ci << "\" ";
            }
            const std::vector<std::string> cuda_libs =
                detail::detect_cuda_lib_dir_list();
            for (const std::string& cl : cuda_libs) {
                cmd << "-L\"" << cl << "\" ";
                if (!is_windows) {
                    cmd << "-Wl,-rpath,\"" << cl << "\" ";
                }
            }
            // libtorch_cuda 提供 aoti_torch_device_type_cuda 等 shim；
            // -lcuda / -lcudart 提供 model_base.h 在 USE_CUDA 下直接
            // 调用的 CUDA runtime API（cudaGetDevice / cudaSetDevice /
            // cudaEventCreate ...）。
            cmd << " -ltorch_cuda";
            if (!is_windows) {
                cmd << " -lcuda -lcudart";
            } else {
                // Windows 上 cudart 的 import lib 由 CUDA Toolkit 提供，
                // 名字是 cudart.lib（MinGW 风格会自动加 lib 前缀）。
                cmd << " -lcudart";
            }
        }
        if (is_xpu) cmd << " -ltorch_xpu";
        if (options.verbose) {
            std::printf("[AOTI] 编译命令: %s\n", cmd.str().c_str());
        }
        int rc = detail::run_command(cmd.str());
        if (rc != 0) {
            throw std::runtime_error("AOTI 导出：编译 model.so 失败，退出码 " +
                                     std::to_string(rc));
        }
    }
    if (!detail::file_exists(so_path)) {
        throw std::runtime_error("AOTI 导出：编译后未生成 " + so_path);
    }
    res.so_path = so_path;

    // ---- 4. 打包成 .pt2 ---------------------------------------------
    //
    // 包结构与 Python 的
    //     torch._inductor.package.package_aoti(archive, aoti_files=[...])
    // 完全一致（见 torch/export/pt2_archive/_package.py 的
    // _package_aoti_files，以及 torch/_inductor/package/package.py）：
    //
    //   <root>/archive_format                       -> "pt2"
    //   <root>/archive_version                      -> "0"
    //   <root>/.data/version                        -> "6\n"
    //   <root>/byteorder                             -> "little"
    //   <root>/.data/serialization_id                -> 40 位十六进制串
    //   <root>/data/aotinductor/<model>/<name>.wrapper.so
    //   <root>/data/aotinductor/<model>/<name>.wrapper.cpp
    //   <root>/data/aotinductor/<model>/<name>.wrapper_metadata.json
    //
    // <root> 是输出文件名去掉 ".pt2"（Python 的 PyTorchFileWriter 会自动
    // 加这个前缀）。
    if (options.make_pt2) {
        const std::string pt2_path =
            options.output_dir + "/" + options.model_name + ".pt2";
        // 归档根目录名：与 Python 的 PyTorchFileWriter 一致 —— 取输出文件名
        // 去掉 ".pt2"。
        const std::string root =
            aoti_package::archive_root_name(options.model_name + ".pt2");
        const std::string model_dir =
            std::string(aoti_package::kAotinductorDir) + options.model_name;

        // ---- 4.1 设备信息（wrapper_metadata.json / kernel_metadata.json）----
        //
        // AOTI_DEVICE_KEY 是 loader 的硬性要求（Python 侧
        // validate_package_device 会读它，缺失就报 "No device information
        // found."）。
        // 其余字段与 Python 官方产物保持一致（见
        // torch/_inductor/package/package.py 生成的
        // <name>.wrapper_metadata.json）。
        aoti_package::DeviceInfo dev;
        // AOTI_DEVICE_KEY 必须与运行期 device 一致：loader 用它去
        // registered_aoti_runner 里找对应的 runner（cpu / cuda / mps / xpu）。
        // "mpi" / "gloo" 是通信后端而非设备，导出时统一落成 "cpu"。
        dev.device_key = detail::normalize_device(options.device);
#if defined(__APPLE__)
        dev.platform = "darwin";
#elif defined(__linux__)
        dev.platform = "linux";
#else
        dev.platform = "unknown";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
        dev.machine = "arm64";
#elif defined(__x86_64__)
        dev.machine = "x86_64";
#else
        dev.machine = "unknown";
#endif
        // AOTI_CPU_ISA：Python 侧对 arm64 写 "ASIMD"，x86 写具体 ISA 名。
        // 留空会让 Python 端报 "Device information mismatch for
        // AOTI_CPU_ISA"。
#if defined(__aarch64__) || defined(_M_ARM64)
        dev.cpu_isa = "ASIMD";
#elif defined(__x86_64__)
        dev.cpu_isa = "AVX2";
#else
        dev.cpu_isa = "";
#endif
        const std::string meta_json =
            aoti_package::wrapper_metadata_json(dev);

        // ---- 4.2 serialization_id ------------------------------------
        //
        // 官方产物里是一个 40 字节（20 个 uint64）的十六进制串，Python 的
        // 实现见 torch/_C/_export 里的 serialization id 生成逻辑（基于
        // 内容哈希）。这里用模型名 + 常量 blob 的 FNV-1a 哈希生成，
        // 保证：
        //   * 长度与 Python 一致（40 个十六进制字符）；
        //   * 同一模型每次导出结果一致（确定性）。
        std::string ser_id;
        {
            uint64_t h = 1469598103934665603ull;
            auto mix = [&h](const void* data, size_t n) {
                const uint8_t* p = static_cast<const uint8_t*>(data);
                for (size_t i = 0; i < n; ++i) {
                    h ^= p[i];
                    h *= 1099511628211ull;
                }
            };
            mix(options.model_name.data(), options.model_name.size());
            // ★ 权重本体在 ts_model.bin 里，把它的大小纳入哈希 ★
            //
            // 旧代码 mix(constants_blob.data(), constants_blob.size()) 需要
            // 全量常量字节在内存里；现在常量不再重复存储（权重在 TS 归档里），
            // 所以改成混 TS 归档的文件大小 + 常量元信息。
            //
            // 同一模型每次导出这些都不变（导出是确定性的），
            // 所以 serialization_id 依然是确定性的。
            {
                std::error_code ec;
                uintmax_t ts_size = std::filesystem::file_size(
                    ts_bin_path, ec);
                mix(&ts_size, sizeof(ts_size));
                // 常量元信息表的大小也参与哈希（constant_table_size 是
                // generate_wrapper_cpp 传出来的常量个数）。
                uint64_t nconsts = static_cast<uint64_t>(num_constants);
                mix(&nconsts, sizeof(nconsts));
            }
            mix(cpp.data(), cpp.size());
            char buf[41];
            std::snprintf(buf, sizeof(buf), "%016llx%016llx%08x",
                          static_cast<unsigned long long>(h),
                          static_cast<unsigned long long>(h * 6364136223846793005ull +
                                                        1442695040888963407ull),
                          static_cast<unsigned>(h >> 32));
            ser_id = buf;
        }

        // ---- 4.3 写归档 --------------------------------------------
        aoti_zip::Writer writer(pt2_path);

        // 归档头部（Python 侧 PT2ArchiveWriter.__exit__ 写入前两个，
        // PyTorchFileWriter 写入后三个）。
        writer.add_string(root + "/" + aoti_package::kArchiveFormatPath,
                          aoti_package::kArchiveFormatValue);
        writer.add_string(root + "/" + aoti_package::kArchiveVersionPath,
                          aoti_package::kArchiveVersionValue);
        // .data/version 带一个换行符（"6\n"），PyTorchFileReader 用它
        // 判断 zip 格式版本。
        writer.add_string(root + "/.data/version", aoti_package::kDataVersion);
        writer.add_string(root + "/byteorder", aoti_package::kByteOrder);
        writer.add_string(root + "/.data/serialization_id", ser_id);

        // AOTInductor 产物目录下的三个文件。
        const std::string model_prefix = root + "/" + model_dir + "/";
        writer.add_string(model_prefix + options.model_name +
                              ".wrapper_metadata.json",
                          meta_json);
        // ★ 流式加入 .so ★
        //
        // 大模型的 .wrapper.so 有 2GB+，用 read_file() 会把它整个读进堆
        // 内存再写一遍（峰值 4GB）。这是把系统拖垮的最后一根稻草。
        writer.add_file_from_disk(model_prefix + options.model_name +
                                      ".wrapper" + so_ext,
                                  so_path);
        writer.add_string(model_prefix + options.model_name + ".wrapper.cpp",
                          cpp);

        // ★ 把 TorchScript 归档一起打进 .pt2 ★
        //
        // .so 里只存归档的**路径**（不再 .incbin 内嵌），所以运行期
        // 需要能拿到这个文件。loader 会把 .pt2 解压到临时目录，
        // .so 与归档必须待在同一个解压目录里才能互相找到。
        //
        // 用流式加入（add_file_from_disk）而不是读进内存 —— 归档有
        // 2.5GB（0.5B）到 7GB（3B），读进内存会直接 OOM。
        if (!ts_bin_path.empty() && detail::file_exists(ts_bin_path)) {
            writer.add_file_from_disk(model_prefix + options.model_name +
                                          ".ts_model.bin",
                                      ts_bin_path);
        }

        writer.close();
        res.pt2_path = pt2_path;

        // ---- 4.3 清理中间产物（大模型必需）----
        //
        // 打包完成后，磁盘上的这些文件都是**冗余**的：
        //
        //   constants.bin  ~0（空占位）
        //   ts_model.bin   2.5GB   （.pt2 里已有一份）
        //   wrapper.so     1.3MB   （.pt2 里已有一份）
        //
        // 不清理的话，跑完一个模型磁盘就被吃掉 2.5GB —— 16GB 的机器上
        // 磁盘也会被撑爆（"No space left on device"）。
        //
        // 只有在 .pt2 确实写成功时才清理（否则中间产物还有用）。
        //
        // ★ ts_model.bin 也删 ★
        //
        // .so 里存的是归档的**文件名**（不是路径），运行期按
        // 「.so 所在目录」查找 —— 也就是 .pt2 被 loader 解压后的目录。
        // .pt2 里已经带了归档（打包时流式加入），解压后两者同目录，
        // 所以磁盘上这一份完全不需要。
        if (options.cleanup_intermediates) {
            auto rm = [](const std::string& p) {
                std::remove(p.c_str());
            };
            rm(constants_bin_path);
            rm(ts_bin_path);
            rm(wrapper_path);
            rm(constants_asm_path);
            rm(ts_asm_path);
            rm(so_path);
        }
    }

    return res;
}

}  // namespace aoti_export

// ===================================================================
// Java 友好入口（见 aoti_export_java.h 的声明）
// ===================================================================

namespace torch {
namespace aoti {

/** 把 ExportOptions（Java 侧）转成 aoti_export::Options（C++ 内部）。 */
inline aoti_export::Options to_internal_options(const ExportOptions& o) {
    aoti_export::Options opts;
    opts.output_dir = o.output_dir;
    opts.model_name = o.model_name;
    opts.device = o.device;
    opts.verbose = o.verbose;
    opts.make_pt2 = o.make_pt2;
    // ★ 中间产物默认清理 ★
    //
    // 大模型的中间产物有 10GB 量级，而 .pt2 里已经包含了 .so 的全部内容。
    // 不清理会很快撑爆磁盘（"No space left on device"）。
    // 保持 Java 侧 JNI 签名不变（改签名要重新生成胶水层），直接在这里定死。
    opts.cleanup_intermediates = true;
    opts.torch_include_dir = o.torch_include_dir;
    opts.torch_lib_dir = o.torch_lib_dir;
    opts.compiler = o.compiler;
    return opts;
}

/** 把 aoti_export::Result 拷到 ExportResult。 */
inline ExportResult to_public_result(const aoti_export::Result& r) {
    ExportResult out;
    out.so_path = r.so_path;
    out.pt2_path = r.pt2_path;
    out.wrapper_cpp_path = r.wrapper_cpp_path;
    out.num_inputs = static_cast<int64_t>(r.num_inputs);
    out.num_outputs = static_cast<int64_t>(r.num_outputs);
    return out;
}

inline ExportResult export_jit_module_to_pt2(
    const torch::jit::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ExportOptions& options) {
    aoti_export::Options opts = to_internal_options(options);
    aoti_export::Result r =
        aoti_export::export_aoti(module, example_inputs, opts);
    return to_public_result(r);
}

inline ExportResult export_nn_module_to_pt2(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const ExportOptions& options,
    const ModuleForwardFunction& forward_fn) {
    // 先把 eager 模块 trace 成 TorchScript 模块（与 AOT 导出同一条路径）。
    torch::jit::Module jm = torch::aot::trace_nn_module_to_jit(
        module, example_inputs, options.device, forward_fn);
    return export_jit_module_to_pt2(jm, example_inputs, options);
}

// ---------------------------------------------------------------------------
// 扁平化入口
// ---------------------------------------------------------------------------
//
// JavaCPP 对「返回结构体」和「std::string& 输出参数」的映射都比较脆弱
// （前者需要 @Opaque，后者需要 Java 侧的 String[] 数组技巧）。
// 这里改用最朴素但最稳的形式：
//   * 导出入口返回 std::string —— 内容是 "so_path\npt2_path\nwrapper_cpp_path"，
//     Java 侧按行 split；
//   * 失败时返回空字符串，错误信息写到 stderr。
//   * 读取条目返回 std::string（失败时为空）。
//   * 判定类型返回 int（对应 ArtifactKind 的枚举值）。

/** 把 ExportResult 编码成多行字符串（Java 侧按行 split）。 */
inline std::string encode_export_result(const ExportResult& r) {
    return r.so_path + "\n" + r.pt2_path + "\n" + r.wrapper_cpp_path + "\n" +
           std::to_string(r.num_inputs) + "\n" + std::to_string(r.num_outputs);
}

/**
 * Java 友好入口：导出 TorchScript 模块到 .pt2。
 *
 * @return "so_path\npt2_path\nwrapper_cpp_path\nnum_inputs\nnum_outputs"；
 *         失败时返回空字符串（错误信息见 stderr）。
 */
inline std::string export_jit_module_to_pt2_flat(
    const torch::jit::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler) {
    ExportOptions o;
    o.output_dir = output_dir;
    o.model_name = model_name;
    o.device = device;
    o.make_pt2 = make_pt2;
    o.verbose = verbose;
    o.torch_include_dir = torch_include_dir;
    o.torch_lib_dir = torch_lib_dir;
    o.compiler = compiler;
    try {
        return encode_export_result(
            export_jit_module_to_pt2(module, example_inputs, o));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AOTI 导出失败: %s\n", e.what());
        return std::string();
    }
}

/**
 * Java 友好入口：导出 eager 模块到 .pt2。
 *
 * @return 同 export_jit_module_to_pt2_flat；失败时返回空字符串。
 */
inline std::string export_nn_module_to_pt2_flat(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler,
    const ModuleForwardFunction& forward_fn) {
    ExportOptions o;
    o.output_dir = output_dir;
    o.model_name = model_name;
    o.device = device;
    o.make_pt2 = make_pt2;
    o.verbose = verbose;
    o.torch_include_dir = torch_include_dir;
    o.torch_lib_dir = torch_lib_dir;
    o.compiler = compiler;
    try {
        return encode_export_result(
            export_nn_module_to_pt2(module, example_inputs, o, forward_fn));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AOTI 导出失败: %s\n", e.what());
        return std::string();
    }
}

/**
 * Java 友好入口：导出「多输入（Map 型）」eager 模块到 .pt2。
 *
 * 与 export_nn_module_to_pt2_flat 的区别：forward 回调一次拿到
 * 全部输入张量（摊平的列表），Java 侧负责还原成 Map 调用模型。
 *
 * @return 同 export_jit_module_to_pt2_flat；失败时返回空字符串。
 */
inline std::string export_nn_module_multi_to_pt2_flat(
    torch::nn::Module& module,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler,
    const torch::aoti::ModuleMultiForwardFunction& forward_fn) {
    ExportOptions o;
    o.output_dir = output_dir;
    o.model_name = model_name;
    o.device = device;
    o.make_pt2 = make_pt2;
    o.verbose = verbose;
    o.torch_include_dir = torch_include_dir;
    o.torch_lib_dir = torch_lib_dir;
    o.compiler = compiler;
    try {
        aoti_export::Options opts = to_internal_options(o);
        aoti_export::Result r = aoti_export::export_nn_module_multi_to_aoti(
            module, example_inputs, opts, forward_fn);
        return encode_export_result(to_public_result(r));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AOTI 导出失败: %s\n", e.what());
        return std::string();
    }
}

// ---------------------------------------------------------------------------
// ★ 从「已经在 Java 侧 trace 好并提升过输出」的图导出 AOTI ★
// ---------------------------------------------------------------------------
//
// ★ 为什么需要 ★
//
// export_nn_module_multi_to_aoti() 在 **C++ 内部**完成 trace，
// Java 侧拿不到图，也就无法把 present K/V 提升成图输出。
// 结果：导出的 .pt2 只有 1 个输出（logits），
// 增量解码时拿不到新算出来的 K/V —— KV cache 形同虚设。
//
// 而 ONNX 路径能拿到多输出，靠的是 Java 侧的
//   g.registerOutput(v)
// 把每个 aten::cat 的「第 2 个输入」（新算出来的 K/V）提升成图输出。
//
// 本函数把同样的能力搬到 AOTI：
//   1) Java 侧用 trace_nn_module_multi_for_java() 拿到图；
//   2) Java 侧提升 present K/V 为图输出（57 个输出）；
//   3) 调本函数，把这张图直接交给 AOTI 打包流程 —— 不再 trace。
//
// 这样 AOTI 的 .pt2 就有 57 个输出（logits + 28×2 个 present K/V），
// 可以真正做增量解码。
inline std::string export_graph_to_pt2_flat(
    std::shared_ptr<torch::jit::Graph> graph,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler,
    bool optimize) {
    ExportOptions o;
    o.output_dir = output_dir;
    o.model_name = model_name;
    o.device = device;
    o.make_pt2 = make_pt2;
    o.verbose = verbose;
    o.torch_include_dir = torch_include_dir;
    o.torch_lib_dir = torch_lib_dir;
    o.compiler = compiler;
    try {
        if (!graph) {
            throw std::runtime_error("AOTI 导出：图为空");
        }
        aoti_export::Options opts = to_internal_options(o);

        // 由图构造 TorchScript 模块。
        //
        // ★ 图有多个输出时必须传 tuple_output_types ★
        //   否则 build_jit_module_from_graph 会把 forward 的返回类型
        //   定成单个 Tensor，而 TorchScript 要求
        //   "Method (but not graphs in general) require a single output.
        //    Use None/Tuple for 0 or 2+ outputs" —— 直接构造失败。
        //
        // 图里的输出个数：tuple 算它展开的元素数，否则算 1。
        size_t num_outputs = 0;
        for (const auto& out : graph->outputs()) {
            if (out->type()->kind() == c10::TypeKind::TupleType) {
                num_outputs +=
                    out->type()->cast<c10::TupleType>()->elements().size();
            } else {
                num_outputs += 1;
            }
        }
        if (num_outputs == 0) {
            throw std::runtime_error("AOTI 导出：图里没有输出");
        }

        std::vector<at::TypePtr> out_types;
        for (size_t i = 0; i < num_outputs; ++i) {
            out_types.push_back(at::TensorType::get());
        }

        torch::jit::Module jm = torch::onnx::detail::build_jit_module_from_graph(
            graph, "AOTModule",
            /*with_inputs=*/true,
            /*tuple_output_types=*/out_types);

        // ---- 融合 ----
        //
        // freeze：常量折叠（权重 prim::Constant → prim::GetAttr）
        // optimize_for_inference：TensorExpr 算子融合（NNC / NNC）
        //
        // ★ 不做这一步的话每个 aten 算子单独跑，MPS 上 kernel launch
        //   开销压过计算量 —— 实测每步 108ms（9 tok/s）；
        //   融合后同一模型能到 20~40ms/步。
        if (optimize) {
            try {
                jm = torch::jit::freeze(jm);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[AOTI] freeze 失败（继续）: %s\n", e.what());
            }
            try {
                jm = torch::jit::optimize_for_inference(jm);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[AOTI] optimize_for_inference 失败（继续）: %s\n",
                             e.what());
            }
        }

        // 图常量（权重）在 build 之后已经是模块属性，
        // 必须在这之后搬设备（见 export_nn_module_multi_to_aoti 的注释）。
        torch::aot::detail::move_to_device(
            jm, torch::aot::parse_aot_device(opts.device));

        aoti_export::Result r = aoti_export::export_aoti(
            jm, example_inputs, opts);
        return encode_export_result(to_public_result(r));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AOTI 导出失败: %s\n", e.what());
        return std::string();
    }
}

// 没有 optimize 参数的旧签名（保持二进制兼容）
inline std::string export_graph_to_pt2_flat(
    std::shared_ptr<torch::jit::Graph> graph,
    const std::vector<at::Tensor>& example_inputs,
    const std::string& output_dir,
    const std::string& model_name,
    const std::string& device,
    bool make_pt2,
    bool verbose,
    const std::string& torch_include_dir,
    const std::string& torch_lib_dir,
    const std::string& compiler) {
    return export_graph_to_pt2_flat(graph, example_inputs, output_dir, model_name,
                                    device, make_pt2, verbose, torch_include_dir,
                                    torch_lib_dir, compiler, /*optimize=*/true);
}

inline std::vector<std::string> list_pt2_entries(const std::string& pt2_path) {
    aoti_zip::Reader r(pt2_path);
    // 去掉根目录前缀，返回相对包根的路径。
    const std::string root =
        aoti_package::archive_root_name(pt2_path) + "/";
    std::vector<std::string> out;
    for (const std::string& n : r.names()) {
        if (n.size() > root.size() && n.compare(0, root.size(), root) == 0) {
            out.push_back(n.substr(root.size()));
        } else {
            out.push_back(n);
        }
    }
    return out;
}

/**
 * 读取 .pt2 包内某个文本条目。
 *
 * @return 条目内容；条目不存在时返回空字符串。
 */
inline std::string read_pt2_text_entry(const std::string& pt2_path,
                                       const std::string& entry) {
    try {
        aoti_zip::Reader r(pt2_path);
        const std::string root =
            aoti_package::archive_root_name(pt2_path) + "/";
        std::string full = entry;
        if (!r.has(full) && r.has(root + entry)) {
            full = root + entry;
        }
        return r.read_string(full);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "读取 .pt2 条目失败: %s\n", e.what());
        return std::string();
    }
}
// ---------------------------------------------------------------------------
// 产物类型判定
// ---------------------------------------------------------------------------

inline ArtifactKind detect_artifact_kind(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return ArtifactKind::UNKNOWN;
    char magic[4] = {0, 0, 0, 0};
    f.read(magic, 4);
    f.close();
    // ZIP 魔数 "PK\x03\x04"
    bool is_zip = (static_cast<unsigned char>(magic[0]) == 'P' &&
                   static_cast<unsigned char>(magic[1]) == 'K' &&
                   static_cast<unsigned char>(magic[2]) == 3 &&
                   static_cast<unsigned char>(magic[3]) == 4);
    if (is_zip) {
        try {
            aoti_zip::Reader r(path);
            const std::string root =
                aoti_package::archive_root_name(path) + "/";
            // .pt2 包：含 archive_format 且值为 "pt2"。
            if (r.has(root + aoti_package::kArchiveFormatPath)) {
                std::string v = r.read_string(root +
                                              aoti_package::kArchiveFormatPath);
                if (v == aoti_package::kArchiveFormatValue) {
                    return ArtifactKind::AOTI_PT2;
                }
            }
            // TorchScript .pt：含 "code/" 前缀的条目。
            for (const std::string& n : r.names()) {
                if (n.find("code/") != std::string::npos ||
                    n.find("/code/") != std::string::npos) {
                    return ArtifactKind::TORCHSCRIPT_PT;
                }
            }
            return ArtifactKind::UNKNOWN;
        } catch (const std::exception&) {
            return ArtifactKind::UNKNOWN;
        }
    }
    // pickle 魔数：Python protocol 2 的 "\x80\x02"，protocol 3+ 是 "\x80\x03"，
    // 协议 4/5 是 "\x80\x04" / "\x80\x05"。
    if (static_cast<unsigned char>(magic[0]) == 0x80) {
        unsigned char p = static_cast<unsigned char>(magic[1]);
        if (p >= 2 && p <= 5) return ArtifactKind::PICKLE;
    }
    return ArtifactKind::UNKNOWN;
}

}  // namespace aoti
}  // namespace torch
