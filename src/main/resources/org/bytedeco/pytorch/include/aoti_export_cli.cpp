/*
 * AOTI 导出器（独立 C++ 可执行文件）。
 *
 * ★ 为什么需要独立可执行文件 ★
 *   项目里预编译的 libjnitorch.dylib 是**旧版本**的 AOTI 导出实现：
 *     - 它把权重字节写进 constants.bin（include_weights=true），
 *       0.6B 模型的 constants.bin 有 1.5GB；
 *     - 加上 ts_model.bin 1.5GB + .so，链接/打包阶段内存峰值 3GB+，
 *       16GB 机器上直接被内核 SIGKILL。
 *   而 src/main/resources/.../aoti_export_impl.h 里已经是新实现
 *   （include_weights=false，constants.bin 为空占位，权重只在
 *   ts_model.bin 里存一份），且它还正确处理了
 *   _binary_constants_bin_start/_end 这两个必须由 .so 自己提供的符号
 *   （用 .S 汇编 + .incbin）。
 *   但重编 libjnitorch.dylib 需要完整 Maven 离线构建。
 *
 *   所以：本程序**直接 include 项目自己的 aoti_export_impl.h**，
 *   把导出逻辑编成一个独立小程序，由 Java 侧通过 ProcessBuilder 调用。
 *   好处：
 *     - 用的就是项目最新的实现（不重复实现、不走样）；
 *     - 不需要重编 30MB 的 libjnitorch.dylib；
 *     - 导出进程与 JVM 进程内存隔离，峰值不叠加。
 *
 * 用法：
 *   aoti_export_cli <jit_module.pt> <out_dir> <model_name> <device>
 *
 * 输入是 torch::jit::save 出来的 TorchScript 归档（Java 侧导出），
 * 本程序负责：
 *   1. 载入归档；
 *   2. 生成 wrapper.cpp + 常量 .S 汇编 + TorchScript .S 汇编；
 *   3. clang++ 编成 .so（-DUSE_MPS / -DUSE_CUDA / -DUSE_XPU）；
 *   4. 打包成 .pt2（ZIP 容器，含 metadata + .so + 归档）。
 */
#include <torch/script.h>

#include "aoti_export_impl.h"

#include <ATen/ATen.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

static std::string normalize_device(const std::string& name) {
    std::string n;
    for (char c : name) n.push_back(static_cast<char>(::tolower(c)));
    size_t colon = n.find(':');
    if (colon != std::string::npos) n = n.substr(0, colon);
    if (n == "cpu" || n == "mpi" || n == "gloo") return "cpu";
    if (n == "mps" || n == "metal") return "mps";
    if (n == "cuda" || n == "gpu" || n == "nvidia") return "cuda";
    if (n == "xpu") return "xpu";
    return n;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "用法: aoti_export_cli <jit.pt> <out_dir> <model_name> <device>\n";
        return 2;
    }
    const std::string jit_path = argv[1];
    const std::string out_dir = argv[2];
    const std::string model_name = argv[3];
    const std::string dev = normalize_device(argv[4]);

    // libtorch 的 include / lib 目录：优先环境变量，其次默认 conda 路径。
    std::string torch_home;
    if (const char* env = std::getenv("TORCH_HOME")) {
        if (*env) torch_home = env;
    }
    if (torch_home.empty()) {
        torch_home = "/Users/muller/miniconda3/lib/python3.13/site-packages/torch";
    }
    const std::string inc_dir = torch_home + "/include";
    const std::string lib_dir = torch_home + "/lib";

    if (dev == "mps" && !at::hasMPS()) {
        std::cerr << "[AOTI-CLI] libtorch 无 MPS 支持\n";
        return 3;
    }
    if (dev == "cuda" && !at::hasCUDA()) {
        std::cerr << "[AOTI-CLI] libtorch 无 CUDA 支持\n";
        return 3;
    }

    fs::create_directories(out_dir);

    try {
        std::cerr << "[AOTI-CLI] 载入归档 " << jit_path << "\n";
        torch::jit::Module m = torch::jit::load(jit_path);
        m.eval();

        // 示例输入：1 x T 的 token id（Long）。真实形状由图里的动态表达式
        // 决定（aten::size(input, 1)），这里只用于确定输入元信息。
        auto graph = m.get_method("forward").graph();
        at::DeviceType dt = at::kCPU;
        if (dev == "mps") dt = at::kMPS;
        else if (dev == "cuda") dt = at::kCUDA;

        std::vector<at::Tensor> example_inputs;
        int64_t seq = 3;
        {
            // 尽量从图的输入类型里推断 seq_len（默认 3）。
            for (const auto& in : graph->inputs()) {
                if (in->type()->kind() != c10::TypeKind::TensorType) continue;
                auto pt = in->type()->cast<c10::TensorType>();
                auto tsizes = pt->sizes();
                if (tsizes.size() == 2 && tsizes[1].has_value()) {
                    seq = *tsizes[1];
                }
                break;
            }
        }
        std::cerr << "[AOTI-CLI] 示例输入 seq_len=" << seq << " device=" << dev << "\n";
        example_inputs.push_back(
                at::zeros({1, seq}, at::TensorOptions().dtype(at::kLong).device(dt)));

        torch::aoti::ExportOptions opts;
        opts.output_dir = out_dir;
        opts.model_name = model_name;
        opts.device = dev;
        opts.verbose = true;
        opts.make_pt2 = true;
        opts.torch_include_dir = inc_dir;
        opts.torch_lib_dir = lib_dir;

        torch::aoti::ExportResult r =
                torch::aoti::export_jit_module_to_pt2(m, example_inputs, opts);

        std::cerr << "[AOTI-CLI] 完成\n";
        std::cerr << "[AOTI-CLI] so   = " << r.so_path << "\n";
        std::cerr << "[AOTI-CLI] pt2  = " << r.pt2_path << "\n";
        std::cerr << "[AOTI-CLI] cpp  = " << r.wrapper_cpp_path << "\n";
        std::cerr << "[AOTI-CLI] in/out = " << r.num_inputs << "/" << r.num_outputs << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[AOTI-CLI] 失败: " << e.what() << "\n";
        return 1;
    }
}
