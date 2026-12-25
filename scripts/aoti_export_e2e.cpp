// AOTI 导出端到端校验程序（C++ 侧）。
//
// 用法: aoti_export_e2e <输出目录>
//
// 1) 用纯 C++ 的 AOTI 导出器把一个 TorchScript 模块导出成 .pt2 包；
// 2) 打印包内条目清单，以及各文本条目内容；
// 3) 直接 dlopen 编译出来的 .so，调用 AOTI 的 C ABI 推理；
// 4) 把参考输入输出写成 .npy，供 Python 侧交叉验证。
#include "aoti_export_impl.h"
#include "aoti_package_format.h"
#include "jit_module_from_graph.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/ir/ir.h>

#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// 直接用 JIT Graph API 造一个模块：
//   forward(x) = relu( (x * 2 + 1) @ W^T )
// 这样能同时覆盖常量（权重）打包、逐元素算子和矩阵乘。
//
// 走 tracer 的原因是：libtorch 里没有 libtorch_python 的
// torch::jit::compile / ScriptModule，纯 C++ 只能用 tracer 录图，
// 再用 jit_module_from_graph.h 把它包成 Module。
torch::jit::Module build_model(int64_t in_dim, int64_t out_dim) {
    at::Tensor w = torch::ones({out_dim, in_dim}, torch::kFloat32);
    at::Tensor example = torch::zeros({1, in_dim}, torch::kFloat32);

    // 用 tracer 录一段 forward。
    // torch::jit::tracer::trace(输入栈, 被追踪的 lambda, 变量名查找)
    torch::jit::Stack stack({example});
    // 权重是一个「真正的常量」：在 trace 过程中被捕获成图里的
    // prim::Constant 节点，导出时会进 constants blob。
    at::Tensor weight = at::ones({out_dim, in_dim}, at::kFloat);
    auto traced = torch::jit::tracer::trace(
        stack,
        [weight](torch::jit::Stack in) -> torch::jit::Stack {
            auto x = in[0].toTensor();
            auto y = torch::relu(
                torch::matmul(torch::add(torch::mul(x, 2.0), 1.0),
                              torch::t(weight)));
            return torch::jit::Stack({y});
        },
        [](const at::Tensor& v) { return std::string("v"); });
    auto g = traced.first->graph;
    return torch::onnx::detail::build_jit_module_from_graph(
        g, "DemoModel", /*with_inputs=*/true);
}

void write_npy(const std::string& path, const at::Tensor& t) {
    // 手写一个最小的 .npy v1.0 文件（row-major，float32）。
    std::vector<int64_t> shape = t.sizes().vec();
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    const at::Tensor ct = t.contiguous().to(at::kFloat);

    std::ostringstream hdr;
    hdr << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i) hdr << ", ";
        hdr << shape[i];
    }
    hdr << "), }";
    std::string header = hdr.str();
    // 总头长度必须是 64 的倍数（对齐要求），magic 之后 10 字节前缀。
    size_t prefix = 10;
    size_t total = prefix + header.size() + 1;
    size_t pad = (64 - total % 64) % 64;
    header.append(pad, ' ');
    header.push_back('\n');

    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY", 6);
    unsigned char ver[2] = {1, 0};
    f.write(reinterpret_cast<char*>(ver), 2);
    unsigned short hlen = static_cast<unsigned short>(header.size());
    f.write(reinterpret_cast<char*>(&hlen), 2);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(ct.data_ptr<float>()),
            static_cast<std::streamsize>(n * 4));
}

// AOTI 的 C ABI（见生成的 wrapper.cpp）：
//   AOTIRuntimeError AOTInductorModelContainerCreateWithDevice(
//       AOTInductorModelContainerHandle* handle, size_t num_models,
//       const char* device_str, const char* cubin_dir);
//   AOTIRuntimeError AOTInductorModelContainerRun(
//       AOTInductorModelContainerHandle handle,
//       AtenTensorHandle* input_handles, size_t num_inputs,
//       AtenTensorHandle* output_handles, size_t num_outputs,
//       AOTInductorStreamHandle stream,
//       AOTIProxyExecutorHandle proxy_executor);
// 其中 AtenTensorHandle 就是 at::Tensor*。
using CreateFn = int (*)(void**, size_t, const char*, const char*);
using RunFn = int (*)(void*, at::Tensor**, size_t, at::Tensor**, size_t, void*, void*);

}  // namespace

int main(int argc, char** argv) {
    const std::string out_dir = argc > 1 ? argv[1] : "/tmp/aoti_e2e";
    const std::string model_name = "aoti_demo";

    try {
        // ---- 1. 构造并导出 -----------------------------------------
        const int64_t in_dim = 4;
        const int64_t out_dim = 3;
        auto scripted = build_model(in_dim, out_dim);

        at::Tensor example = torch::arange(1.0, 1.0 + 2 * in_dim, at::kFloat)
                                 .reshape({2, in_dim});

        torch::aoti::ExportOptions opt;
        opt.output_dir = out_dir;
        opt.model_name = model_name;
        opt.device = "cpu";
        opt.verbose = true;

        std::cout << "=== 1. C++ 导出 .pt2 ===" << std::endl;
        auto res = torch::aoti::export_jit_module_to_pt2(
            scripted, {example}, opt);
        std::cout << "so_path   = " << res.so_path << std::endl;
        std::cout << "pt2_path  = " << res.pt2_path << std::endl;
        std::cout << "cpp_path  = " << res.wrapper_cpp_path << std::endl;

        // ---- 2. 列出包内条目 ---------------------------------------
        std::cout << "\n=== 2. .pt2 包内条目 ===" << std::endl;
        for (const auto& e : torch::aoti::list_pt2_entries(res.pt2_path)) {
            std::cout << "  " << e << std::endl;
        }

        // ---- 3. 打印关键元数据 -------------------------------------
        std::cout << "\n=== 3. 元数据 ===" << std::endl;
        for (const char* key : {"archive_format", "archive_version",
                                ".data/version", "byteorder",
                                ".data/serialization_id"}) {
            std::string v = torch::aoti::read_pt2_text_entry(res.pt2_path, key);
            std::cout << "  " << key << " = [" << v << "]" << std::endl;
        }
        std::string meta = torch::aoti::read_pt2_text_entry(
            res.pt2_path,
            "data/aotinductor/" + model_name + "/" + model_name +
                ".wrapper_metadata.json");
        std::cout << "  wrapper_metadata.json = " << meta << std::endl;

        // ---- 4. dlopen .so 并调 AOTI C ABI 推理 --------------------
        std::cout << "\n=== 4. dlopen .so + AOTI C ABI 推理 ===" << std::endl;
        void* handle = dlopen(res.so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            throw std::runtime_error(
                std::string("dlopen 失败: ") + dlerror());
        }
        auto create_fn = reinterpret_cast<CreateFn>(
            dlsym(handle, "AOTInductorModelContainerCreateWithDevice"));
        auto run_fn = reinterpret_cast<RunFn>(
            dlsym(handle, "AOTInductorModelContainerRun"));
        if (!create_fn || !run_fn) {
            throw std::runtime_error(
                std::string("dlsym 失败: ") + dlerror());
        }
        void* container = nullptr;
        int rc = create_fn(&container, /*num_models=*/1, "cpu", nullptr);
        if (rc != 0) {
            throw std::runtime_error(
                "AOTInductorModelContainerCreateWithDevice 失败: " +
                std::to_string(rc));
        }
        // 输入句柄是 at::Tensor*（不是裸 data_ptr）。
        // 输入句柄必须用 new 分配：AOTI 运行期会 steal 并 delete 它们。
        at::Tensor* in_handle = new at::Tensor(x.clone());
        at::Tensor* inputs[1] = {in_handle};
        at::Tensor* out_handle = new at::Tensor();
        at::Tensor* outputs[1] = {out_handle};
        rc = run_fn(container, inputs, 1, outputs, 1, nullptr, nullptr);
        if (rc != 0) {
            throw std::runtime_error(
                "AOTInductorModelContainerRun 失败: " + std::to_string(rc));
        }
        at::Tensor out = *out_handle;
        delete out_handle;
        std::cout << "  输出形状: ";
        for (auto d : out.sizes()) std::cout << d << " ";
        std::cout << std::endl;
        std::cout << "  输出值: " << out << std::endl;

        // 期望值：w 全 1，out_dim=3, in_dim=4
        at::Tensor expected = torch::zeros({2, out_dim}, torch::kFloat32);
        for (int64_t r = 0; r < 2; r++) {
            double s = 0;
            for (int64_t c = 0; c < in_dim; c++) {
                s += static_cast<double>(
                    example[r][c].item<float>() * 2.0f + 1.0f);
            }
            for (int64_t c = 0; c < out_dim; c++) expected[r][c] = s;
        }
        double worst = 0;
        for (int64_t r = 0; r < 2; r++) {
            for (int64_t c = 0; c < out_dim; c++) {
                double d = std::fabs(static_cast<double>(
                    out[r][c].item<float>()) -
                    static_cast<double>(expected[r][c].item<float>()));
                if (d > worst) worst = d;
            }
        }
        std::cout << "  与期望最大偏差: " << worst << std::endl;
        if (worst > 1e-4) {
            std::cout << "FAIL 推理结果不正确" << std::endl;
            return 1;
        }

        // ---- 5. 导出参考文件供 Python 交叉验证 --------------------
        write_npy(out_dir + "/input.npy", example);
        write_npy(out_dir + "/expected.npy", expected);
        write_npy(out_dir + "/cpp_output.npy", out);
        std::cout << "\n参考文件已写入 " << out_dir << "/*.npy" << std::endl;
        std::cout << "PASS" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cout << "FAIL 异常: " << e.what() << std::endl;
        return 1;
    }
}
