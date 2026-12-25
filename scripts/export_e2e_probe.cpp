// 端到端验证（纯 C++）：
//   1) eager 模块 -> TorchScript 模块 -> ONNX 字节
//   2) eager 模块 -> AOT 文件（.pt / .ptm）
//   3) TorchScript 模块 -> ONNX 字节（走 prim::GetAttr 路径）
// 产物交给 Python 的 torch.jit.load / onnx.checker 验证。
#include "onnx_export_impl.h"
#include "aot_export_impl.h"

#include <torch/nn.h>

#include <iostream>
#include <string>
#include <vector>

using torch::onnx::ModuleForwardFunction;

namespace {

// 模拟 Java 侧的 forward 回调：分派到具体类型的 forward。
ModuleForwardFunction make_forward_fn(torch::nn::Module& m) {
    return [&m](torch::nn::Module& mod, at::Tensor& input) -> at::Tensor {
        // 这里用 dynamic_cast 模拟 Java 侧的 recoverTyped。
        if (auto* seq = dynamic_cast<torch::nn::SequentialImpl*>(&mod)) {
            return seq->forward(input);
        }
        return mod.forward(input);
    };
}
void write_file(const std::string& path, const std::vector<char>& bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("打不开 " + path);
    fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
}

}  // namespace

int main() {
    try {
        torch::nn::Sequential seq(
            torch::nn::Linear(8, 16),
            torch::nn::ReLU(),
            torch::nn::Linear(16, 4));
        for (auto& p : seq->parameters()) p.set_requires_grad(false);

        torch::nn::Module& mod = *seq;
        auto forward_fn = make_forward_fn(mod);
        std::vector<at::Tensor> inputs{at::ones({2, 8})};

        // --- 1) eager -> ONNX ---
        auto onnx_bytes = torch::onnx::export_nn_module_to_bytes(
            mod, inputs, 17, {"input"}, {"output"}, "",
            true, false, true, true, true, false, forward_fn);
        write_file("/tmp/probe_eager.onnx", onnx_bytes);
        std::cout << "eager -> ONNX: " << onnx_bytes.size() << " 字节\n";

        // --- 2) eager -> TorchScript -> ONNX（走 prim::GetAttr 路径）---
        auto jit = torch::onnx::make_jit_module_from_nn_module(
            mod, inputs, "Net", forward_fn);
        std::cout << "TorchScript 模块创建成功\n";

        auto jit_onnx = torch::onnx::export_jit_module_to_bytes(
            jit, inputs, 17, {"input"}, {"output"}, "",
            true, false, true, true, true, false);
        write_file("/tmp/probe_jit.onnx", jit_onnx);
        std::cout << "JitModule -> ONNX: " << jit_onnx.size() << " 字节\n";

        // --- 3) TorchScript -> .pt ---
        torch::jit::save_jit_module(jit, "/tmp/probe_jit.pt");
        std::cout << "TorchScript -> /tmp/probe_jit.pt 完成\n";

        // --- 4) eager -> AOT .pt / .ptm ---
        auto n1 = torch::aot::export_nn_module_to_aot(
            mod, inputs, "/tmp/probe_aot.pt", "cpu",
            true, false, false, false, forward_fn);
        std::cout << "AOT .pt: " << n1 << " 字节\n";

        auto n2 = torch::aot::export_nn_module_to_aot(
            mod, inputs, "/tmp/probe_aot.ptm", "cpu",
            true, false, true, false, forward_fn);
        std::cout << "AOT .ptm: " << n2 << " 字节\n";

        // --- 5) TorchScript -> AOT ---
        auto n3 = torch::aot::export_jit_module_to_aot(
            jit, "/tmp/probe_jit_aot.pt", "cpu", true, false, false, false);
        std::cout << "AOT(JitModule): " << n3 << " 字节\n";

        return 0;
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cerr << "异常: " << msg << "\n";
        return 1;
    }
}
