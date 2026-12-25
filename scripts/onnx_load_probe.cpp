// ONNX 加载验证（纯 C++）。
#include "onnx_import_java.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " <model.onnx>\n";
        return 1;
    }
    try {
        torch::jit::Module m = torch::onnx::load_onnx_module(argv[1]);
        std::cout << "ONNX -> JitModule 成功\n";
        std::cout << "参数个数: " << m.named_parameters().size() << "\n";
        try {
            torch::nn::Module w = torch::onnx::load_onnx_weights_as_module(argv[1]);
            std::cout << "ONNX -> nn.Module 成功, 参数个数: "
                      << w.named_parameters(/*recurse=*/true).size() << "\n";
        } catch (const std::exception& e) {
            std::string msg = e.what();
            size_t p = msg.find("\nframe #0");
            if (p != std::string::npos) msg = msg.substr(0, p);
            std::cout << "ONNX -> nn.Module 失败: " << msg << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cerr << "异常: " << msg << "\n";
        return 1;
    }
}
