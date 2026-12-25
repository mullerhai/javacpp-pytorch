// 纯 C++ ONNX 导出全流程测试原型。
#include "onnx_export_impl.h"

#include <torch/csrc/api/include/torch/jit.h>
#include <torch/script.h>
#include <torch/nn.h>

#include <cstdio>
#include <iostream>
#include <vector>

using namespace torch::onnx;

static void write_file(const std::string& path, const std::string& bytes) {
  FILE* f = fopen(path.c_str(), "wb");
  fwrite(bytes.data(), 1, bytes.size(), f);
  fclose(f);
  std::cout << "已写入 " << path << "（" << bytes.size() << " 字节）" << std::endl;
}

static std::string to_string(const std::vector<char>& v) {
  return std::string(v.begin(), v.end());
}

struct Net : public torch::nn::Module {
  torch::nn::Conv2d conv{torch::nn::Conv2dOptions(3, 8, 3)};
  torch::nn::BatchNorm2d bn{torch::nn::BatchNorm2dOptions(8)};
  torch::nn::ReLU relu;
  torch::nn::MaxPool2d pool{torch::nn::MaxPool2dOptions(2)};
  torch::nn::Linear fc{torch::nn::LinearOptions(8 * 3 * 3, 5)};
  torch::nn::LogSoftmax lsm{torch::nn::LogSoftmaxOptions(1)};
  Net() {
    register_module("conv", conv);
    register_module("bn", bn);
    register_module("relu", relu);
    register_module("pool", pool);
    register_module("fc", fc);
    register_module("lsm", lsm);
  }
  // 本项目的 libtorch 头文件把 Module::forward 改成了一组非虚函数
  // shim，真正的虚函数叫 forward_tensor（见 pytorch-javacpp-headers.patch）。
  torch::Tensor forward_tensor(const torch::Tensor& x) override {
    auto y = conv(x);
    y = bn(y);
    y = relu(y);
    y = pool(y);
    y = y.flatten(1);
    y = fc(y);
    return lsm(y);
  }
};

int main() {
  try {
    // ---------------------------------------------------------------
    // 1. eager torch::nn::Module 导出
    // ---------------------------------------------------------------
    Net m;
    std::vector<at::Tensor> inputs;
    inputs.push_back(at::ones({1, 3, 8, 8}));

    std::vector<char> bytes = export_nn_module_to_bytes(
        m, inputs, 17, {"input"}, {"output"}, "", true, true, true, true,
        false, true);
    write_file("/tmp/net.onnx", to_string(bytes));
    torch::jit::check_onnx_proto(to_string(bytes));
    std::cout << "eager Module 的 ONNX 校验通过" << std::endl;

    // ---------------------------------------------------------------
    // 2. TorchScript 模块导出
    // ---------------------------------------------------------------
    auto cu = torch::jit::compile(R"JIT(
      def forward(self, x: Tensor) -> Tensor:
        return torch.relu(x) + 1.0
    )JIT");

    // 把 forward 函数包装成一个 torch::jit::Module。
    auto type = c10::ClassType::create(
        c10::QualifiedName("OnnxTestModule"), cu, /*is_module=*/true);
    type->addMethod(&cu->get_function(c10::QualifiedName("forward")));
    torch::jit::Module scripted(cu, type);

    std::vector<at::Tensor> i2{at::ones({2, 3})};
    std::vector<char> b2 = export_jit_module_to_bytes(
        scripted, i2, 17, {"x"}, {"y"}, "", true, true, true, true, false,
        true);
    write_file("/tmp/scripted.onnx", to_string(b2));
    torch::jit::check_onnx_proto(to_string(b2));
    std::cout << "TorchScript Module 的 ONNX 校验通过" << std::endl;

    std::cout << "全部通过" << std::endl;
    return 0;
  } catch (const c10::Error& e) {
    std::cerr << "C10 错误: " << e.what() << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "异常 [" << typeid(e).name() << "]: " << e.what() << "\n";
    return 1;
  }
}
