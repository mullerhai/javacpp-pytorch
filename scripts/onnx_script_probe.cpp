// 调试：脚本化一个带参数的 nn::Module，检查 forward 图里参数的表达形式。
#include <torch/csrc/api/include/torch/jit.h>
#include <torch/script.h>
#include <torch/nn.h>

#include <iostream>

struct Net : public torch::nn::Module {
  torch::nn::Linear fc{torch::nn::LinearOptions(4, 3)};
  Net() { register_module("fc", fc); }
  torch::Tensor forward_tensor(const torch::Tensor& x) override { return fc(x); }
};

int main() {
  try {
    Net m;
    auto sm = torch::jit::script(m);
    auto g = sm.get_method("forward").graph();
    std::cout << "=== 脚本化后的图 ===\n" << g->toString() << std::endl;
    std::cout << "=== 属性 ===\n";
    for (auto& kv : sm.named_parameters()) {
      std::cout << "  参数 " << kv.key() << " 形状 " << kv.value().sizes() << std::endl;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "异常: " << e.what() << "\n";
    return 1;
  }
}
