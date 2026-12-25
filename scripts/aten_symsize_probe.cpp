// 验证：在 ATen 图层面产生符号尺寸（aten::size）节点，
// 从而让 ONNX 导出生成 Shape+Gather 动态形状，而不是烘焙常量。
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/nn/module.h>
#include <ATen/ops/sym_size.h>
#include <ATen/ops/sym_numel.h>
#include <ATen/ops/size.h>
#include <iostream>
#include <vector>

static void dump(const char* title,
                 const std::function<torch::jit::Stack(torch::jit::Stack)>& fn) {
  torch::jit::Stack inputs;
  inputs.push_back(torch::zeros({1, 7, 4}));
  auto traced = torch::jit::tracer::trace(
      inputs, fn,
      [](const torch::Tensor&) { return std::string(); },
      false, false, nullptr, std::vector<std::string>{});
  std::cout << "=== " << title << " ===\n";
  std::cout << traced.first->graph->toString() << std::endl;
}

int main() {
  try {
    // 方案 A：sym_size（符号）
    dump("sym_size 方案", [](torch::jit::Stack stack) -> torch::jit::Stack {
      auto t = stack[0].toTensor();
      auto b = at::__dispatch_sym_size(t, 0);
      auto s = at::__dispatch_sym_size(t, 1);
      c10::SymIntArrayRef shape{b, s, 2, 2};
      auto out = t.view_symint(shape);
      torch::jit::Stack res;
      res.push_back(out);
      return res;
    });

    // 方案 B：size()（具体值，对照组）
    dump("size() 方案（对照）", [](torch::jit::Stack stack) -> torch::jit::Stack {
      auto t = stack[0].toTensor();
      int64_t b = t.size(0);
      int64_t s = t.size(1);
      auto out = t.view({b, s, 2, 2});
      torch::jit::Stack res;
      res.push_back(out);
      return res;
    });

    // 方案 C：aten::size dispatch 版（Python x.shape[0] 走的就是这条路）
    dump("aten::size dispatch 方案", [](torch::jit::Stack stack) -> torch::jit::Stack {
      auto t = stack[0].toTensor();
      int64_t d0 = 0, d1 = 1;
      // 直接走 dispatch，这样 tracer 会把它记成 aten::size 节点。
      auto b = at::__dispatch_size(t, d0);
      auto s = at::__dispatch_size(t, d1);
      auto out = t.view({b, s, 2, 2});
      torch::jit::Stack res;
      res.push_back(out);
      return res;
    });
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << typeid(e).name() << ": " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
