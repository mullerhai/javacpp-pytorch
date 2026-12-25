// 探针：在 C++ tracer 下，验证哪种写法能留下「运行期」的形状信息。
//
// 目标：TorchScript（JIT 归档）里 aten::view 的目标形状不能烘焙
// trace 时的序列长度，否则换一个长度的 prompt 就崩：
//   "shape '[1, 7, 14, 64]' is invalid for input of size 25984"
//
// 候选：
//   A) at::Tensor::size(int)         —— eager 快捷方式，tracer 不记录
//   B) at::_ops::size_int::call(...)  —— 走 dispatcher，可能被 tracer 记录
//
// 若 B 能记录 aten::size 节点，那么 Java 侧的 Tensor.size(int)
// 就可以在 tracer 下改走这条路，从而与 Python 完全对齐，
// 序列长度天然是动态的（不需要任何图改写）。
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/nn/module.h>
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
        dump("A) at::Tensor::size(int)", [](torch::jit::Stack stack) -> torch::jit::Stack {
            auto t = stack[0].toTensor();
            int64_t b = t.size(0);
            int64_t s = t.size(1);
            auto out = t.view({b, s, 2, 2});
            torch::jit::Stack res;
            res.push_back(out);
            return res;
        });

        dump("B) at::_ops::size_int::call",
             [](torch::jit::Stack stack) -> torch::jit::Stack {
                 auto t = stack[0].toTensor();
                 auto b = at::_ops::size_int::call(t, 0);
                 auto s = at::_ops::size_int::call(t, 1);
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
