// 探针：确认几个关键 ATen schema 的**精确签名**（决定实现能否动态）。
//
// 重点问题：
//   1) aten::reshape 是否接受「张量形状」？决定能否做完全动态的形状运算。
//   2) aten::index 对 0 维 / 1 维 / 多维 indices 的输出形状。
//   3) aten::slice / aten::cat / aten::_shape_as_tensor 的签名。
//   4) aten::index 用 [None]*axis + [idx] 能否把 idx 作用到第 axis 维。
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>
#include <torch/csrc/jit/api/compilation_unit.h>

#include <iostream>

using namespace torch::jit;

static void show(const char* op) {
    for (auto& o : getAllOperatorsFor(Symbol::aten(op))) {
        if (o->schema().overload_name().rfind("out", 0) == 0) continue;
        std::cout << "    " << o->schema() << std::endl;
    }
}

static void show_prim(const char* op) {
    for (auto& o : getAllOperatorsFor(Symbol::prim(op))) {
        std::cout << "    " << o->schema() << std::endl;
    }
}

int main() {
    std::cout << "=== schemas ===" << std::endl;
    for (const char* op : {"reshape", "view", "index", "slice", "cat",
                           "_shape_as_tensor", "tile", "layer_norm", "to",
                           "unsqueeze", "squeeze", "expand", "size",
                           "repeat_interleave", "where", "lt", "add"}) {
        std::cout << "  aten::" << op << std::endl;
        show(op);
    }
    std::cout << "  prim::device" << std::endl;
    show_prim("device");
    std::cout << "  prim::ListConstruct" << std::endl;
    show_prim("ListConstruct");
    std::cout << "  prim::Constant" << std::endl;
    show_prim("Constant");
    return 0;
}
