// 查询 ATen 算子注册表：给定一批基名，打印所有匹配的 schema。
//
//   usage: aten_schema_dump probe <name1> [name2 ...]
//
// 用途：为 ONNX -> ATen 的映射挑出真实存在的 schema，避免写出
// 「图上看着对、运行时找不到算子」的映射。
#include <torch/csrc/jit/frontend/operator.h>
#include <torch/csrc/jit/ir/ir.h>

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string> want;
    for (int i = 1; i < argc; i++) want.push_back(argv[i]);

    torch::jit::schema_parser parser;
    for (auto& kv : torch::jit::getAllOperatorsFor(
             torch::jit::Symbol::fromQualString("aten"))) {
        (void)kv;
    }
    // 直接遍历注册表。
    for (const auto& op : torch::jit::getAllOperatorsFor(
             torch::jit::Symbol::fromQualString("aten"))) {
        for (const auto& s : op->overload_schemas()) {
            std::string n = s.name();
            // 只保留 "aten::base" 或 "aten::base.overload"
            size_t p = n.find("::");
            std::string base = n.substr(p + 2);
            std::string bare = base;
            size_t d = bare.find('.');
            if (d != std::string::npos) bare = bare.substr(0, d);
            for (const auto& w : want) {
                if (bare == w || base == w) {
                    std::cout << s << "\n";
                    break;
                }
            }
        }
    }
    return 0;
}
