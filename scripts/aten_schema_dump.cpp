// 导出 libtorch 全部算子 schema 到文本文件，作为 ONNX->ATen 映射的权威参考。
//
// 用法: aten_schema_dump <outfile>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/runtime/operator.h>

#include <fstream>
#include <iostream>
#include <set>

using namespace torch::jit;

int main(int argc, char** argv) {
    std::string out = argc > 1 ? argv[1] : "/tmp/aten_schemas.txt";
    std::ofstream f(out);
    if (!f) {
        std::cerr << "cannot open " << out << std::endl;
        return 1;
    }
    std::set<std::string> seen;
    for (auto& op : getAllOperators()) {
        const FunctionSchema& s = op->schema();
        std::string key = s.name();
        if (!s.overload_name().empty()) key += "." + s.overload_name();
        if (!seen.insert(key).second) continue;
        f << key << "\t" << s << "\n";
    }
    std::cerr << "wrote " << seen.size() << " schemas to " << out << std::endl;
    return 0;
}
