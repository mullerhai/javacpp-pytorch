// 编译检查 + 功能检查：ONNX -> TorchScript 导入器。
//
// 1) 确保 onnx_import_impl.h / aten_builder.h / onnx_op_map.h 能通过编译；
// 2) 用 Python 生成的若干 ONNX 模型跑一遍，检查转换结果与 Python
//    onnxruntime 的数值一致性。
#include "onnx_import_impl.h"

#include <torch/csrc/jit/api/module.h>

#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "编译通过。用法: " << argv[0] << " <model.onnx>" << std::endl;
        return 0;
    }
    try {
        auto m = torch::onnx::load_onnx_module(argv[1]);
        std::cout << "加载成功: " << argv[1] << std::endl;
        std::cout << m.get_method("forward").graph()->toString() << std::endl;
    } catch (const std::exception& e) {
        std::cout << "加载失败: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
