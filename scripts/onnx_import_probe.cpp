// 探针：直接调用自研 ONNX→ATen 导入器，定位失败原因。
//
// 用法：
//   bash scripts/build_proto.sh scripts/onnx_import_probe.cpp /tmp/onnx_import_probe
//   /tmp/onnx_import_probe <model.onnx> [model.onnx ...]
#include "onnx_import_impl.h"

#include <iostream>

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        std::string path = argv[i];
        std::string tag = path.substr(path.find_last_of('/') + 1);
        try {
            auto m = torch::onnx::load_onnx_module(path);
            std::cout << "[通过] " << tag << std::endl;
        } catch (const std::exception& e) {
            std::cout << "[失败] " << path << "  " << e.what() << std::endl;
        }
    }
    return 0;
}
