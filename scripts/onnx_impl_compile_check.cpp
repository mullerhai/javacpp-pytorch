// 编译检查：确保 onnx_export_impl.h / aot_export_impl.h 里的新函数能通过编译。
#include "onnx_export_impl.h"
#include "aot_export_impl.h"

#include <iostream>

int main() {
    std::cout << "编译通过" << std::endl;
    return 0;
}
