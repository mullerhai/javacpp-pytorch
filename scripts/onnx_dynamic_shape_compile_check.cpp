// 编译检查：验证 onnx_aten_converter.h / onnx_export_impl.h 的动态形状改动能编译。
#include "onnx_export_java.h"

#include <iostream>

int main() {
  // 只做语法/链接检查，不实际导出。
  torch::onnx::ExportOptions o;
  o.opset_version = 17;
  o.dynamic_seq_dim = 1;
  o.dynamic_seq_value = 7;
  o.dynamic_seq_input = "input_ids";
  std::cout << "OK extra=" << o.extraInt("dynamic_seq_dim", -1) << std::endl;
  return 0;
}
