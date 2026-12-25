/*
 * 探针：验证 libtorch 的 export_onnx(use_external_data_format=true) 到底
 * 会不会自己把权重写到外部文件里，以及文件叫什么名字。
 *
 * 结论决定我们是否需要在 C++ 侧自己实现 external data 写出。
 */
#include "onnx_export_java.h"

#include <iostream>
#include <string>
#include <sys/stat.h>

using namespace torch::onnx;

static bool exists(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0;
}

int main(int argc, char** argv) {
  std::string base = argc > 1 ? argv[1] : "/tmp/extdata/probe";
  ::mkdir("/tmp/extdata", 0755);

  const int64_t K = 64, N = 64;
  at::Tensor W = at::zeros({K, N}, at::kFloat);

  auto g = std::make_shared<torch::jit::Graph>();
  {
    torch::jit::Value* xv = g->addInput("x");
    xv->setType(c10::TensorType::create(
        at::kFloat, at::Device(at::kCPU), /*rank=*/2, /*requires_grad=*/false));
    auto* cn = g->create(torch::jit::prim::Constant);
    cn->t_(c10::attr::value, W);
    g->block()->appendNode(cn);    auto op = c10::Dispatcher::singleton()
                  .findSchemaOrThrow("aten::matmul", "")
                  .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
    auto* mn = g->create(torch::jit::NodeKind(c10::Symbol::fromQualString(op.schema().name())));
    mn->addInput(xv);
    mn->addInput(cn->output());
    g->block()->appendNode(mn);
    g->registerOutput(mn->output());
    mn->output()->setDebugName("y");
  }

  // 先用我们自己的转换器把 ATen 图变成 ONNX 图（onnx::MatMul 等），
  // 因为 libtorch 自带的 ONNX 导出器不认识 aten::matmul。
  ExportOptions opt;
  opt.opset_version = 17;
  opt.input_names = {"x"};
  opt.output_names = {"y"};
  opt.keep_initializers_as_inputs = false;

  ConversionResult conv = convert_aten_to_onnx(
      g, opt.input_names, opt.output_names, {}, opt.opset_version,
      -1, -1, "", 0, 32, true, 4);

  for (int mode = 0; mode < 2; mode++) {
    auto result = torch::jit::export_onnx(
        conv.graph, conv.initializers, 17, {},
        /*defer_weight_export=*/false,
        torch::onnx::OperatorExportTypes::ONNX,
        /*strip_doc_string=*/true,
        /*keep_initializers_as_inputs=*/false,
        {},
        /*add_node_names=*/true,
        /*use_external_data_format=*/(mode == 1),
        /*onnx_file_path=*/(mode == 1 ? base + ".onnx" : std::string()),
        {});
    auto proto = std::get<0>(result);
    std::string bytes = torch::jit::serialize_model_proto_to_string(proto);
    std::cout << "mode=" << (mode == 1 ? "external" : "inline")
              << " proto bytes=" << bytes.size() << std::endl;
    for (const std::string& cand : {base + ".onnx", base + ".onnx.data",
                                    base + ".data", base + ".weights"}) {
      std::cout << "   exists " << cand << " = " << exists(cand) << std::endl;
    }
  }
  return 0;
}
