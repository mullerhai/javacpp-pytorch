/*
 * int4（MatMulNBits）量化导出的**独立验证程序**。
 *
 * 目的：在重建 JNI glue 之前，先用纯 C++ 验证我们的量化实现是否与
 * ONNX Runtime 官方量化器（MatMul4BitsQuantizer）产生**数值等价**的
 * 结果 —— 因为我们手写了打包布局（高 4 位在前、scale 的扁平索引等），
 * 必须逐位对齐才能被 ORT 的 MatMulNBits kernel 正确反量化。
 *
 * 做法：
 *   1. 构造一个小 MatMul 图（B 是 [K, N] 常量），走我们的转换器
 *      + export_onnx，启用 quant_bits=4。
 *   2. 用 Python 的官方量化器对**同一个** B 做量化，导出参考张量。
 *   3. 比较两边的 B_q（uint8 打包）、B_scales（float32）、
 *      以及 MatMulNBits 节点的属性（K/N/block_size/bits/accuracy_level）。
 *   4. 再用 ORT（Python）分别跑两个模型，比对输出数值。
 *
 * 用法：
 *   ./scripts/build_proto.sh scripts/verify_int4_quant.cpp /tmp/vint4
 *   /tmp/vint4 /tmp/int4_cpp.onnx
 *   python3 scripts/verify_int4_quant.py /tmp/int4_cpp.onnx
 */
#include "onnx_export_java.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace torch::onnx;

int main(int argc, char** argv) {
  std::string out = argc > 1 ? argv[1] : "/tmp/int4_cpp.onnx";

  // ---- 构造一个「权重是常量」的图 ----------------------------------
  // 用一个内联 ATen 图：x: [M, K] @ W: [K, N] -> y
  //
  // 直接构造 ATen 图比走 TorchScript 更可控：权重是一个 prim::Constant
  // 张量，转换器会把它提升成 initializer。
  const int64_t K = 64, N = 8;
  const int64_t block = 32;

  std::mt19937 rng(1234);
  std::normal_distribution<float> dist(0.0f, 0.1f);

  at::Tensor W = at::zeros({K, N}, at::kFloat);
  {
    auto acc = W.accessor<float, 2>();
    for (int64_t i = 0; i < K; ++i)
      for (int64_t j = 0; j < N; ++j) acc[i][j] = dist(rng);
  }

  auto g = std::make_shared<torch::jit::Graph>();
  {
    // x: [M, K]
    torch::jit::Value* xv = g->addInput("x");
    xv->setType(c10::TensorType::create(
        at::kFloat, at::Device(at::kCPU), /*rank=*/2, /*requires_grad=*/false));
    // W 作为常量：prim::Constant[value=<Tensor>]
    //
    // 必须 appendNode 到 block 里，否则转换器的阶段 A（扫描 block 节点）
    // 看不到它，W 就不会被提升成 initializer，MatMul 的输入解析也会失败。
    auto* cn = g->create(torch::jit::prim::Constant);
    cn->t_(c10::attr::value, W);
    g->block()->appendNode(cn);
    torch::jit::Value* wv = cn->output();
    // y = matmul(x, W)
    //
    // at::matmul 是函数重载集，不能直接当 NodeKind 用。走 dispatcher
    // 拿到 "aten::matmul" 这个 schema 名，再交给 Graph::create。
    auto op = c10::Dispatcher::singleton()
                  .findSchemaOrThrow("aten::matmul", "")
                  .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
    std::string op_name = op.schema().name();
    auto* mn = g->create(torch::jit::NodeKind(c10::Symbol::fromQualString(op_name)));
    mn->addInput(xv);
    mn->addInput(wv);
    // 挂在 block 末尾，并把输出登记为图输出。
    g->block()->appendNode(mn);
    g->registerOutput(mn->output());
    mn->output()->setDebugName("y");
  }

  ExportOptions opt;
  opt.opset_version = 21;  // MatMulNBits 需要 opset 21+
  opt.input_names = {"x"};
  opt.output_names = {"y"};
  opt.export_params = true;
  opt.keep_initializers_as_inputs = false;
  opt.do_constant_folding = true;
  opt.quant_bits = 4;
  opt.quant_block_size = block;
  opt.quant_symmetric = true;
  opt.quant_accuracy_level = 4;

  ConversionResult conv = convert_aten_to_onnx(g, opt.input_names, opt.output_names,
                                                {}, opt.opset_version,
                                                -1, -1, "",
                                                opt.quant_bits, opt.quant_block_size,
                                                opt.quant_symmetric, opt.quant_accuracy_level);

  std::cerr << "[verify] 转换后的图:\n" << conv.graph->toString() << std::endl;

  auto result = torch::jit::export_onnx(
      conv.graph, conv.initializers, opt.opset_version, opt.dynamic_axes,
      false, torch::onnx::OperatorExportTypes::ONNX, false,
      opt.keep_initializers_as_inputs, opt.custom_opsets, true,
      opt.use_external_data_format, opt.onnx_file_path, {});

  auto proto = std::get<0>(result);
  if (!proto) {
    std::cerr << "[verify] export_onnx 没返回模型" << std::endl;
    return 1;
  }
  std::string bytes = torch::jit::serialize_model_proto_to_string(proto);
  {
    std::ofstream f(out, std::ios::binary);
    f.write(bytes.data(), (std::streamsize)bytes.size());
  }
  std::cerr << "[verify] 写出 " << out << " (" << bytes.size() << " 字节)" << std::endl;

  // ---- 同时把原始权重 dump 出来，供 Python 端做参考量化 -------------
  {
    std::ofstream f("/tmp/int4_ref_weight.bin", std::ios::binary);
    f.write((const char*)W.data_ptr<float>(), W.numel() * sizeof(float));
    std::cerr << "[verify] 参考权重已写出 /tmp/int4_ref_weight.bin ("
              << K << "x" << N << ")" << std::endl;
  }
  return 0;
}
