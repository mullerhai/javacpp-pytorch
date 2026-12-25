// Standalone prototype: validate that a pure C++ (no Python) ONNX export
// works using libtorch_cpu's export_onnx().
//
// Strategy under test:
//   1. Build a Graph whose nodes are ONNX-kind symbols (Symbol::onnx("Add")).
//   2. Call torch::jit::export_onnx(graph, initializers, opset, dynamic_axes, ...)
//   3. Serialize with torch::jit::serialize_model_proto_to_string()
//   4. Write out so it can be inspected with an ONNX parser.

#include <torch/script.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/csrc/onnx/onnx.h>

#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace torch::jit;

static c10::TensorTypePtr f32Type(std::vector<int64_t> sizes) {
  return c10::TensorType::createContiguous(
      at::kFloat, at::Device(at::kCPU), at::IntArrayRef(sizes));
}

int main() {
  try {
    auto graph = std::make_shared<Graph>();

    // Graph inputs. "w" is an initializer (a weight), "x" is a real input.
    Value* x = graph->addInput("x");
    x->setType(f32Type({1, 2}));
    Value* w = graph->addInput("w");
    w->setType(f32Type({2, 2}));

    // y = Add(x, w)
    Node* add = graph->create(Symbol::onnx("Add"), {x, w});
    add->output()->setType(f32Type({1, 2}));
    graph->insertNode(add);
    graph->registerOutput(add->output());

    std::cout << "=== graph ===\n" << graph->toString() << "\n";

    std::map<std::string, at::Tensor> initializers;
    initializers["w"] = at::ones({2, 2}, at::TensorOptions().dtype(at::kFloat));

    auto result = export_onnx(
        graph,
        initializers,
        17,   // opset version
        {},    // dynamic axes
        false, // defer weight export
        torch::onnx::OperatorExportTypes::ONNX,
        true,  // strip doc string
        true,  // keep initializers as inputs
        {},    // custom opsets
        true,  // add node names
        false, // use external data
        "",    // onnx file path
        {});   // node attr to name

    auto proto = std::get<0>(result);
    std::cout << "proto ptr: " << (proto ? "OK" : "NULL") << "\n";

    std::string bytes = serialize_model_proto_to_string(proto);
    std::cout << "serialized bytes: " << bytes.size() << "\n";

    FILE* f = fopen("/tmp/proto_test.onnx", "wb");
    fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
    std::cout << "wrote /tmp/proto_test.onnx\n";

    std::cout << "=== pretty ===\n"
              << pretty_print_onnx(graph, initializers, 17, false) << "\n";

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "EXCEPTION: " << e.what() << "\n";
    return 1;
  }
}
