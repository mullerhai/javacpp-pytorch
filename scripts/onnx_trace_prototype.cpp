// Prototype 4: trace a realistic model and dump node/constant structure so the
// ATen->ONNX converter table can be designed against real data.
#include <torch/script.h>
#include <torch/nn.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>

#include <iostream>
#include <vector>

using namespace torch::jit;

int main() {
  try {
    struct Net : public torch::nn::Module {
      torch::nn::Conv2d conv{torch::nn::Conv2dOptions(3, 8, 3)};
      torch::nn::BatchNorm2d bn{torch::nn::BatchNorm2dOptions(8)};
      torch::nn::ReLU relu;
      torch::nn::MaxPool2d pool{torch::nn::MaxPool2dOptions(2)};
      torch::nn::Linear fc{torch::nn::LinearOptions(8 * 3 * 3, 5)};
      Net() {
        register_module("conv", conv);
        register_module("bn", bn);
        register_module("relu", relu);
        register_module("pool", pool);
        register_module("fc", fc);
      }
      torch::Tensor forward(torch::Tensor x) {
        auto y = conv(x);
        y = bn(y);
        y = relu(y);
        y = pool(y);
        y = y.flatten(1);
        return fc(y);
      }
    };

    Net m;
    for (auto& p : m.parameters()) p.set_requires_grad(false);

    Stack inputs;
    inputs.push_back(at::ones({1, 3, 8, 8}));

    auto res = tracer::trace(
        inputs,
        [&](Stack stack) -> Stack {
          Stack s;
          s.push_back(m.forward(stack[0].toTensor()));
          return s;
        },
        [](const at::Tensor& var) { return std::string(); },
        false, false, nullptr, std::vector<std::string>{});

    auto g = res.first->graph;
    std::cout << "=== traced graph ===\n" << g->toString() << "\n\n";

    // Dump each node with its inputs classified.
    for (const Node* n : g->nodes()) {
      std::cout << "NODE " << n->kind().toUnqualString()
                << " (" << n->kind().ns().toUnqualString() << ")";
      std::cout << "  inputs=[";
      for (const Value* in : n->inputs()) {
        const Node* prod = in->node();
        std::cout << in->debugName() << "<-";
        if (prod->kind() == prim::Constant) {
          std::cout << "CONST(";
          auto k = prod->kindOfS("value");
          if (k == AttributeKind::i) std::cout << "int " << prod->i(c10::attr::value);
          else if (k == AttributeKind::is) {
            std::cout << "ints[";
            for (auto v : prod->is(c10::attr::value)) std::cout << v << ",";
            std::cout << "]";
          } else if (k == AttributeKind::f) std::cout << "float";
          else if (k == AttributeKind::fs) std::cout << "floats";
          else if (k == AttributeKind::t) {
            auto t = prod->t(c10::attr::value);
            std::cout << "tensor[" << t.sizes() << "]";
          } else std::cout << "kind" << (int)k;
          std::cout << ")";
        } else {
          std::cout << prod->kind().toUnqualString();
        }
        std::cout << "; ";
      }
      std::cout << "]  outputs=[";
      for (const Value* o : n->outputs()) std::cout << o->debugName() << "; ";
      std::cout << "]\n";
      for (const auto& an : n->attributeNames()) {
        std::cout << "     attr " << an.toUnqualString() << " kind=" << (int)n->kindOf(an) << "\n";
      }
    }
    return 0;
  } catch (const c10::Error& e) {
    std::cerr << "C10 ERROR: " << e.what() << "\n";
    return 1;
  }
}
