// Dump the ATen graph produced by tracing an eager nn::Module.
#include <torch/script.h>
#include <torch/nn.h>
#include <torch/csrc/jit/frontend/tracer.h>

#include <iostream>
#include <vector>

using namespace torch::nn;

struct Net : public torch::nn::Module {
  Conv2d conv{Conv2dOptions(3, 8, 3)};
  BatchNorm2d bn{BatchNorm2dOptions(8)};
  ReLU relu;
  MaxPool2d pool{MaxPool2dOptions(2)};
  Linear fc{LinearOptions(8 * 3 * 3, 5)};
  LogSoftmax lsm{LogSoftmaxOptions(1)};
  Net() {
    register_module("conv", conv);
    register_module("bn", bn);
    register_module("relu", relu);
    register_module("pool", pool);
    register_module("fc", fc);
    register_module("lsm", lsm);
  }
  torch::Tensor forward(torch::Tensor x) {
    auto y = conv(x);
    y = bn(y);
    y = relu(y);
    y = pool(y);
    y = y.flatten(1);
    y = fc(y);
    return lsm(y);
  }
};

int main() {
  Net m;
  auto params = m.named_parameters(true);
  for (size_t i = 0; i < params.size(); ++i) params[i].value().set_requires_grad(false);
  auto bufs = m.named_buffers(true);
  for (size_t i = 0; i < bufs.size(); ++i) bufs[i].value().set_requires_grad(false);

  torch::jit::Stack inputs;
  inputs.push_back(at::ones({1, 3, 8, 8}));

  auto traced = torch::jit::tracer::trace(
      inputs,
      [&m](torch::jit::Stack stack) -> torch::jit::Stack {
        torch::jit::Stack out;
        out.push_back(m.forward(stack[0].toTensor()));
        return out;
      },
      [](const at::Tensor&) { return std::string(); },
      false, false, nullptr, std::vector<std::string>{});

  std::cout << traced.first->graph->toString() << std::endl;

  // Detailed dump: kinds, inputs, attributes.
  for (auto* n : traced.first->graph->block()->nodes()) {
    std::cout << "NODE " << n->kind().toQualString() << "\n";
    for (size_t i = 0; i < n->inputs().size(); ++i) {
      auto* v = n->inputs()[i];
      std::cout << "   in[" << i << "] " << v->debugName()
                << " type=" << *v->type()
                << " from=" << (v->node() ? v->node()->kind().toQualString() : "INPUT")
                << "\n";
      if (v->node() && v->node()->kind() == torch::jit::prim::Constant) {
        auto iv = v->node()->ival(c10::attr::value);
        std::cout << "      const";
        if (iv.isTensor()) {
          std::cout << " tensor " << iv.toTensor().sizes() << " " << iv.toTensor().scalar_type();
        } else if (iv.isInt()) {
          std::cout << " int " << iv.toInt();
        } else if (iv.isDouble()) {
          std::cout << " double " << iv.toDouble();
        } else if (iv.isBool()) {
          std::cout << " bool " << iv.toBool();
        } else {
          std::cout << " other";
        }
        std::cout << "\n";
      }
      if (v->node() && v->node()->kind() == torch::jit::prim::ListConstruct) {
        std::cout << "      list:";
        for (auto* e : v->node()->inputs()) {
          if (e->node() && e->node()->kind() == torch::jit::prim::Constant) {
            auto iv = e->node()->ival(c10::attr::value);
            if (iv.isInt()) std::cout << " " << iv.toInt();
            else std::cout << " ?";
          } else {
            std::cout << " ?";
          }
        }
        std::cout << "\n";
      }
    }
    for (const auto& an : n->attributeNames()) {
      std::cout << "   attr " << an.toUnqualString() << " kind=" << (int)n->kindOf(an) << "\n";
    }
    std::cout << "   out type=" << *n->output()->type() << "\n";
  }
  return 0;
}
