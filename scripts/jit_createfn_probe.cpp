// 探索：用 create_function + traced graph 构造带子模块的 torch::jit::Module。
#include <torch/script.h>
#include <torch/nn.h>

#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/api/compilation_unit.h>
#include <torch/csrc/jit/api/module.h>

#include <iostream>
#include <memory>
#include <string>

int main() {
    try {
        // 1) 构造 eager 模块树
        torch::nn::Sequential seq(
            torch::nn::Linear(8, 16),
            torch::nn::ReLU(),
            torch::nn::Linear(16, 4));

        for (auto& p : seq->parameters()) p.set_requires_grad(false);

        // 2) trace 出 forward 图
        torch::jit::Stack inputs;
        inputs.push_back(at::ones({2, 8}));
        auto traced = torch::jit::tracer::trace(
            inputs,
            [&](torch::jit::Stack stack) -> torch::jit::Stack {
                torch::jit::Stack out;
                out.push_back(seq->forward(stack[0].toTensor()));
                return out;
            },
            [](const at::Tensor&) { return std::string(); },
            false, false, nullptr, std::vector<std::string>{});
        auto graph = traced.first->graph;
        std::cout << "=== traced graph ===\n" << graph->toString() << "\n";

        // 3) 把图挂到 CompilationUnit 的 forward 方法上
        auto cu = std::make_shared<torch::jit::CompilationUnit>();
        auto type = c10::ClassType::create(
            c10::QualifiedName("Net"), cu, /*is_module=*/true);
        auto fn = cu->create_function(c10::QualifiedName("forward"), graph, false);
        type->addMethod(fn);
        std::cout << "create_function OK, qualname = "
                  << fn->qualname().qualifiedName() << "\n";

        torch::jit::Module m(cu, type);
        std::cout << "模块创建成功\n";

        // 4) 挂参数 / buffer
        for (const auto& named : m.named_parameters(/*recurse=*/true)) {
            std::cout << "  jit 参数 " << named.name << " " << named.value.sizes() << "\n";
        }
        std::cout << "参数已注册\n";

        // 5) 跑 forward
        torch::jit::Stack args;
        args.push_back(at::ones({2, 8}));
        auto out = m.forward(args);
        std::cout << "forward 输出 = " << out.toTensor().sizes() << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cerr << "异常: " << msg << "\n";
        return 1;
    }
}
