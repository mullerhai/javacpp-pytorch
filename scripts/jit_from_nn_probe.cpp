// 验证 make_jit_module_from_nn_module 的实现思路。
#include <torch/script.h>
#include <torch/nn.h>

#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/api/compilation_unit.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/csrc/onnx/onnx.h>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main() {
    try {
        torch::nn::Sequential seq(
            torch::nn::Linear(8, 16),
            torch::nn::ReLU(),
            torch::nn::Linear(16, 4));

        for (auto& p : seq->parameters()) p.set_requires_grad(false);

        // --- trace ---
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

        auto cu = std::make_shared<torch::jit::CompilationUnit>();
        std::string qualified = "__torch__.Net";
        auto type = c10::ClassType::create(
            c10::QualifiedName(qualified), cu, /*is_module=*/true);

        auto fn = cu->create_function(c10::QualifiedName("forward"), graph, false);

        // 把 self 插到图的第一个输入位置。
        torch::jit::Value* self_value = graph->insertInput(0, "self");
        self_value->setType(type);

        std::vector<at::Argument> args;
        args.emplace_back(
            /*name=*/"self",
            /*type=*/type,
            /*N=*/std::nullopt,
            /*default_value=*/std::nullopt,
            /*kwarg_only=*/false);
        for (size_t i = 1; i < graph->inputs().size(); i++) {
            torch::jit::Value* in = graph->inputs()[i];
            at::TypePtr t = in->type() ? in->type() : at::TensorType::get();
            std::string name = in->debugName();
            if (name.empty() || !(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_')) {
                name = "argument_" + std::to_string(i - 1);
                in->setDebugName(name);
            }
            std::cout << "图输入: " << name << " 类型 " << t->str() << "\n";
            args.emplace_back(
                /*name=*/name,
                /*type=*/t,
                /*N=*/std::nullopt,
                /*default_value=*/std::nullopt,
                /*kwarg_only=*/false);
        }
        auto schema = c10::FunctionSchema(
            /*name=*/"forward",
            /*overload_name=*/"",
            /*arguments=*/args,
            /*returns=*/{at::Argument("result", at::TensorType::get())});
        fn->setSchema(schema);
        type->addMethod(fn);

        torch::jit::Module m(cu, type);
        std::cout << "模块创建成功\n";

        // 跑 forward
        torch::jit::Stack call_args;
        call_args.push_back(at::ones({2, 8}));
        auto out = m.forward(call_args);
        std::cout << "forward 输出类型 = " << out.tagKind() << "\n";
        std::cout << "forward 输出 = " << out << "\n";

        // 注册参数
        for (const auto& item : seq->named_parameters(/*recurse=*/true)) {
            m.register_parameter(item.key(), item.value(), /*is_buffer=*/false);
        }
        std::cout << "参数注册成功\n";
        for (const auto& named : m.named_parameters(/*recurse=*/true)) {
            std::cout << "  参数 " << named.name << " " << named.value.sizes() << "\n";
        }

        // 保存成 .pt，Python 端用 torch.jit.load 读
        torch::jit::save_jit_module(m, "/tmp/probe_jit.pt");
        std::cout << "已保存 /tmp/probe_jit.pt\n";

        return 0;
    } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t p = msg.find("\nframe #0");
        if (p != std::string::npos) msg = msg.substr(0, p);
        std::cerr << "异常: " << msg << "\n";
        return 1;
    }
}
