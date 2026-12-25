// 探针：验证「把 TorchScript 图里烘焙死的形状常量改写成运行期计算」
// 这条路是否可行。
//
// 背景：
//   Java / C++ 的 eager 代码用 `x.size(1)` 取序列长度，tracer 会把它
//   求值成常量，于是 trace 时的 seq（例如 7）被烘焙进
//     aten::view(%x, ListConstruct(1, 7, 14, 64))
//   运行期换一个长度的 prompt 就崩：
//     "shape '[1, 7, 14, 64]' is invalid for input of size 25984"
//
// 候选修法（比「多 trace 差分」简单得多，且与 Python 的
// torch.jit.script 产物结构完全一致）：
//   aten::view(%x, ListConstruct(%1, %T, %14, %64))
//   其中 %T = aten::size(input_ids, 1)
//
// TorchScript 的 int[] 支持运行期元素（Python 的 torch.jit.script
// 产物就是这样），所以这条修法对 TorchScript 是可行的。
//
// 本探针验证三件事：
//   1) aten::size 节点能不能在 C++ 侧手工构造出来；
//   2) prim::ListConstruct 的元素能不能换成运行期的 int 值；
//   3) 改写后的图能不能被 torch::jit::Module 正常执行，
//      且换不同长度的输入都能跑对。
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/csrc/jit/serialization/import_export_functions.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/nn/module.h>

#include <iostream>
#include <vector>

// 构造一个「view(B, T, 2, 3) + arange(0, T)」的小图，
// 然后把 T 从常量改成 aten::size(input, 1)。
int main() {
    try {
        // ---- 1. trace ----
        torch::jit::Stack inputs;
        inputs.push_back(torch::zeros({1, 7, 4}));
        auto traced = torch::jit::tracer::trace(
            inputs,
            [](torch::jit::Stack stack) -> torch::jit::Stack {
                auto t = stack[0].toTensor();
                int64_t b = t.size(0);
                int64_t s = t.size(1);
                auto y = t.view({b, s, 2, 2});
                torch::jit::Stack res;
                res.push_back(y);
                return res;
            },
            [](const torch::Tensor&) { return std::string(); },
            false, false, nullptr, std::vector<std::string>{});
        auto graph = traced.first->graph;
        std::cout << "=== 原始 trace 图 ===\n" << graph->toString() << std::endl;

        // ---- 2. 找到 view 的 shape 列表 ----
        torch::jit::Value* list = nullptr;
        torch::jit::Value* seq_const = nullptr;
        size_t seq_index = 0;
        for (auto* node : graph->nodes()) {
            const std::string op = node->kind().toUnqualString();
            if (op != "view") continue;
            auto* ln = node->input(1)->node();
            if (ln == nullptr || ln->kind() != torch::jit::prim::ListConstruct) continue;
            size_t i = 0;
            for (auto* in : ln->inputs()) {
                if (in->node()->kind() == torch::jit::prim::Constant &&
                    in->node()->i(c10::attr::value) == 7) {
                    list = ln->output();
                    seq_const = in;
                    seq_index = i;
                }
                i++;
            }
        }
        if (list == nullptr) {
            std::cerr << "没找到 view 的 shape 列表\n";
            return 1;
        }
        std::cout << "找到 seq 常量，index=" << seq_index << std::endl;

        // ---- 3. 构造 aten::size(input, 1) ----
        torch::jit::Value* input_value = graph->inputs()[0];
        torch::jit::Value* dim_value = nullptr;
        torch::jit::Value* size_value = nullptr;
        {
            torch::jit::WithInsertPoint guard(graph->nodes().front());
            dim_value = graph->insertConstant(c10::IValue(1));
            auto* size_node = graph->create(
                torch::jit::Symbol::fromQualString("aten::size"),
                {input_value, dim_value});
            graph->insertNode(size_node);
            size_value = size_node->output();
            size_value->setType(c10::IntType::get());
        }
        std::cout << "aten::size 节点类型 = " << size_value->type()->str() << std::endl;

        // ---- 4. 替换 ListConstruct 里那个 7 ----
        {
            auto* ln = list->node();
            ln->replaceInput(seq_index, size_value);
        }

        // ---- 5. arange 的 end 也换成运行期值 ----
        for (auto* node : graph->nodes()) {
            const std::string op = node->kind().toUnqualString();
            if (op != "arange") continue;
            // aten::arange(start, end, step, dtype, layout, device, pin_memory)
            // end 在 index 1。
            bool patched = false;
            for (size_t i = 0; i < node->inputs().size(); i++) {
                auto* in = node->input(i);
                if (in->node()->kind() == torch::jit::prim::Constant &&
                    in->node()->i(c10::attr::value) == 7) {
                    node->replaceInput(i, size_value);
                    patched = true;
                    break;
                }
            }
            if (!patched) std::cerr << "arange 没找到 end 常量\n";
        }

        std::cout << "\n=== 改写后的图 ===\n" << graph->toString() << std::endl;

        // ---- 6. 建成 TorchScript 模块并执行 ----
        auto cu = std::make_shared<torch::jit::CompilationUnit>();
        auto type = c10::ClassType::create(
            c10::QualifiedName("__torch__.ProbeDyn"), cu, /*is_module=*/true);
        torch::jit::Value* self_value = graph->insertInput(0, "self");
        self_value->setType(type);
        std::vector<at::Argument> args;
        args.emplace_back("self", type, std::nullopt, std::nullopt, false);
        args.emplace_back("x", at::TensorType::get(), std::nullopt, std::nullopt, false);
        std::vector<at::Argument> returns;
        returns.push_back(at::Argument("result", at::TensorType::get()));
        auto fn = cu->create_function(c10::QualifiedName("forward"), graph, false);
        fn->setSchema(c10::FunctionSchema("forward", "", args, returns));
        type->addMethod(fn);
        torch::jit::Module m(cu, type);

        for (int64_t len : {7, 9, 13}) {
            torch::jit::Stack st;
            st.push_back(torch::zeros({1, len, 4}));
            auto out = m.forward(st);
            if (out.isTensor()) {
                std::cout << "len=" << len << " -> tensor " << out.toTensor().sizes() << std::endl;
            } else if (out.isTuple()) {
                auto t = out.toTuple();
                std::cout << "len=" << len << " -> tuple[" << t->elements().size() << "]";
                for (const auto& v : t->elements()) {
                    if (v.isTensor()) std::cout << " " << v.toTensor().sizes();
                }
                std::cout << std::endl;
            }
        }

        // ---- 7. 序列化，看 Python 端能不能读 ----
        std::string path = "/tmp/probe_dyn.pt";
        torch::jit::save_jit_module(m, path);
        std::cout << "已保存 " << path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << typeid(e).name() << ": " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
