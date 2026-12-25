// 探针：确定 TorchScript 图里 ATen 算子的正确构造方式。
//
// 目标：回答三个问题
//   1) g.create(Symbol::aten("add"), ...) 是否可用？会不会触发
//      "We don't have an op for aten::add"？
//   2) g.insert(Symbol::aten("add"), {a, b}) 这种 schema 驱动插入能否自动
//      完成 overload 解析？
//   3) 怎么正确表达 SymInt[]（aten::reshape 的 shape 参数）。
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/ir/named_value.h>
#include <torch/nn/module.h>

#include <iostream>

using namespace torch::jit;

static void probe(const char* title, std::function<void()> fn) {
    std::cout << "--- " << title << " ---" << std::endl;
    try {
        fn();
        std::cout << "  OK" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "  FAIL: " << e.what() << std::endl;
    }
}

// 编译一张图并执行 alias analysis（compile 才会触发）。
static void try_compile_unused(std::shared_ptr<Graph> g, const char* name) {
    (void)g;
    (void)name;
}

int main() {
    // ---- 1) 裸 symbol aten("add") ----
    probe("bare Symbol::aten(\"add\")", []() {
        auto g = std::make_shared<Graph>();
        Value* a = g->addInput("a");
        a->setType(c10::TensorType::get());
        Value* b = g->addInput("b");
        b->setType(c10::TensorType::get());
        Node* n = g->create(Symbol::aten("add"), {a, b}, 1);
        g->block()->appendNode(n);
        g->registerOutput(n->output());
        std::cout << "  node kind = " << n->kind().toUnqualString() << std::endl;
        try {
            std::cout << "  schema = " << n->schema() << std::endl;
        } catch (const std::exception& e) {
            std::cout << "  schema FAIL: " << e.what() << std::endl;
        }
    });

    // ---- 2) overload-qualified symbol aten("add.Tensor") ----
    probe("Symbol::aten(\"add.Tensor\")", []() {
        auto g = std::make_shared<Graph>();
        Value* a = g->addInput("a");
        a->setType(c10::TensorType::get());
        Value* b = g->addInput("b");
        b->setType(c10::TensorType::get());
        Node* n = g->create(Symbol::aten("add.Tensor"), {a, b}, 1);
        g->block()->appendNode(n);
        g->registerOutput(n->output());
        std::cout << "  node kind = " << n->kind().toUnqualString() << std::endl;
        try {
            std::cout << "  schema = " << n->schema() << std::endl;
        } catch (const std::exception& e) {
            std::cout << "  schema FAIL: " << e.what() << std::endl;
        }
    });

    // ---- 3) 找出 aten::add 的所有 overload ----
    probe("getAllOperatorsFor(aten::add)", []() {
        auto ops = getAllOperatorsFor(Symbol::aten("add"));
        std::cout << "  count = " << ops.size() << std::endl;
        for (auto& op : ops) {
            std::cout << "    " << op->schema() << std::endl;
        }
    });

    // ---- 4) 用 graph.insert 做 schema 驱动插入 ----
    probe("Graph::insert(Symbol::aten(\"add\"), {a,b})", []() {
        auto g = std::make_shared<Graph>();
        Value* a = g->addInput("a");
        a->setType(c10::TensorType::get());
        Value* b = g->addInput("b");
        b->setType(c10::TensorType::get());
        Value* out = g->insert(Symbol::aten("add"), {a, b});
        g->registerOutput(out);
        std::cout << "  node kind = " << out->node()->kind().toUnqualString() << std::endl;
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 5) reshape 的 SymInt[] 表达 ----
    probe("prim::ListConstruct for SymInt[]", []() {
        auto g = std::make_shared<Graph>();
        Value* a = g->addInput("a");
        a->setType(c10::TensorType::get());
        // int 常量
        Node* c1 = g->create(prim::Constant, 1);
        c1->i_(c10::attr::value, -1);
        g->block()->appendNode(c1);
        Node* c2 = g->create(prim::Constant, 1);
        c2->i_(c10::attr::value, 4);
        g->block()->appendNode(c2);
        Node* lst = g->create(prim::ListConstruct, {c1->output(), c2->output()}, 1);
        g->block()->appendNode(lst);
        lst->output()->setType(c10::ListType::create(c10::IntType::get()));
        Node* n = g->create(Symbol::aten("reshape"), {a, lst->output()}, 1);
        g->block()->appendNode(n);
        g->registerOutput(n->output());
        std::cout << "  node kind = " << n->kind().toUnqualString() << std::endl;
        try {
            std::cout << "  schema = " << n->schema() << std::endl;
        } catch (const std::exception& e) {
            std::cout << "  schema FAIL: " << e.what() << std::endl;
        }
    });

    // ---- 6) 编译整张图，看 alias analysis 是否通过 ----
    // 用真实的模块构造路径（create_function 会跑 alias analysis）。
    auto build_and_compile = [](std::shared_ptr<Graph> g,
                                const std::string& title) {
        std::cout << "--- " << title << " ---" << std::endl;
        try {
            // 插入 self 输入（forward 的第一个参数）。
            auto cu = std::make_shared<torch::jit::CompilationUnit>();
            auto type = c10::ClassType::create(
                c10::QualifiedName("probe::M"), cu, /*is_module=*/true);
            Value* self = g->insertInput(0, "self");
            self->setType(type);
            std::vector<at::Argument> args;
            args.emplace_back("self", type, std::nullopt, std::nullopt, false);
            for (size_t i = 1; i < g->inputs().size(); i++) {
                Value* in = g->inputs()[i];
                at::TypePtr t = in->type() ? in->type() : at::TensorType::get();
                args.emplace_back(in->debugName(), t, std::nullopt,
                                  std::nullopt, false);
            }
            auto fn = cu->create_function(c10::QualifiedName("forward"), g, false);
            fn->setSchema(c10::FunctionSchema(
                "forward", "", args,
                {at::Argument("result", at::TensorType::get())}));
            type->addMethod(fn);
            torch::jit::Module m(cu, type);
            std::cout << "  compile OK" << std::endl;
        } catch (const std::exception& e) {
            std::cout << "  compile FAIL: " << e.what() << std::endl;
        }
    };

    build_and_compile([] {
        auto g = std::make_shared<Graph>();
        Value* a = g->addInput("a");
        a->setType(c10::TensorType::get());
        Value* b = g->addInput("b");
        b->setType(c10::TensorType::get());
        Node* n = g->create(Symbol::aten("add"), {a, b}, 1);
        g->block()->appendNode(n);
        g->registerOutput(n->output());
        return g;
    }(), "compile graph with aten::add (bare)");

    build_and_compile([] {
        auto g = std::make_shared<Graph>();
        Value* a = g->addInput("a");
        a->setType(c10::TensorType::get());
        Value* b = g->addInput("b");
        b->setType(c10::TensorType::get());
        Node* n = g->create(Symbol::aten("add.Tensor"), {a, b}, 1);
        g->block()->appendNode(n);
        g->registerOutput(n->output());
        return g;
    }(), "compile graph with aten::add.Tensor");

    // ---- 7) convolution 的 9 参数版本 ----
    probe("aten::convolution 9-arg schema", []() {
        auto ops = getAllOperatorsFor(Symbol::aten("convolution"));
        for (auto& op : ops) std::cout << "    " << op->schema() << std::endl;
    });

    // ---- 8) softmax 的 overload ----
    probe("aten::softmax overloads", []() {
        auto ops = getAllOperatorsFor(Symbol::aten("softmax"));
        for (auto& op : ops) std::cout << "    " << op->schema() << std::endl;
    });

    return 0;
}
