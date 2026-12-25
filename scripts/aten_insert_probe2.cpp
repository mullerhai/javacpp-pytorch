// 探针 3：确定 Graph::insert 的混用位置参数 + 命名参数、List 值、
// 以及可选参数传 None 的行为。
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>
#include <torch/csrc/jit/api/module.h>

#include <iostream>

using namespace torch::jit;

static void probe(const char* title, std::function<void()> fn) {
    std::cout << "--- " << title << " ---" << std::endl;
    try {
        fn();
    } catch (const std::exception& e) {
        std::cout << "  FAIL: " << e.what() << std::endl;
    }
}

static c10::IValue ilist(const std::vector<int64_t>& v) {
    c10::List<int64_t> l;
    for (auto x : v) l.push_back(x);
    return c10::IValue(l);
}

int main() {
    // ---- schema 汇总（关心的几个）----
    probe("schemas", []() {
        const char* ops[] = {"mean", "expand", "gather", "max_pool2d",
                             "layer_norm", "instance_norm", "group_norm",
                             "embedding", "index_select", "to", "dropout",
                             "constant_pad_nd", "shape", "size", "item",
                             "masked_fill", "nonzero", "cumsum", "argmax",
                             "repeat_interleave", "where", "sign", "not"};
        for (const char* op : ops) {
            for (auto& o : getAllOperatorsFor(Symbol::aten(op))) {
                if (o->schema().overload_name().rfind("out", 0) == 0) continue;
                std::cout << "    " << o->schema() << std::endl;
            }
        }
    });

    auto g2 = [] {
        auto g = std::make_shared<Graph>();
        for (const char* nm : {"x", "w"}) {
            Value* v = g->addInput(nm);
            v->setType(c10::TensorType::get());
        }
        return g;
    };

    // ---- 1) convolution：位置参数 + 显式 None bias + 命名参数 ----
    probe("convolution: positional + None bias + kwargs", [&] {
        auto g = g2();
        Value* out = g->insert(
            Symbol::aten("convolution"),
            {g->inputs()[0], g->inputs()[1], c10::IValue(),
             NamedValue("stride", ilist({1, 1})),
             NamedValue("padding", ilist({0, 0})),
             NamedValue("dilation", ilist({1, 1})),
             NamedValue("transposed", false),
             NamedValue("output_padding", ilist({0, 0})),
             NamedValue("groups", 1)});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
        std::cout << "  ninputs = " << out->node()->inputs().size() << std::endl;
    });

    // ---- 2) convolution：全部位置参数（bias=None 占位）----
    probe("convolution: all positional with None bias", [&] {
        auto g = g2();
        Value* out = g->insert(
            Symbol::aten("convolution"),
            {g->inputs()[0], g->inputs()[1], c10::IValue(),
             ilist({1, 1}), ilist({0, 0}), ilist({1, 1}), false,
             ilist({0, 0}), 1});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 3) cat：用 ListConstruct 节点的值 ----
    probe("cat with ListConstruct value", [&] {
        auto g = g2();
        Node* lst = g->create(prim::ListConstruct,
                              {g->inputs()[0], g->inputs()[1]}, 1);
        g->block()->appendNode(lst);
        lst->output()->setType(c10::ListType::create(c10::TensorType::get()));
        Value* out = g->insert(Symbol::aten("cat"), {lst->output(), 0});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 4) cat：用 IValue 的 Tensor list ----
    probe("cat with IValue Tensor list", [&] {
        auto g = g2();
        std::vector<at::Tensor> ts{at::ones({2, 2}), at::ones({2, 2})};
        Value* out = g->insert(Symbol::aten("cat"),
                               {c10::IValue(c10::List<at::Tensor>(ts)), 0});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 5) layer_norm：可选 weight/bias 传 None ----
    probe("layer_norm with None weight/bias", [&] {
        auto g = g2();
        Value* out = g->insert(
            Symbol::aten("layer_norm"),
            {g->inputs()[0], ilist({4}), c10::IValue(), c10::IValue(), 1e-5});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 6) max_pool2d 全位置参数 ----
    probe("max_pool2d all positional", [&] {
        auto g = g2();
        Value* out = g->insert(
            Symbol::aten("max_pool2d"),
            {g->inputs()[0], ilist({2, 2}), ilist({2, 2}), ilist({0, 0}),
             false, ilist({1, 1})});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 7) 归约：mean.dim ----
    probe("mean.dim with dim list", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("mean"),
                               {g->inputs()[0], ilist({1}), true});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 8) 归约：sum.dim_IntList ----
    probe("sum.dim_IntList", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("sum"),
                               {g->inputs()[0], ilist({1}), true});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 9) topk：多返回值怎么处理 ----
    probe("topk tuple output", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("topk"),
                               {g->inputs()[0], 2, 0});
        std::cout << "  out type = " << out->type()->str() << std::endl;
        std::cout << "  node = " << out->node()->kind().toUnqualString() << std::endl;
        // 取 tuple 的第 0/1 个分量
        Node* ti = g->create(prim::TupleIndex, {out}, 1);
        g->block()->appendNode(ti);
        Node* ti2 = g->create(prim::TupleIndex, {out}, 2);
        g->block()->appendNode(ti2);
        std::cout << "  tupleIndex0 = " << ti->output()->type()->str() << std::endl;
        std::cout << "  tupleIndex1 = " << ti2->output()->type()->str() << std::endl;
    });

    // ---- 10) to.dtype：Cast 的目标 ----
    probe("to.dtype", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("to"), {g->inputs()[0], 7});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 11) item / shape / size ----
    probe("shape/size/item", [&] {
        auto g = g2();
        Value* s = g->insert(Symbol::aten("shape"), {g->inputs()[0]});
        std::cout << "  shape schema = " << s->node()->schema() << std::endl;
        Value* sz = g->insert(Symbol::aten("size"), {g->inputs()[0]});
        std::cout << "  size schema = " << sz->node()->schema() << std::endl;
    });

    // ---- 12) expand ----
    probe("expand", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("expand"),
                               {g->inputs()[0], ilist({3, 4})});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 13) gather ----
    probe("gather", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("gather"),
                               {g->inputs()[0], 0, g->inputs()[1]});
        std::cout << "  schema = " << out->node()->schema() << std::endl;
    });

    // ---- 14) 常量：prim::Constant 存 int / double / bool ----
    probe("prim::Constant int/double/bool", []() {
        auto g = std::make_shared<Graph>();
        Node* c = g->create(prim::Constant, 1);
        c->i_(c10::attr::value, 5);
        g->block()->appendNode(c);
        std::cout << "  int const type = " << c->output()->type()->str() << std::endl;
        Node* c2 = g->create(prim::Constant, 1);
        c2->f_(c10::attr::value, 1.5f);
        g->block()->appendNode(c2);
        std::cout << "  float const type = " << c2->output()->type()->str() << std::endl;
        Node* c3 = g->create(prim::Constant, 1);
        c3->ival_(c10::attr::value, c10::IValue(true));
        g->block()->appendNode(c3);
        std::cout << "  bool const type = " << c3->output()->type()->str() << std::endl;
    });

    // ---- 15) insert 一个 int-list 的 IValue 后，图里的常量节点长什么样 ----
    probe("insert int list -> graph text", [&] {
        auto g = g2();
        Value* out = g->insert(Symbol::aten("reshape"),
                               {g->inputs()[0], ilist({-1, 4})});
        g->registerOutput(out);
        std::cout << g->toString() << std::endl;
    });

    return 0;
}
