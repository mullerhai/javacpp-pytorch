// 逐步验证 insert：每一步都 flush，方便定位卡住的位置。
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>

#include <cstdio>
#include <iostream>
#include <memory>
#include <vector>

using namespace torch::jit;

#define STEP(msg)                        \
    do {                                 \
        std::cout << msg << std::endl;   \
    } while (0)

int main() {
    STEP("start");
    auto g = std::make_shared<Graph>();
    auto* blk = g->block();
    STEP("graph created");

    Value* a = blk->addInput("a");
    Value* b = blk->addInput("b");
    STEP("inputs added");

    // str constant
    Node* sc = g->create(prim::Constant, 1);
    sc->s_(c10::attr::value, "ij,jk->ik");
    blk->appendNode(sc);
    Value* eq = sc->output();
    STEP("str constant");

    Node* lc = g->create(prim::ListConstruct, {a, b}, 1);
    blk->appendNode(lc);
    Value* lst = lc->output();
    STEP("list constructed");

    Value* e = g->insert(Symbol::aten("einsum"),
                         {NamedValue(eq), NamedValue(lst)});
    STEP("einsum inserted");

    Value* nll = g->insert(Symbol::aten("nll_loss_forward"),
                           {NamedValue(a), NamedValue(b),
                            NamedValue(c10::IValue()), NamedValue(int64_t(1)),
                            NamedValue(int64_t(-100))});
    STEP("nll inserted");

    Node* ci = g->create(prim::Constant, 1);
    ci->i_(c10::attr::value, 1);
    blk->appendNode(ci);
    Node* ti = g->create(prim::TupleIndex, {ci->output(), nll}, 1);
    blk->appendNode(ti);
    Value* loss = ti->output();
    STEP("tuple index");

    c10::List<int64_t> lsz;
    lsz.push_back(1);
    lsz.push_back(2);
    lsz.push_back(3);
    lsz.push_back(4);
    Value* ag = g->insert(Symbol::aten("affine_grid_generator"),
                          {NamedValue(a), NamedValue(c10::IValue(lsz)),
                           NamedValue(true)});
    STEP("affine grid inserted");

    Value* gs = g->insert(Symbol::aten("grid_sampler_2d"),
                          {NamedValue(a), NamedValue(b), NamedValue(int64_t(0)),
                           NamedValue(int64_t(0)), NamedValue(true)});
    STEP("grid sampler inserted");

    STEP(g->toString().c_str());
    STEP("done");
    return 0;
}
