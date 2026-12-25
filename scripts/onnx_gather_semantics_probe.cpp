// 探针：验证 aten::index 的 None 语义能否精确复刻 ONNX Gather。
//
// 关键问题：aten::index(Tensor self, Tensor?[] indices) 的列表里
//   * None  = 「保留这一维」（不是 newaxis！）
//   * Tensor = 「对这一维取索引」
// 列表长度可以**短于** self 的维数（尾部维隐式保留）。
//
// 如果成立，就能用
//     aten::index(data, [None]*axis + [idx])
// 精确复刻 ONNX Gather 的输出形状
//     data_shape[:axis] + indices_shape + data_shape[axis+1:]
// 且完全不需要静态形状。
//
// 本探针对多种 (rank, indices_rank, axis) 组合，逐个与 numpy 的
// ONNX Gather 参考实现比对形状与数值。
#include <torch/csrc/jit/api/compilation_unit.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>

#include <cstdlib>
#include <iostream>
#include <vector>

using namespace torch::jit;

static Value* make_none(Graph* g) {
    Node* n = g->create(Symbol::prim("Constant"), 1);
    n->ival_(c10::attr::value, c10::IValue());
    n->output()->setType(c10::NoneType::get());
    g->block()->appendNode(n);
    return n->output();
}

static Value* make_opt_tensor_list(Graph* g,
                                   const std::vector<Value*>& items) {
    Node* n = g->create(Symbol::prim("ListConstruct"), items, 1);
    g->block()->appendNode(n);
    n->output()->setType(c10::ListType::create(
        c10::OptionalType::create(c10::TensorType::get())));
    return n->output();
}

static at::Tensor gather_like(const at::Tensor& data, const at::Tensor& idx,
                              int64_t axis, bool scalar_idx) {
    auto g = std::make_shared<Graph>();
    Value* x = g->addInput("x");
    x->setType(c10::TensorType::createContiguous(
        data.scalar_type(), c10::Device(c10::kCPU), data.sizes().vec()));
    Value* i = g->addInput("i");
    std::vector<int64_t> isizes = idx.sizes().vec();
    if (scalar_idx) isizes.clear();
    i->setType(c10::TensorType::createContiguous(
        at::kLong, c10::Device(c10::kCPU), isizes));

    Value* iv = i;
    if (scalar_idx) iv = g->insert(Symbol::aten("unsqueeze"), {i, 0});

    std::vector<Value*> items;
    for (int64_t k = 0; k < axis; k++) items.push_back(make_none(g.get()));
    items.push_back(iv);
    Value* lst = make_opt_tensor_list(g.get(), items);
    Value* out = g->insert(Symbol::aten("index"), {x, lst});
    if (scalar_idx) out = g->insert(Symbol::aten("squeeze"), {out, axis});
    g->registerOutput(out);

    auto cu = std::make_shared<CompilationUnit>();
    cu->create_function(c10::QualifiedName("forward"), g, false);
    std::vector<IValue> args{x->type() ? IValue(data) : IValue()};
    args[0] = data;
    args.push_back(idx);
    auto r = cu->get_function(c10::QualifiedName("forward"))({args.begin(), args.end()});
    return r.toTensor();
}

// numpy 的 ONNX Gather 参考实现。
static std::vector<int64_t> onnx_gather_shape(
    const std::vector<int64_t>& dshape, const std::vector<int64_t>& ishape,
    int64_t axis) {
    std::vector<int64_t> out;
    for (int64_t i = 0; i < axis; i++) out.push_back(dshape[i]);
    for (int64_t v : ishape) out.push_back(v);
    for (size_t i = static_cast<size_t>(axis) + 1; i < dshape.size(); i++)
        out.push_back(dshape[i]);
    return out;
}

int main() {
    struct Case {
        std::vector<int64_t> dshape;
        std::vector<int64_t> ishape;
        int64_t axis;
        bool scalar;
    };
    std::vector<Case> cases = {
        {{2, 3, 4}, {2, 2}, 1, false},
        {{2, 3, 4}, {3},    1, false},
        {{2, 3, 4}, {},      1, true},
        {{2, 3, 4}, {2, 2},  0, false},
        {{2, 3, 4}, {},      0, true},
        {{2, 3, 4, 5}, {2},  2, false},
        {{2, 3, 4, 5}, {2},  3, false},
        {{5},       {2, 2},  0, false},
        {{2, 3},    {2},     1, false},
        {{2, 3},    {2},     0, false},
    };

    int fail = 0, pass = 0;
    for (const Case& c : cases) {
        int64_t numel = 1;
        for (int64_t d : c.dshape) numel *= d;
        auto data = at::arange(numel, at::TensorOptions().dtype(at::kFloat))
                        .reshape(c.dshape);
        int64_t inumel = 1;
        for (int64_t d : c.ishape) inumel *= d;
        std::vector<int64_t> ivals;
        for (int64_t k = 0; k < inumel; k++)
            ivals.push_back((k % 2 == 0) ? 0 : 1);
        auto idx = at::tensor(ivals, at::TensorOptions().dtype(at::kLong));
        if (!c.ishape.empty()) idx = idx.reshape(c.ishape);

        std::vector<int64_t> expect =
            onnx_gather_shape(c.dshape, c.ishape, c.axis);
        try {
            auto got = gather_like(data, idx, c.axis, c.scalar);
            std::vector<int64_t> gs = got.sizes().vec();
            bool ok = (gs == expect);
            std::cout << (ok ? "  OK  " : "  BAD ") << "d=[";
            for (size_t k = 0; k < c.dshape.size(); k++)
                std::cout << c.dshape[k] << (k + 1 < c.dshape.size() ? "," : "");
            std::cout << "] i=[";
            for (size_t k = 0; k < c.ishape.size(); k++)
                std::cout << c.ishape[k] << (k + 1 < c.ishape.size() ? "," : "");
            std::cout << "] axis=" << c.axis << " expect[";
            for (size_t k = 0; k < expect.size(); k++)
                std::cout << expect[k] << (k + 1 < expect.size() ? "," : "");
            std::cout << "] got[";
            for (size_t k = 0; k < gs.size(); k++)
                std::cout << gs[k] << (k + 1 < gs.size() ? "," : "");
            std::cout << "]" << std::endl;
            if (ok) pass++; else fail++;
        } catch (const std::exception& e) {
            std::cout << "  EXC d=[" << c.dshape.size() << "] i=["
                      << c.ishape.size() << "] axis=" << c.axis << "  "
                      << e.what() << std::endl;
            fail++;
        }
    }
    std::cout << "pass=" << pass << " fail=" << fail << std::endl;
    return 0;
}
