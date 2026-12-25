/*
 * ATen 图构建助手：基于 schema 驱动的节点插入。
 *
 * 为什么需要这个文件
 * ------------------
 * 直接用 `g->create(Symbol::aten("add"), {a, b})` 建节点会在 TorchScript
 * 的 alias analysis 阶段炸掉：
 *
 *     INTERNAL ASSERT FAILED ... We don't have an op for aten::add
 *     but it isn't a special case.
 *
 * 原因是 `Symbol::aten("add")` 只给出算子的「基名」，而 ATen 里 `add` 有
 * 16 个 overload（add.Tensor / add.Scalar / add.out / add.int / ...）。
 * TorchScript 在编译图时要靠 schema 判定别名语义，裸名字无法唯一确定
 * overload，于是走到 "not a special case" 的断言分支。
 *
 * 解决办法是 `Graph::insert(Symbol, args, kwargs)`：它是 schema 驱动的插入
 * 接口，会
 *   1) 在所有 overload 里按实参类型匹配出唯一的 schema；
 *   2) 把选中的 schema 挂到节点上；
 *   3) 按 Python 的关键字参数规则做参数绑定（含可选参数跳过）。
 *
 * 这与 Python 版 `torch.onnx` 的行为一致 —— Python 的 symbolic 函数最终
 * 也是落到 `g.op(...)` -> `Graph::insert(...)`。
 *
 * 关键事实（由 scripts/aten_insert_probe2.cpp 实测得到）
 * ----------------------------------------------------
 *   * `insert` 接受 IValue 作为实参：int / double / bool / None /
 *     List[int] / List[Tensor] 都能正确绑定到 schema 的对应形参。
 *   * `List[int]` 可以绑定到 `int[1]`（定长列表）和 `SymInt[]`。
 *   * 可选参数用 `c10::IValue()`（None）占位即可。
 *   * 具名参数用 `NamedValue("name", value)`，可以跳过中间的可选参数。
 *   * 多返回值算子（topk / sort / max）insert 出来的是
 *     `prim::TupleConstruct`，用 `prim::TupleIndex` 取分量。
 */
#pragma once

#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace torch {
namespace onnx {
namespace aten_builder {

using torch::jit::Graph;
using torch::jit::NamedValue;
using torch::jit::Node;
using torch::jit::Value;

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

// 把 std::vector<int64_t> 变成 IValue 的 List[int]。
inline c10::IValue to_int_list(const std::vector<int64_t>& v) {
    c10::List<int64_t> l;
    for (int64_t x : v) l.push_back(x);
    return c10::IValue(l);
}

// 把 std::vector<double> 变成 IValue 的 List[double]。
inline c10::IValue to_double_list(const std::vector<double>& v) {
    c10::List<double> l;
    for (double x : v) l.push_back(x);
    return c10::IValue(l);
}

    // 一个标量张量（dtype 由调用方决定）。
    inline c10::IValue to_scalar_tensor(double v, at::ScalarType dtype) {
        if (dtype == at::kDouble) {
            return c10::IValue(
                at::scalar_tensor(v, at::TensorOptions().dtype(at::kDouble)));
        }
        if (dtype == at::kLong) {
            return c10::IValue(at::scalar_tensor(
                static_cast<int64_t>(v), at::TensorOptions().dtype(at::kLong)));
        }
        return c10::IValue(at::scalar_tensor(
            static_cast<float>(v), at::TensorOptions().dtype(at::kFloat)));
    }
// ---------------------------------------------------------------------------
// 节点构造器
// ---------------------------------------------------------------------------

// 持有一张图，提供 schema 驱动的建点接口。
class AtenBuilder {
public:
    explicit AtenBuilder(std::shared_ptr<Graph> g) : g_(std::move(g)) {}

    Graph* graph() const { return g_.get(); }

    // 建一个 aten 节点。
    //
    // 实参可以是：
    //   * Value*                 —— 图里的已有值
    //   * int64_t                —— 整型实参
    //   * double                 —— 浮点实参
    //   * bool                   —— 布尔实参
    //   * at::ScalarType         —— dtype 实参
    //   * c10::IValue            —— 任意 IValue（含 None / List）
    //   * NamedValue             —— 具名实参（可跳过可选参数）
    template <typename... Args>
    Value* call(const char* op, Args&&... args) {
        std::vector<NamedValue> nv;
        nv.reserve(sizeof...(Args));
        (void)std::initializer_list<int>{
            (nv.emplace_back(std::forward<Args>(args)), 0)...};
        return g_->insert(torch::jit::Symbol::aten(op), nv);
    }

    // 建一个 aten 节点，实参是已构造好的 NamedValue 列表。
    Value* call_named(const char* op, const std::vector<NamedValue>& args) {
        return g_->insert(torch::jit::Symbol::aten(op), args);
    }

    // 建一个 aten 节点：位置参数 + 尾部具名参数。
    Value* call_kw(const char* op, const std::vector<Value*>& args,
                   const std::vector<NamedValue>& kwargs) {
        std::vector<NamedValue> nv;
        nv.reserve(args.size() + kwargs.size());
        for (Value* v : args) nv.emplace_back(v);
        for (const NamedValue& k : kwargs) nv.push_back(k);
        return g_->insert(torch::jit::Symbol::aten(op), nv);
    }

    // 常用快捷方式 ----------------------------------------------------------

    // 一元算子：abs / exp / sigmoid / ...
    Value* unary(const char* op, Value* x) { return call(op, x); }

    // 二元算子：add / sub / mul / div / pow / ...
    Value* binary(const char* op, Value* a, Value* b) {
        return call(op, a, b);
    }

    // 带一个整型参数的算子（softmax 的 dim、cumsum 的 dim ...）。
    Value* unary_int(const char* op, Value* x, int64_t v) {
        return call(op, x, v);
    }

    // 归约：aten::mean / sum / prod / amax / amin 的 dim 版本。
    //
    // 注意：mean 是 `aten::mean.dim(Tensor self, int[1]? dim, bool keepdim)`，
    // sum 是 `aten::sum.dim_IntList(...)`，prod 是
    // `aten::prod.dim_int(Tensor self, int dim, bool keepdim)`，
    // amax / amin 是 `aten::amax(Tensor self, int[1] dim, bool keepdim)`。
    // 统一用 insert 的 overload 解析来挑对的那个。
    Value* reduce(const char* op, Value* x, const std::vector<int64_t>& dims,
                  bool keepdim) {
        return call(op, x, to_int_list(dims), keepdim);
    }

    // 把若干个值打包成元组。
    //
    // 必须显式设置输出的 TupleType，否则 libtorch 的别名分析
    // (AliasDb::analyzeImpl) 在处理 prim::TupleConstruct 时会因为
    // 拿不到确切的元组类型而报
    //   "INTERNAL ASSERT FAILED at jit_type_base.h:433"。
    Value* tuple_construct(const std::vector<Value*>& elems) {
        Node* n = g_->create(torch::jit::prim::TupleConstruct, elems);
        std::vector<at::TypePtr> types;
        types.reserve(elems.size());
        for (Value* e : elems) {
            types.push_back(e && e->type() ? e->type() : at::TensorType::get());
        }
        n->output()->setType(c10::TupleType::create(types));
        g_->block()->appendNode(n);
        return n->output();
    }

    // 取 tuple 的第 idx 个分量（用于 topk / sort / max_pool 这类多返回值算子）。
    //
    // insert 多返回值算子会产出 `prim::TupleConstruct`，这里用
    // `prim::TupleIndex` 取出分量。
    //
    // **实参顺序必须是 (tuple, index)** —— schema 是
    //   prim::TupleIndex(Any tup, int i) -> Any
    // 传反了会在解释器里报
    //   "INTERNAL ASSERT FAILED ... expected int"
    //（因为第一个实参被当成 int 型的下标去读，实际却是 tuple）。
    Value* tuple_index(Value* tuple, int64_t idx) {
        // 注意：常量节点的输出类型必须显式设成 IntType。
        // prim::Constant 的输出类型默认是 Tensor，如果留着 Tensor 类型，
        // libtorch 解释器在 emitConstant 阶段读属性时会报
        //   "required keyword attribute 'value' has the wrong type"。
        Node* c = g_->create(torch::jit::prim::Constant, 1);
        c->i_(c10::attr::value, idx);
        c->output()->setType(c10::IntType::get());
        g_->block()->appendNode(c);
        Node* n = g_->create(torch::jit::prim::TupleIndex,
                             {tuple, c->output()}, 1);
        g_->block()->appendNode(n);
        return n->output();
    }

    // 建一个 prim::Constant 张量节点。
    Value* constant(const at::Tensor& t) {
        Node* n = g_->create(torch::jit::prim::Constant, 1);
        n->t_(c10::attr::value, t);
        g_->block()->appendNode(n);
        n->output()->setType(c10::TensorType::create(t));
        return n->output();
    }

    // 建一个 0 维标量张量常量（dtype 由调用方决定）。
    //
    // 用途：ONNX 的一些算子需要「标量张量」而不是「Python 标量」
    // 作为实参（例如 aten::to 的 dtype、masked_fill 的 value）。
    Value* scalar_tensor(double v, at::ScalarType dtype) {
        at::Tensor t;
        if (dtype == at::kDouble) {
            t = at::scalar_tensor(v, at::TensorOptions().dtype(at::kDouble));
        } else if (dtype == at::kLong) {
            t = at::scalar_tensor(static_cast<int64_t>(v),
                                  at::TensorOptions().dtype(at::kLong));
        } else if (dtype == at::kInt) {
            t = at::scalar_tensor(static_cast<int32_t>(v),
                                  at::TensorOptions().dtype(at::kInt));
        } else {
            t = at::scalar_tensor(static_cast<float>(v),
                                  at::TensorOptions().dtype(at::kFloat));
        }
        return constant(t);
    }

    // 建一个 prim::ListConstruct 节点（用于 cat / stack 这类需要 list 的算子）。
    Value* list(const std::vector<Value*>& items,
                c10::TypePtr elem_type = nullptr) {
        Node* n = g_->create(torch::jit::prim::ListConstruct, items, 1);
        g_->block()->appendNode(n);
        if (elem_type) {
            n->output()->setType(c10::ListType::create(elem_type));
        }
        return n->output();
    }

    // 建一个 aten::sym_size 节点，并**显式**把输出类型设成 List[int]。
    //
    // 必须显式设类型的原因：aten::sym_size 的输出类型在 libtorch 里
    // 是「未指定」的，如果直接拿它去调 aten::select，
    // overload 解析会以为第一个参数是 Tensor 而挑中 select.int，
    // 运行期报
    //   "isTensor() INTERNAL ASSERT FAILED"。
    // 显式设成 List[int] 之后，select 才会正确挑到 select.t
    // （List[t] list, int idx) -> t）。
    Value* sym_size_list(Value* x) {
        Node* n = g_->create(torch::jit::Symbol::aten("sym_size"), {x}, 1);
        g_->block()->appendNode(n);
        n->output()->setType(c10::ListType::create(c10::IntType::get()));
        return n->output();
    }

    // 取 List[int] 的第 idx 个元素。
    //
    // aten::select 有两个 overload：
    //   aten::select.int(Tensor self, int dim, int index) -> Tensor
    //   aten::select.t  (List[t] list, int idx)              -> t
    // 必须用**不带后缀**的 "select"：libtorch 会根据实参个数（2 个）
    // 自动挑到 select.t；写成 "select.t" 反而报
    //   "Unknown builtin op: aten::select.t"。
    Value* list_at(Value* list, int64_t idx) {
        return call("select", list, idx);
    }

private:
    std::shared_ptr<Graph> g_;
};

}  // namespace aten_builder
}  // namespace onnx
}  // namespace torch
