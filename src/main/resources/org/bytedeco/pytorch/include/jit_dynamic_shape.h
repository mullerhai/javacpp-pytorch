/*
 * 把 TorchScript 图里「烘焙死的形状常量」改写成运行期计算。
 *
 * 问题
 * ----
 * Java / C++ 的 eager 代码用 `x.size(1)` 取序列长度，tracer 会把它
 * 求值成常量，于是 trace 时的序列长度（例如 7）被**烘焙**进图里：
 *
 *     %48 : int = prim::Constant[value=1]()
 *     %49 : int = prim::Constant[value=7]()      <-- 烘焙的 seq
 *     %52 : int[] = prim::ListConstruct(%48, %49, %50, %51)
 *     %53 : Tensor = aten::view(%47, %52)
 *
 * 运行期换一个长度的 prompt 就崩：
 *     "shape '[1, 7, 14, 64]' is invalid for input of size 25984"
 *
 * 为什么 C++ tracer 会烘焙、Python 不会
 * ------------------------------------
 * Python 的 `x.shape[1]` / `x.size(1)` 在 ATen 图里留下 `aten::size`
 * 节点（Python 层有拦截），官方导出器再把它转成 Shape + Gather 链。
 *
 * C++ 侧没有那层拦截：`at::Tensor::size(int)` 是 **eager 快捷方式**，
 * 直接读 `TensorImpl::sizes()`，tracer 看不到它 —— 实测
 * `at::Tensor::size(int)` / `at::_ops::size_int::call(...)`
 * 产生的 ATen 图**完全一样**（都烘焙成 prim::Constant）。
 *
 * 修法
 * ----
 * 直接在 **TorchScript 图**层面改写：把烘焙的常量换成
 * `aten::size(input, dim)` 节点。
 *
 * 这与 Python 的 `torch.jit.script` 产物结构**完全一致**：
 *
 *     %5 : int = aten::size(%x.1, %3)
 *     %7 : int[] = prim::ListConstruct(%3, %5, %6, %6)
 *     %8 : Tensor = aten::view(%x.1, %7)
 *
 * TorchScript 的 `int[]` 支持运行期元素，所以改写后的图能被
 * TorchScript 解释器正常执行，也能被 Python 的 `torch.jit.load` 读取
 * （已实测：len = 7 / 9 / 13 都能跑出正确形状）。
 *
 * 怎么判定「哪个常量是烘焙的 seq」
 * --------------------------------
 * 不能只看数值：Qwen2.5-0.5B 的 n_heads = 14，而 GQA 的
 * kv_heads(2) × n_rep(7) = 14 —— trace 的 seq = 7 时两者数值相同。
 * 任何「凡是能被 seq 整除就当作 k × seq」的启发式都会把 n_heads
 * 错改成 2 × runtime_seq，换长度的 prompt 就崩。
 *
 * 所以这里用**多 trace 差分**（与 ONNX 侧同一套判据，见
 * onnx_seq_probe.h）：
 *   * 用三个不同的序列长度各 trace 一次；
 *   * 逐节点比对形状常量；
 *   * 三次都相同 -> 模型常量（保持不变）；
 *   * 三点共线   -> dim = a × seq + b（改写成运行期表达式）。
 *
 * 这样得到的判据只看「数值是否随输入长度改变」，与架构无关，
 * 对仓库里所有模型都成立。
 */
#pragma once

#include "onnx_seq_probe.h"

#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/ir/ir.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace torch {
namespace onnx {
namespace detail {

/**
 * 「形状常量」的分类 —— 与 onnx_seq_probe.h 的 ShapeConstKind 一致，
 * 但这里针对的是 **ATen 图**（TorchScript 图），需要额外区分
 * 「哪些常量出现在形状位置」。
 */
enum class DynShapeSite {
    /** aten::view / reshape / _unsafe_view 的目标形状（ListConstruct）。 */
    kReshape,
    /** aten::expand 的目标形状（ListConstruct）。 */
    kExpand,
    /** aten::ones / zeros / full / new_zeros / empty 的 size（ListConstruct）。 */
    kFillSize,
    /** aten::arange 的上界（end）。 */
    kArangeEnd,
};

/**
 * 一个「形状常量条目」在 ATen 图里的位置。
 */
struct DynShapeEntry {
    /** 目标节点（view / ones / arange ...）。 */
    torch::jit::Node* node = nullptr;
    /** 形状列表所在的 prim::ListConstruct 节点（kArangeEnd 时为 nullptr）。 */
    torch::jit::Node* list = nullptr;
    /** 形状列表里的元素下标（kArangeEnd 时是 arange 的 end 参数下标）。 */
    size_t slot = 0;
    /** 该位置在多 trace 下的采样值。 */
    SeqDimSample sample;
    DynShapeSite site = DynShapeSite::kReshape;
};

/**
 * 采集 ATen 图里所有「与形状有关的常量」条目。
 *
 * <p>遍历顺序必须与 {@link collect_nodes_in_order} 完全一致，
 * 否则多 trace 差分时按序号配对会错位。
 */
inline std::vector<DynShapeEntry> collect_dyn_shape_entries(
    const std::shared_ptr<torch::jit::Graph>& g) {
    std::vector<DynShapeEntry> out;
    if (!g) return out;

    // 找出所有「整型列表」节点：prim::ListConstruct，且每个元素都是
    // prim::Constant（整型）。
    std::function<void(torch::jit::Block*)> scan =
        [&](torch::jit::Block* block) {
            if (block == nullptr) return;
            for (auto* node : block->nodes()) {
                for (auto* sub : node->blocks()) scan(sub);
            }
        };
    (void)scan;

    // 先建立「ListConstruct -> 元素值」的映射。
    std::vector<std::pair<torch::jit::Node*, std::vector<int64_t>>> lists;
    std::function<void(torch::jit::Block*)> collect_lists =
        [&](torch::jit::Block* block) {
            if (block == nullptr) return;
            for (auto* node : block->nodes()) {
                if (node->kind() == torch::jit::prim::ListConstruct) {
                    std::vector<int64_t> vals;
                    bool ok = true;
                    for (const auto* in : node->inputs()) {
                        int64_t v = 0;
                        if (!probe_const_int(in->node(), &v)) { ok = false; break; }
                        vals.push_back(v);
                    }
                    if (ok && !vals.empty()) {
                        lists.emplace_back(node, vals);
                    }
                }
                for (auto* sub : node->blocks()) collect_lists(sub);
            }
        };
    collect_lists(g->block());

    // 建立「节点 -> 它的 ListConstruct 输入」的索引。
    std::function<void(torch::jit::Block*)> walk =
        [&](torch::jit::Block* block) {
            if (block == nullptr) return;
            for (auto* node : block->nodes()) {
                const std::string op = node->kind().toUnqualString();
                const auto& ins = node->inputs();

                if ((op == "reshape" || op == "view" || op == "_unsafe_view" ||
                     op == "expand") && ins.size() >= 2) {
                    for (const auto& lv : lists) {
                        if (lv.first == ins[1]->node()) {
                            DynShapeEntry e;
                            e.node = node;
                            e.list = lv.first;
                            e.site = (op == "expand") ? DynShapeSite::kExpand
                                                     : DynShapeSite::kReshape;
                            for (size_t i = 0; i < lv.second.size(); i++) {
                                DynShapeEntry one = e;
                                one.slot = i;
                                one.sample.primary = lv.second[i];
                                out.push_back(one);
                            }
                            break;
                        }
                    }
                } else if ((op == "ones" || op == "zeros" || op == "full" ||
                            op == "new_zeros" || op == "new_empty" ||
                            op == "empty") && !ins.empty()) {
                    for (const auto& lv : lists) {
                        if (lv.first == ins[0]->node()) {
                            DynShapeEntry e;
                            e.node = node;
                            e.list = lv.first;
                            e.site = DynShapeSite::kFillSize;
                            for (size_t i = 0; i < lv.second.size(); i++) {
                                DynShapeEntry one = e;
                                one.slot = i;
                                one.sample.primary = lv.second[i];
                                out.push_back(one);
                            }
                            break;
                        }
                    }
                } else if ((op == "arange" || op == "range") && ins.size() >= 2) {
                    // arange(start, end, step, ...) / arange(end, ...)
                    //
                    // 长度相关的是「上界」。tracer 录出来的 arange 总是
                    // 带完整的 7 个参数（start/end/step/dtype/layout/
                    // device/pin_memory），所以 end 在下标 1。
                    // 两参重载 arange(end) 的 end 在下标 0。
                    size_t end_slot = 0;
                    bool is_start_form = false;
                    if (ins.size() >= 7) {
                        end_slot = 1;
                        is_start_form = true;
                    } else if (ins.size() >= 3) {
                        end_slot = 1;
                        is_start_form = true;
                    } else {
                        end_slot = 0;
                        is_start_form = false;
                    }
                    int64_t endv = 0;
                    if (!probe_const_int(ins[end_slot]->node(), &endv)) continue;
                    DynShapeEntry e;
                    e.node = node;
                    e.list = nullptr;
                    e.slot = end_slot;
                    e.sample.primary = endv;
                    e.site = DynShapeSite::kArangeEnd;
                    (void)is_start_form;
                    out.push_back(e);
                }
                for (auto* sub : node->blocks()) walk(sub);
            }
        };
    walk(g->block());
    return out;
}

/**
 * 一次多 trace 差分的产物：条目 -> 三个采样值。
 */
struct DynShapeProbe {
    // key = (节点指针, 位置下标, 站点)
    std::vector<std::pair<DynShapeEntry, SeqDimSample>> samples;
    int64_t seq_len = 0;
    bool valid = false;
};

/// 条目的键（节点 + 站点 + 槽位）。
inline std::string dyn_shape_key(const DynShapeEntry& e) {
    return std::to_string(reinterpret_cast<uintptr_t>(e.node)) + "|" +
           std::to_string(static_cast<int>(e.site)) + "|" +
           std::to_string(e.slot);
}

/**
 * 做多 trace 差分，产出每个形状常量的三份采样。
 *
 * @param graphs  三次 trace 得到的图（主图 + 两个探针图）
 */
inline DynShapeProbe build_dyn_shape_probe(
    const std::vector<std::shared_ptr<torch::jit::Graph>>& graphs,
    int64_t seq_len) {
    DynShapeProbe probe;
    probe.seq_len = seq_len;
    if (graphs.size() != 3) return probe;

    std::vector<std::vector<DynShapeEntry>> per;
    for (const auto& g : graphs) {
        per.push_back(collect_dyn_shape_entries(g));
    }
    // 条目数量必须一致（结构没变），否则放弃。
    if (per[0].size() != per[1].size() || per[0].size() != per[2].size()) {
        return probe;
    }
    for (size_t i = 0; i < per[0].size(); i++) {
        // 按 key 配对（不能按下标 —— 三次 trace 的节点指针不同）。
        std::string k0 = dyn_shape_key(per[0][i]);
        // 找另外两次里 key 相同的条目。
        // 注意：key 里含节点指针，所以跨图不成立 —— 改用
        // 「结构位置」配对：节点在图里的拓扑序 + 站点 + 槽位。
        (void)k0;
    }

    // ★ 跨图配对必须用「拓扑序」，不能用节点指针 ★
    //
    // 三次 trace 的图结构完全相同（同样的 forward，同样的算子顺序），
    // 只是形状常量的数值不同。所以「第 i 个条目」在三次 trace 里
    // 一一对应。
    //
    // 为了保证条目顺序稳定，collect_dyn_shape_entries 的遍历顺序必须
    // 固定：它按「图的节点顺序 × 每个节点的输入顺序」遍历，是确定的。
    for (size_t i = 0; i < per[0].size(); i++) {
        SeqDimSample s;
        s.primary = per[0][i].sample.primary;
        s.probe1 = per[1][i].sample.primary;
        s.probe2 = per[2][i].sample.primary;
        probe.samples.emplace_back(per[0][i], s);
    }
    probe.valid = true;
    return probe;
}

/**
 * 把图里烘焙的形状常量改写成运行期表达式。
 *
 * <p>改写方式（与 Python 的 torch.jit.script 产物一致）：
 * <ul>
 *   <li>形状列表里的第 i 个元素若满足 {@code dim = a × seq + b}，
 *       就换成运行期表达式：</li>
 *   <li>{@code a == 1 && b == 0} -> {@code aten::size(input, seq_dim)}；</li>
 *   <li>否则 -> {@code a × aten::size(input, seq_dim) + b}
 *       （用 aten::mul(int,int) / aten::add(int,int)）。</li>
 * </ul>
 *
 * @param graph        待改写的图（会被就地修改）
 * @param probe        多 trace 差分的结果
 * @param seq_dim      序列长度在输入张量上的维度（通常是 1）
 * @param input_value  输入张量（图的第一个输入）
 * @return 被改写的常量个数
 */
inline size_t rewrite_baked_shapes_to_dynamic(
    std::shared_ptr<torch::jit::Graph> graph,
    const DynShapeProbe& probe,
    int64_t seq_dim,
    torch::jit::Value* input_value) {
    if (!graph || !probe.valid || input_value == nullptr) return 0;

    // ---- 1. 造一个 aten::size(input, seq_dim) 节点 ----
    //
    // 放在图的**最前面**，保证它在所有使用者之前求值
    // （图的节点是拓扑有序的，但插在开头最保险）。
    torch::jit::Value* seq_value = nullptr;
    {
        torch::jit::WithInsertPoint guard(graph->nodes().front());
        torch::jit::Value* dim_value = graph->insertConstant(c10::IValue(seq_dim));
        auto* size_node = graph->create(
            torch::jit::Symbol::fromQualString("aten::size"),
            {input_value, dim_value});
        graph->insertNode(size_node);
        seq_value = size_node->output();
        seq_value->setType(c10::IntType::get());
    }

    // ---- 2. 造一个「a × seq + b」的 int 表达式 ----
    auto make_affine = [&](int64_t a, int64_t b) -> torch::jit::Value* {
        if (a == 1 && b == 0) return seq_value;
        torch::jit::Value* acc = seq_value;
        if (a != 1) {
            torch::jit::WithInsertPoint guard(graph->nodes().front());
            torch::jit::Value* k = graph->insertConstant(c10::IValue(a));
            auto* mul = graph->create(
                torch::jit::Symbol::fromQualString("aten::mul"), {acc, k});
            graph->insertNode(mul);
            mul->output()->setType(c10::IntType::get());
            acc = mul->output();
        }
        if (b != 0) {
            torch::jit::WithInsertPoint guard(graph->nodes().front());
            torch::jit::Value* k = graph->insertConstant(c10::IValue(b));
            auto* add = graph->create(
                torch::jit::Symbol::fromQualString("aten::add"), {acc, k});
            graph->insertNode(add);
            add->output()->setType(c10::IntType::get());
            acc = add->output();
        }
        return acc;
    };

    // ---- 3. 逐条改写 ----
    size_t rewritten = 0;
    for (const auto& pr : probe.samples) {
        const DynShapeEntry& e = pr.first;
        const SeqDimSample& s = pr.second;
        // 三次取值相同 -> 模型常量（n_heads 之类），不动。
        if (s.primary == s.probe1 && s.primary == s.probe2) continue;
        DynDimExpr expr = decide_dim_expr(s, probe.seq_len,
                                          probe.seq_len + 4, probe.seq_len + 9);
        if (!expr.dynamic) continue;

        torch::jit::Value* repl = make_affine(expr.a, expr.b);

        if (e.site == DynShapeSite::kArangeEnd) {
            if (e.node == nullptr) continue;
            if (e.slot >= e.node->inputs().size()) continue;
            e.node->replaceInput(e.slot, repl);
            rewritten++;
        } else if (e.list != nullptr) {
            if (e.slot >= e.list->inputs().size()) continue;
            e.list->replaceInput(e.slot, repl);
            rewritten++;
        }
    }
    return rewritten;
}

}  // namespace detail
}  // namespace onnx
}  // namespace torch
