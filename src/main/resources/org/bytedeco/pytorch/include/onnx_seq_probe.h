/*
 * 「双 trace 差分」——判定形状常量是否真的随序列长度变化。
 *
 * 背景
 * ----
 * Java / C++ 的 eager 代码用 `x.size(1)` 取序列长度，tracer 会把它
 * 求值成常量，于是 trace 时的 seq 被烘焙进 Reshape 的目标形状。
 * 转换器需要把这些维度改写成运行期计算（Shape + Gather）。
 *
 * 但「哪些维度是烘焙的 seq」**无法**用单次 trace 判定，因为：
 *
 *   Qwen2.5-0.5B:  n_heads = 14
 *   GQA 合并:      kv_heads(2) × n_rep(n_heads/n_kv_heads = 7) = 14
 *
 * 在 trace 时的 seq = 7 下，14 同时是「模型常量」和「2 × seq」。
 * 任何只看**数值**的启发式（「凡是能被 seq 整除就当作 k × seq」）
 * 都会把 n_heads 错改成 2 × runtime_seq，于是换长度的 prompt 就崩：
 *
 *   "Reshape_40 ... Input shape:{1,3,896}, requested shape:{1,3,6,64}"
 *
 * 通用解法：多 trace 差分
 * ----------------------
 * 用**多个不同的序列长度**各 trace 一次，逐**节点**比对形状常量：
 *
 *   * 所有 trace 的值**相同** -> 它是模型常量（如 n_heads=14），
 *     必须保持不变；
 *   * 值**不同** -> 它真的随 seq 变化，改写成运行期表达式。
 *
 * 这个判据**只看数值是否随输入长度改变**，不依赖任何具体架构，
 * 因此对仓库里所有模型都成立（不是单模型 hack）。
 *
 * 按节点比对（而不是按数值全局比对）
 * --------------------------------
 * 同一个数值在不同位置语义可能不同：n_heads=14 是常量，而
 * kv_heads × n_rep=14 里的 14 其实是 2 × seq（真的随 seq 变）。
 * 若按「全局数值集合」比对，这两者会混为一谈。
 * 因此必须**逐节点**（按拓扑序号）配对各次 trace 的对应节点，
 * 只在该节点自己的位置上比较。
 *
 * 线性关系推断
 * ------------
 * 对于随 seq 变化的维度，用两个探针长度解出线性关系
 *
 *     dim = a × seq + b
 *
 * 这样一次覆盖所有常见形态：
 *     seq        -> a=1, b=0
 *     k × seq    -> a=k, b=0
 *     seq + 1    -> a=1, b=1
 *     2×seq + 1  -> a=2, b=1
 *
 * 第三个探针用来**验证**线性假设（三点共线才采信），
 * 不共线说明该维度不是 seq 的线性函数，此时保守地保持常量。
 */
#pragma once

#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/api/include/torch/jit.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace torch {
namespace onnx {
namespace detail {

// 从一个 prim::Constant 读出整数标量。
inline bool probe_const_int(const torch::jit::Node* n, int64_t* out) {
    if (!n) return false;
    if (n->kind() != torch::jit::prim::Constant) return false;
    if (!n->hasAttributeS("value")) return false;
    // 属性类型要按 kindOfS 判：prim::Constant[value=1] 存的是 int 属性，
    // 而 Tensor 属性走另一条分支（见 onnx_aten_converter.h 的 read_constant）。
    const auto kind = n->kindOfS("value");
    if (kind == torch::jit::AttributeKind::i) {
        *out = n->i(c10::attr::value);
        return true;
    }
    if (kind == torch::jit::AttributeKind::ival) {
        c10::IValue iv = n->ival(c10::attr::value);
        if (iv.isInt()) {
            *out = iv.toInt();
            return true;
        }
    }
    return false;
}

// 读出一个「整型列表」常量（prim::ListConstruct 里的 int 元素）。
inline bool probe_const_int_list(const torch::jit::Node* n,
                                 std::vector<int64_t>* out) {
    out->clear();
    if (!n) return false;
    if (n->kind() != torch::jit::prim::ListConstruct) return false;
    bool any = false;
    for (const torch::jit::Value* v : n->inputs()) {
        int64_t iv = 0;
        if (!probe_const_int(v->node(), &iv)) return false;
        out->push_back(iv);
        any = true;
    }
    return any;
}

// 形状常量的种类。
enum ShapeConstKind {
    SHAPE_CONST_RESHAPE = 0,   // reshape / view 的目标形状
    SHAPE_CONST_EXPAND  = 1,   // expand 的目标形状
    SHAPE_CONST_ARANGE = 2,   // arange / range 的上界
};

// 一个维度在各次 trace 中的取值。
struct SeqDimSample {
    int64_t primary = 0;   // 主 trace（seq = L）
    int64_t probe1 = 0;    // 探针 1（seq = L1）
    int64_t probe2 = 0;    // 探针 2（seq = L2）
};

// 单个节点的探针结果。
struct SeqProbeEntry {
    size_t node_index = 0;      // 拓扑序里的节点序号
    int kind = SHAPE_CONST_RESHAPE;
    std::vector<SeqDimSample> dims;
    // 对 SHAPE_CONST_ARANGE：上界所在的输入下标（1 = end）。
    int scalar_slot = -1;
};

// 一个「形状常量」条目：它属于哪个节点、该节点的形状参数是什么。
struct ShapeConstEntry {
    size_t node_index = 0;
    int kind = SHAPE_CONST_RESHAPE;
    std::vector<int64_t> values;
    int scalar_slot = -1;
};

// 按拓扑序遍历图，收集所有「进入形状位置」的整型常量。
//
// 遍历顺序必须与转换器里的 aten_nodes 收集顺序**完全一致**，
// 否则按 node_index 配对会错位。
inline std::vector<torch::jit::Node*> collect_nodes_in_order(
    const std::shared_ptr<torch::jit::Graph>& g) {
    std::vector<torch::jit::Node*> nodes;
    std::function<void(torch::jit::Block*)> collect =
        [&](torch::jit::Block* b) {
            for (torch::jit::Node* n : b->nodes()) {
                nodes.push_back(n);
                for (auto* sub : n->blocks()) collect(sub);
            }
        };
    if (g && g->block()) collect(g->block());
    return nodes;
}

inline std::vector<ShapeConstEntry> collect_shape_consts(
    const std::shared_ptr<torch::jit::Graph>& g) {
    std::vector<ShapeConstEntry> out;
    std::vector<torch::jit::Node*> nodes = collect_nodes_in_order(g);

    // 调试：ONNX_SEQ_PROBE_DEBUG=1 时打印采集到的形状常量。
    bool dbg = std::getenv("ONNX_SEQ_PROBE_DEBUG") != nullptr;
    if (dbg) {
        fprintf(stderr, "[探针] 节点总数 = %zu\n", nodes.size());
    }

    for (size_t idx = 0; idx < nodes.size(); ++idx) {
        torch::jit::Node* n = nodes[idx];
        // 注意：toUnqualString() **会剥离命名空间前缀** ——
        // "aten::view" -> "view"，"prim::ListConstruct" -> "ListConstruct"。
        // 所以这里必须用不带前缀的名字来匹配。
        const std::string op = n->kind().toUnqualString();
        const auto& ins = n->inputs();

        if (op == "reshape" || op == "view" || op == "_unsafe_view") {
            if (ins.size() < 2) continue;
            std::vector<int64_t> vals;
            if (probe_const_int_list(ins[1]->node(), &vals) && !vals.empty()) {
                ShapeConstEntry e;
                e.node_index = idx;
                e.kind = SHAPE_CONST_RESHAPE;
                e.values = vals;
                if (dbg) {
                    std::string vs;
                    for (size_t k = 0; k < vals.size(); ++k) {
                        if (k) vs += ",";
                        vs += std::to_string(vals[k]);
                    }
                    fprintf(stderr, "[探针] node#%zu %s shape=[%s]\n",
                            idx, op.c_str(), vs.c_str());
                }
                out.push_back(e);
            }
        } else if (op == "expand") {
            if (ins.size() < 2) continue;
            std::vector<int64_t> vals;
            if (probe_const_int_list(ins[1]->node(), &vals) && !vals.empty()) {
                ShapeConstEntry e;
                e.node_index = idx;
                e.kind = SHAPE_CONST_EXPAND;
                e.values = vals;
                out.push_back(e);
            }
        } else if (op == "ones" || op == "zeros" || op == "full" ||
                   op == "new_zeros" || op == "empty" || op == "new_empty" ||
                   op == "zeros_like" || op == "ones_like" || op == "full_like") {
            // aten::ones(int[] size, ...) 造出的张量形状。
            //
            // 典型场景：Java 侧 ModelingAttention.causalMaskOnDevice 用
            // ones({T, T}) 造 causal mask —— 这里的 [T, T] 会被烘焙成
            // [7, 7]，运行期换长度就报
            //   "Add_275 ... Attempting to broadcast an axis by a
            //    dimension other than 1. 7 by 64"
            //
            // zeros_like / ones_like 的形状来自**输入张量**，不是常量列表，
            // 所以不在这里采集（它们的形状会随上游自动跟着变）。
            if (op == "zeros_like" || op == "ones_like" || op == "full_like") {
                continue;
            }
            if (ins.empty()) continue;
            std::vector<int64_t> vals;
            if (probe_const_int_list(ins[0]->node(), &vals) && !vals.empty()) {
                ShapeConstEntry e;
                e.node_index = idx;
                e.kind = SHAPE_CONST_RESHAPE;
                e.values = vals;
                if (dbg) {
                    std::string vs;
                    for (size_t k = 0; k < vals.size(); ++k) {
                        if (k) vs += ",";
                        vs += std::to_string(vals[k]);
                    }
                    fprintf(stderr, "[探针] node#%zu %s size=[%s]\n",
                            idx, op.c_str(), vs.c_str());
                }
                out.push_back(e);
            }
        } else if (op == "arange" || op == "range") {
            // arange(start, end, step) / range(start, end, step)
            // 「end」是长度相关的那个（RoPE position / causal mask）。
            // 输入个数可能是 2 或 3，step 一定在最后。
            if (ins.size() < 2) continue;
            int64_t slot = static_cast<int64_t>(ins.size()) - 2;
            if (slot < 0) continue;
            int64_t endv = 0;
            if (!probe_const_int(ins[static_cast<size_t>(slot)]->node(), &endv)) {
                continue;
            }
            ShapeConstEntry e;
            e.node_index = idx;
            e.kind = SHAPE_CONST_ARANGE;
            e.scalar_slot = static_cast<int>(slot);
            e.values.push_back(endv);
            out.push_back(e);
        }
    }
    return out;
}

// 多 trace 差分的最终结果。
struct SeqProbe {
    // 节点拓扑序号 -> 该节点的维度采样
    std::map<size_t, SeqProbeEntry> entries;
    // 三次 trace 的序列长度。
    int64_t seq_len = 0;
    int64_t probe_len1 = 0;
    int64_t probe_len2 = 0;
    bool valid = false;
};

// 把三次 trace 的形状常量合并成 SeqProbe。
inline SeqProbe build_seq_probe(
    const std::vector<ShapeConstEntry>& a,
    const std::vector<ShapeConstEntry>& b,
    const std::vector<ShapeConstEntry>& c,
    int64_t seq_len, int64_t probe_len1, int64_t probe_len2) {
    SeqProbe probe;
    probe.seq_len = seq_len;
    probe.probe_len1 = probe_len1;
    probe.probe_len2 = probe_len2;
    bool dbg = std::getenv("ONNX_SEQ_PROBE_DEBUG") != nullptr;
    if (a.size() != b.size() || a.size() != c.size()) {
        if (dbg) {
            fprintf(stderr, "[探针] 条目数不一致: a=%zu b=%zu c=%zu -> 放弃\n",
                    a.size(), b.size(), c.size());
        }
        return probe;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].node_index != b[i].node_index ||
            a[i].node_index != c[i].node_index) {
            if (dbg) {
                fprintf(stderr,
                        "[探针] node_index 错位 @%zu: %zu / %zu / %zu -> 放弃\n",
                        i, a[i].node_index, b[i].node_index, c[i].node_index);
            }
            return probe;
        }
        if (a[i].kind != b[i].kind || a[i].kind != c[i].kind) {
            if (dbg) {
                fprintf(stderr, "[探针] kind 不一致 @%zu -> 放弃\n", i);
            }
            return probe;
        }
        if (a[i].values.size() != b[i].values.size() ||
            a[i].values.size() != c[i].values.size()) {
            if (dbg) {
                fprintf(stderr, "[探针] values.size 不一致 @%zu -> 放弃\n", i);
            }
            return probe;
        }
        SeqProbeEntry e;
        e.node_index = a[i].node_index;
        e.kind = a[i].kind;
        e.scalar_slot = a[i].scalar_slot;
        for (size_t d = 0; d < a[i].values.size(); ++d) {
            SeqDimSample s;
            s.primary = a[i].values[d];
            s.probe1 = b[i].values[d];
            s.probe2 = c[i].values[d];
            e.dims.push_back(s);
        }
        if (dbg) {
            std::string vs;
            for (size_t d = 0; d < e.dims.size(); ++d) {
                if (d) vs += ",";
                vs += std::to_string(e.dims[d].primary) + "/" +
                      std::to_string(e.dims[d].probe1) + "/" +
                      std::to_string(e.dims[d].probe2);
            }
            fprintf(stderr, "[探针] node#%zu kind=%d dims=[%s]\n",
                    e.node_index, e.kind, vs.c_str());
        }
        probe.entries[e.node_index] = e;
    }
    probe.valid = true;
    return probe;
}

// 一个维度的运行期表达式：dim = a × seq + b。
struct DynDimExpr {
    bool dynamic = false;  // false = 保持常量
    int64_t a = 0;
    int64_t b = 0;
};

// 根据三次采样判定某个维度的运行期表达式。
//
// 规则：
//   * 三次取值完全相同 -> 常量（模型常量，如 n_heads=14）。
//   * 三点共线 -> dim = a × seq + b（a、b 由任意两点解出，第三点验证）。
//   * 不共线 -> 保守保持常量（该维度不是 seq 的线性函数）。
inline DynDimExpr decide_dim_expr(const SeqDimSample& s,
                                  int64_t L, int64_t L1, int64_t L2) {
    DynDimExpr r;
    if (s.primary == s.probe1 && s.primary == s.probe2) {
        return r;  // 常量
    }
    if (L == L1 || L == L2 || L1 == L2) return r;

    // 由 (L, primary) 与 (L1, probe1) 解 a、b。
    int64_t num = s.primary - s.probe1;
    int64_t den = L - L1;
    if (num % den != 0) return r;  // 非整数斜率 -> 不采信
    int64_t a = num / den;
    int64_t b = s.primary - a * L;

    // 用第三个点验证线性假设。
    if (a * L2 + b != s.probe2) return r;

    // 斜率为 0 说明它其实没变（上面已排除，这里是防御性判断）。
    if (a == 0) return r;

    r.dynamic = true;
    r.a = a;
    r.b = b;
    return r;
}

}  // namespace detail
}  // namespace onnx
}  // namespace torch
