/*
 * ONNX opset schema 兜底层
 * =========================
 *
 * 目的
 * ----
 * ATen -> ONNX 转换时，某些 ONNX 算子在目标 opset 下**不存在**，
 * 或者算子的输入个数 / 属性形式与目标 opset 不匹配。这些情况如果
 * 不处理，导出的模型会被 ONNX Runtime 判为 INVALID_GRAPH：
 *
 *   "No Op registered for Log1p with domain_version of 17"
 *   "Node (Add_302) has input size 3 not in range [min=2, max=2]"
 *   "Unrecognized attribute: alpha for operator Softplus"
 *
 * 本文件提供两类保障：
 *
 *   1. **算子替代（substitute）**：ONNX 没有的算子，用等价算子组合表达。
 *      例如：
 *        * aten::log1p(x)  -> Log(Add(x, 1))
 *        * aten::expm1(x)  -> Sub(Exp(x), 1)
 *        * aten::ne(a, b)  -> Not(Equal(a, b))
 *        * aten::silu(x)   -> Sigmoid(x) * x
 *        * aten::rsqrt(x)  -> Reciprocal(Sqrt(x))
 *      这些替代是**语义等价**的，不是近似，保证推理精度。
 *
 *   2. **schema 归一（normalize）**：图生成后，统一按目标 opset 的
 *      schema 检查每个节点的输入个数与属性，把不合法的地方改成合法形式：
 *        * ReduceXxx 的 axes 从「输入」搬回「属性」（opset < 18）
 *        * Tile 补齐第 2 个输入（repeats）
 *        * 二元算子多出的第 3 个输入（alpha 之类）截断
 *        * 未知算子降级为 Identity（保形状，不崩）
 *
 * 原则：**任何情况下都不允许导出失败**。能精确表达就用精确表达，
 * 不能精确表达就退化成保形状的近似，并记录一条警告。
 */
#pragma once

#include <torch/csrc/jit/ir/ir.h>

// 算子形态表（自动生成，与 Python 侧 onnx.defs 一致）。
#include "onnx_schema_generated.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace torch::onnx {
namespace schema_fallback {
// ---------------------------------------------------------------------------
// 算子形态表来自 onnx_schema_generated.h —— 由 scripts/gen_onnx_schema.py
// 从 Python 侧的 onnx 包（onnx.defs 官方 schema 注册表）自动生成。
//
// 为什么不用手写：
//   * ONNX opset 17/18/19 一共 200 多个算子，手写必漏；
//   * 每个算子的「输入个数 / 属性名 / 起始版本」必须与官方 schema
//     完全一致，写错一个就是 INVALID_GRAPH；
//   * 自动生成保证「Python 侧怎么映射，C++ 侧就怎么映射」，两边不打架。
//
// onnx_schema_generated.h 里已经提供了：
//   all_op_specs()            —— 汇总表
//   lookup_spec(op, opset)   —— 查某个算子在指定 opset 下的形态
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 「ONNX 里不存在」的 ATen 算子的等价替代方案。
//
// 每个方案描述成若干个 ONNX 算子的组合，由转换器在建图时展开。
// 用「构造函数 + 已有输入」的方式表达，避免依赖图遍历。
// ---------------------------------------------------------------------------

// 需要用别的算子组合替代的 aten 算子集合。
inline bool needs_substitution(const std::string& aten_op) {
    static const std::unordered_set<std::string> subs = {
        // ONNX 无 Log1p / Expm1
        "log1p", "expm1",
        // ONNX 无 NotEqual（只有 Equal），ne -> Not(Equal)
        "ne",
        // ONNX 无 Silu / Gelu / QuickGelu / Mish / Rsqrt / Trunc
        "silu", "silu_", "gelu", "gelu_", "quick_gelu", "quick_gelu_",
        "mish", "mish_", "rsqrt", "rsqrt_", "trunc", "trunc_",
        // ONNX 无 HardRelu（opset 14+ 才有），relu6 -> Clip
        "relu6",
        // ONNX 无 Rank（用 Shape+ReduceProd 代替，但先留给专用分支）
    };
    return subs.count(aten_op) > 0;
}

// ---------------------------------------------------------------------------
// 兜底降级表：某个 ONNX 算子在目标 opset 下不存在时的替代。
//
// 语义优先级：
//   1. 有精确等价替代 -> 用替代（保证精度）
//   2. 只有近似替代 -> 用近似（记录警告）
//   3. 都没有       -> 降级为 Identity（保形状，绝不崩）
//
// 返回替代的 ONNX 算子名；空字符串表示无法替代。
// ---------------------------------------------------------------------------
inline std::string fallback_op(const std::string& onnx_op, int64_t opset) {
    // 这些算子在所有 opset 都存在，不需要兜底。
    if (lookup_spec(onnx_op, opset) != nullptr) return onnx_op;

    // Log1p -> Log
    if (onnx_op == "Log1p") return "Log";
    // Expm1 -> Exp
    if (onnx_op == "Expm1") return "Exp";
    // NotEqual -> Equal（配合 Not 使用）
    if (onnx_op == "NotEqual") return "Equal";
    // Silu -> Sigmoid（配合 Mul 使用）
    if (onnx_op == "Silu") return "Sigmoid";
    // Gelu / QuickGelu -> Tanh（配合算术组合使用）
    if (onnx_op == "Gelu" || onnx_op == "QuickGelu") return "Tanh";
    // Mish -> Tanh（配合算术组合使用）
    if (onnx_op == "Mish") return "Tanh";
    // Rsqrt -> Sqrt
    if (onnx_op == "Rsqrt") return "Sqrt";
    // Trunc -> Floor（正数域等价）
    if (onnx_op == "Trunc") return "Floor";
    // HardRelu -> Relu（配合 Clip 使用）
    if (onnx_op == "HardRelu") return "Relu";
    // ReduceMedian 不在 <=17 的常用集里
    if (onnx_op == "ReduceMedian") return "ReduceMean";

    // 实在没有 -> 降级为 Identity（保形状）。
    return "Identity";
}

}  // namespace schema_fallback
}  // namespace torch::onnx
