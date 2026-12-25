#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 Python 侧的 onnx 包生成 C++ 侧的 ONNX schema 兜底表。

为什么要生成而不是手写
----------------------
ONNX 的算子集合很大（opset 17/18/19 一共 200+ 个算子），每个算子的
「合法输入个数」「属性名」「起始 opset 版本」三样东西都必须和官方
schema 完全一致，手写极易漏项 / 写错，而漏项的后果是导出的图在
ONNX Runtime 里直接被判 INVALID_GRAPH：

    "No Op registered for XXX with domain_version of 17"
    "Node (YYY) has input size 3 not in range [min=2, max=2]"

Python 的 onnx 包内置了官方 schema 注册表（onnx.defs），能给出精确数据。
本脚本把它导出成 C++ 头文件 onnx_schema_generated.h，让 C++ 转换器
按同一份权威数据做兜底 —— 「Python 侧怎么映射，C++ 侧就怎么映射」。

用法
----
    python3 scripts/gen_onnx_schema.py
    # 生成 pytorch/src/main/resources/org/bytedeco/pytorch/include/onnx_schema_generated.h
"""
import os
import sys

try:
    import onnx
    from onnx import defs
except ImportError:
    print("需要先安装 onnx 包：pip install onnx")
    sys.exit(1)


# 我们关心的目标 opset。
#
# 17/18/19 是主流推理框架的默认目标；20/21 是为了支持新算子：
#   * opset 21 -> MatMulNBits（int4 / int8 权重量化）
#   * opset 20 -> Gelu（官方一等公民算子）
TARGET_OPSETS = (17, 18, 19, 20, 21)

# C++ 头文件里放不下的算子（极少见，或我们从不生成）。
SKIP_OPS = {
    # 需要自定义 data type 的 RareOps 等，暂不处理
}


# ---------------------------------------------------------------------------
# 手工补充的算子
# ---------------------------------------------------------------------------
#
# 有些算子在 onnx.defs 的 schema 注册表里**查不到**，但官方规范里确实存在
# （ONNX Runtime 支持，只是 Python 端的 defs 表滞后）。这类算子在这里
# 手工补上，属性名与输入个数严格按官方 ONNX 规范。
#
# MatMulNBits（ONNX opset 21 引入，opset 22 扩展）：
#   输入：
#     A            : [M, K]       激活（T = float16 / bfloat16 / float32）
#     B            : [N, K/block, (block*bits)/8]   uint8 量化权重
#     scales       : [N * K/block]  每个 (n, k块) 一个 scale
#     zero_points  : [N * K/block]  可选，int8；对称量化时全 0
#   属性：
#     K, N          : 原始权重的 K / N
#     block_size    : 每个块多少个权重
#     bits          : 4 或 8
#     accuracy_level: 0=fp32 … 4=int8（反量化的计算精度）
#
# 参考：https://onnx.ai/onnx/operators/onnx__MatMulNBits.html
MANUAL_OPS = {
    "MatMulNBits": [
        {
            "min_inputs": 2,
            "max_inputs": 4,
            "attributes": [
                "K", "N", "accuracy_level", "bits", "block_size",
            ],
            "since_version": 21,
        },
    ],
}


def collect_schemas():
    """返回 {op_name: [OpSpec, ...]}，按 since_version 升序。"""
    table = {}
    for schema in defs.get_all_schemas_with_history():
        if schema.domain != "":
            continue
        name = schema.name
        if name in SKIP_OPS:
            continue

        # onnx 1.19 的 min_input / max_input 可能是 int，也可能是列表。
        min_in = schema.min_input
        max_in = schema.max_input
        if isinstance(min_in, (list, tuple)):
            min_in = len(min_in)
        if isinstance(max_in, (list, tuple)):
            max_in = len(max_in)
        attrs = sorted(schema.attributes.keys())

        table.setdefault(name, []).append({
            "min_inputs": min_in,
            "max_inputs": max_in,
            "attributes": attrs,
            "since_version": schema.since_version,
        })

    # 每个算子按 since_version 升序，方便 C++ 侧挑「<= opset 的最新形态」
    for name in table:
        table[name].sort(key=lambda s: s["since_version"])

    # 手工补充（官方规范里有、但 onnx.defs 表里没有的算子）。
    for name, specs in MANUAL_OPS.items():
        existing = table.setdefault(name, [])
        known = {s["since_version"] for s in existing}
        for s in specs:
            if s["since_version"] not in known:
                existing.append(dict(s))
        existing.sort(key=lambda s: s["since_version"])

    return table


def emit_cpp(table, opset):
    """生成某个 opset 下的 C++ 静态表。"""
    lines = []
    lines.append("    // 自动生成于 gen_onnx_schema.py —— 请勿手工修改。")
    lines.append("    // 数据来源：onnx %s 的官方 schema 注册表（onnx.defs）。" % onnx.__version__)
    lines.append("    // opset = %d" % opset)
    lines.append("    static const std::unordered_map<std::string, std::vector<OpSpec>>&")
    lines.append("    op_specs_opset%d() {" % opset)
    lines.append("        static const std::unordered_map<std::string, std::vector<OpSpec>> specs = {")

    for name in sorted(table.keys()):
        # 只保留在目标 opset 下**存在**的形态（since_version <= opset）
        shapes = [s for s in table[name] if s["since_version"] <= opset]
        if not shapes:
            continue
        parts = []
        for s in shapes:
            attrs = ", ".join('"%s"' % a for a in s["attributes"])
            parts.append("OpSpec{%d, %d, {%s}, %d}" % (
                s["min_inputs"], s["max_inputs"], attrs, s["since_version"]))
        lines.append('            {"%s", {%s}},' % (name, ", ".join(parts)))

    lines.append("        };")
    lines.append("        return specs;")
    lines.append("    }")
    return "\n".join(lines)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    out_path = os.path.join(
        root, "src/main/resources/org/bytedeco/pytorch/include/onnx_schema_generated.h")

    table = collect_schemas()
    print("从 onnx %s 收集到 %d 个算子" % (onnx.__version__, len(table)))

    parts = []
    parts.append("""/*
 * ONNX schema 兜底表（自动生成）
 * ==============================
 *
 * 本文件由 scripts/gen_onnx_schema.py 从 Python 侧的 onnx 包生成，
 * 请**不要手工修改** —— 需要更新时重新跑一次生成脚本即可。
 *
 * 作用
 * ----
 * ATen -> ONNX 转换时，必须保证产出的图在目标 opset 下**合法**：
 *   * 算子的输入个数在 [min_input, max_input] 范围内；
 *   * 算子的属性名是该 opset 下合法的那些；
 *   * 算子在目标 opset 下确实存在。
 *
 * 否则 ONNX Runtime 会判 INVALID_GRAPH：
 *   "No Op registered for XXX with domain_version of 17"
 *   "Node (YYY) has input size 3 not in range [min=2, max=2]"
 *   "Unrecognized attribute: alpha for operator Softplus"
 *
 * 数据来源是 onnx.defs 的官方 schema 注册表（权威、与 Python 侧一致），
 * 所以「Python 怎么映射，C++ 就怎么映射」，不会两边打架。
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace torch::onnx {
namespace schema_fallback {

// 某个算子在给定 opset 下的形态描述。
struct OpSpec {
    // 最少 / 最多输入个数。max 为 -1 表示不限。
    int min_inputs = 1;
    int max_inputs = 1;
    // 允许的属性名（空表示该算子无属性）。
    std::unordered_set<std::string> attributes;
    // 该形态对应的最小 opset 版本。
    int since_version = 1;
};
""")

    for opset in TARGET_OPSETS:
        parts.append(emit_cpp(table, opset))
        parts.append("")

    parts.append("""// 汇总表：把各 opset 的形态合到一起（查询时按 since_version 挑最新的）。
inline const std::unordered_map<std::string, std::vector<OpSpec>>&
all_op_specs() {
    static const std::unordered_map<std::string, std::vector<OpSpec>> all = [] {
        std::unordered_map<std::string, std::vector<OpSpec>> merged;
        auto merge = [&merged](const std::unordered_map<std::string, std::vector<OpSpec>>& src) {
            for (const auto& kv : src) {
                auto& dst = merged[kv.first];
                for (const OpSpec& s : kv.second) {
                    bool dup = false;
                    for (const OpSpec& d : dst) {
                        if (d.since_version == s.since_version) { dup = true; break; }
                    }
                    if (!dup) dst.push_back(s);
                }
            }
        };
        merge(op_specs_opset17());
        merge(op_specs_opset18());
        merge(op_specs_opset19());
        merge(op_specs_opset20());
        merge(op_specs_opset21());
        for (auto& kv : merged) {
            std::sort(kv.second.begin(), kv.second.end(),
                      [](const OpSpec& a, const OpSpec& b) {
                          return a.since_version < b.since_version; });
        }
        return merged;
    }();
    return all;
}

// 查询某个算子在给定 opset 下的形态；找不到返回 nullptr（表示不检查）。
inline const OpSpec* lookup_spec(const std::string& op, int64_t opset) {
    const auto& table = all_op_specs();
    auto it = table.find(op);
    if (it == table.end()) return nullptr;
    // 取该算子在 opset 之下**最新**的形态。
    const OpSpec* best = nullptr;
    for (const OpSpec& s : it->second) {
        if (s.since_version <= opset) {
            if (best == nullptr || s.since_version >= best->since_version) {
                best = &s;
            }
        }
    }
    return best;
}

}  // namespace schema_fallback
}  // namespace torch::onnx
""")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("已生成 %s" % out_path)


if __name__ == "__main__":
    main()
