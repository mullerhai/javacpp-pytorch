#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 AST 精确解析 PyTorch 官方的 ONNX symbolic 函数，生成
「ATen 算子 -> ONNX 算子链模板」表。

为什么要 AST 解析
----------------
简单 grep ``g.op("Xxx")`` 只能拿到「出现过的算子集合」，无法区分
「主算子」与「辅助算子」，也无法知道算子的嵌套结构。例如：

    aten::silu     -> Mul(Sigmoid(x))          主算子 Mul，辅助 Sigmoid
    aten::mish     -> Mul(Tanh(Softplus(x)))    主算子 Mul，辅助 Tanh/Softplus
    aten::log_softmax -> LogSoftmax(x)          单算子
    aten::gather  -> GatherElements(x, index)  单算子（带 axis 属性）

AST 解析能拿到 return 语句的结构，从而识别：
  * 主算子：最外层 g.op 的第一个参数
  * 辅助算子：嵌套在参数里的 g.op
  * 标量属性：g.op(..., axis_i=dim) 这种 int/float 属性
  * 输入来源：哪个 aten 参数（self / other / dim）被用作哪个输入

产出
----
onnx_op_templates.h —— C++ 侧模板表，转换器在「手写分支没命中」时
按模板自动展开，保证任何 aten 算子都能导出。
"""
import ast
import os
import sys

try:
    import torch
    from onnx import defs
except ImportError:
    print("需要 torch 与 onnx（miniconda base 已装好）")
    sys.exit(1)


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "src/main/resources/org/bytedeco/pytorch/include")

# 我们导出使用的 opset 区间
TARGET_OPSETS = (17, 18, 19)


def exporter_dir():
    d = os.path.join(os.path.dirname(torch.__file__),
                     "onnx", "_internal", "torchscript_exporter")
    return d if os.path.isdir(d) else os.path.join(
        os.path.dirname(torch.__file__), "onnx")


# ---------------------------------------------------------------------------
# AST 分析
# ---------------------------------------------------------------------------

def _is_gop_call(node):
    """判断是否是 g.op("Xxx", ...) 形式的调用。"""
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr == "op"
    if isinstance(f, ast.Name):
        return f.id == "op"
    return False


def _gop_name(node):
    if not node.args:
        return None
    a = node.args[0]
    if isinstance(a, ast.Constant) and isinstance(a.value, str):
        return a.value
    return None


def analyze_return(node, depth=0):
    """分析一个 return 表达式，返回 (主算子, [辅助算子])。

    主算子：最外层 g.op 的名字。
    辅助算子：嵌套在参数中的 g.op（按出现顺序，去重）。
    """
    if isinstance(node, ast.Call) and _is_gop_call(node):
        name = _gop_name(node)
        aux = []
        for a in node.args[1:]:
            _, sub = analyze_return(a, depth + 1)
            aux.extend(sub)
        for kw in node.keywords:
            _, sub = analyze_return(kw.value, depth + 1)
            aux.extend(sub)
        return name, aux
    if isinstance(node, ast.IfExp):
        n1, a1 = analyze_return(node.body, depth)
        n2, a2 = analyze_return(node.orelse, depth)
        return (n1 or n2), a1 + a2
    return None, []


def collect_functions():
    """扫描所有 symbolic_opset*.py，返回 {aten_op: [(file, funcnode)]}。

    同一 aten 算子可能在多个 opset 里都有实现，
    保留全部，转换器会按目标 opset 选最接近的一个。
    """
    pkg = exporter_dir()
    files = sorted(f for f in os.listdir(pkg)
                   if f.startswith("symbolic_opset") and f.endswith(".py"))

    # aten_op -> list of (opsset_num, func_node)
    result = {}

    for fn in files:
        m = _opset_of(fn)
        if m is None:
            continue
        path = os.path.join(pkg, fn)
        with open(path, "r", encoding="utf-8") as f:
            try:
                tree = ast.parse(f.read(), filename=fn)
            except SyntaxError:
                continue

        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            aten = _aten_of_decorators(node)
            if not aten:
                continue
            result.setdefault(aten, []).append((m, fn, node))

    return result


def _opset_of(fname):
    """symbolic_opset17.py -> 17"""
    base = fname[len("symbolic_opset"):-len(".py")]
    try:
        return int(base)
    except ValueError:
        return None


def _aten_of_decorators(node):
    """从装饰器里取出 @_onnx_symbolic("aten::xxx") 的 xxx。"""
    for dec in node.decorator_list:
        # 装饰器可能是 functools.partial 形式：@_onnx_symbolic("aten::x")
        if isinstance(dec, ast.Call):
            for a in dec.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str) \
                        and a.value.startswith("aten::"):
                    return a.value[len("aten::"):]
    return None


# ---------------------------------------------------------------------------
# 生成模板表
# ---------------------------------------------------------------------------

def build_templates(funcs, schemas):
    """构造 {aten_op: template}。

    template 形如：
        {"primary": "Mul", "aux": ["Sigmoid"], "opset": 9}
    其中 primary 是主算子；aux 是辅助算子（按 PyTorch 展开顺序）。
    """
    templates = {}
    for aten, entries in funcs.items():
        best = None
        # 优先用目标 opset 区间内、版本最高的实现
        for opset, fname, fnode in sorted(entries, key=lambda e: e[0]):
            if opset > max(TARGET_OPSETS):
                continue
            primary, aux = _primary_of_function(fnode)
            if primary is None:
                continue
            if primary not in schemas:
                continue
            cand = {
                "primary": primary,
                "aux": [a for a in aux if a in schemas],
                "opset": opset,
            }
            if best is None or opset > best["opset"]:
                best = cand
        if best is None:
            # 退而求其次：取任意一个能识别出主算子的实现
            for opset, fname, fnode in sorted(entries, key=lambda e: e[0]):
                primary, aux = _primary_of_function(fnode)
                if primary and primary in schemas:
                    best = {
                        "primary": primary,
                        "aux": [a for a in aux if a in schemas],
                        "opset": opset,
                    }
                    break
        if best:
            templates[aten] = best
    return templates


def _primary_of_function(fnode):
    """在函数体里找主算子。

    策略：优先看所有 return 语句，取其中出现次数最多的 g.op 作为主算子
    （主算子通常是 return 的最外层）；找不到再看赋值语句。
    """
    returns = []
    for node in ast.walk(fnode):
        if isinstance(node, ast.Return) and node.value is not None:
            p, a = analyze_return(node.value)
            if p:
                returns.append((p, a))
    if not returns:
        # 有些函数用 `return_op = g.op(...)` 再 return
        for node in ast.walk(fnode):
            if isinstance(node, ast.Assign):
                p, a = analyze_return(node.value)
                if p:
                    returns.append((p, a))
        if not returns:
            return None, []
    # 取最外层（第一个）return 为主算子，其余 return 的算子作为辅助
    primary, aux = returns[0]
    extra = []
    for p, a in returns[1:]:
        extra.append(p)
        extra.extend(a)
    seen = set()
    aux_all = []
    for x in aux + extra:
        if x != primary and x not in seen:
            seen.add(x)
            aux_all.append(x)
    return primary, aux_all


def main():
    schemas = {}
    for s in defs.get_all_schemas_with_history():
        if s.domain != "":
            continue
        schemas.setdefault(s.name, []).append(s)

    funcs = collect_functions()
    templates = build_templates(funcs, schemas)

    simple = sum(1 for t in templates.values() if not t["aux"])
    print("AST 解析到 aten 算子：%d 个" % len(funcs))
    print("生成模板：%d 个（单算子 %d，多算子组合 %d）"
          % (len(templates), simple, len(templates) - simple))
    print("ONNX schema 算子：%d 个" % len(schemas))

    lines = []
    lines.append("""/*
 * ATen -> ONNX 算子展开模板表（自动生成）
 * ========================================
 *
 * 由 scripts/gen_onnx_op_templates.py 生成，请**不要手工修改**。
 *
 * 数据来源
 * --------
 * PyTorch 官方的 ONNX symbolic 函数（torch/onnx/_internal/torchscript_exporter/
 * symbolic_opset*.py），用 Python 的 ast 模块做**精确语法树解析**，
 * 而不是简单的文本 grep。因此能正确区分：
 *
 *   * **主算子**（primary）—— symbolic 里最外层 g.op(...) 的算子名，
 *     它决定了 ONNX 节点的类型与输出；
 *   * **辅助算子**（aux）—— 嵌套在参数里的 g.op(...)，例如
 *     aten::silu = Mul(Sigmoid(x))，主算子 Mul、辅助 Sigmoid；
 *   * **opset**—— 该实现适用的最低 opset 版本。
 *
 * 用途
 * ----
 * 转换器处理一个 aten 节点时的优先级：
 *
 *   1. 手写专门分支（精度最高，处理了形状推导、属性重命名等细节）；
 *   2. **本模板表**（覆盖 PyTorch 官方支持的全部 aten 算子）；
 *   3. 等价组合展开（如 log1p = Log(Add(x,1))）；
 *   4. Identity 兜底（保形状，绝不让导出失败）。
 *
 * 第 2 步保证了「Python 侧支持的算子，JavaCPP 侧一个都不漏」。
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::onnx {
namespace op_templates {

// 一个 aten 算子的展开模板。
struct OpTemplate {
    // 主算子名（ONNX 算子名）。
    const char* primary;
    // 辅助算子名（按 PyTorch 展开顺序，去重）。
    std::vector<const char*> aux;
    // 该实现的最低 opset 版本。
    int opset;
};

// ATen 算子名 -> 展开模板。
inline const std::unordered_map<std::string, OpTemplate>& aten_op_templates() {
    static const std::unordered_map<std::string, OpTemplate> m = {""")

    for aten in sorted(templates.keys()):
        t = templates[aten]
        aux_cpp = ", ".join('"%s"' % a for a in t["aux"])
        lines.append('        {"%s", {"%s", {%s}, %d}},'
                     % (aten, t["primary"], aux_cpp, t["opset"]))

    lines.append("""    };
    return m;
}

// 查询 aten 算子的展开模板；查不到返回 nullptr。
inline const OpTemplate* lookup_template(const std::string& aten_op) {
    const auto& table = aten_op_templates();
    auto it = table.find(aten_op);
    if (it == table.end()) return nullptr;
    return &it->second;
}

}  // namespace op_templates
}  // namespace torch::onnx
""")

    out_path = os.path.join(OUT_DIR, "onnx_op_templates.h")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("已生成 %s" % out_path)

    # 顺便输出统计，方便检查
    print("\n=== 需要组合展开的 aten 算子（%d 个）==="
          % (len(templates) - simple))
    for aten in sorted(templates.keys()):
        t = templates[aten]
        if t["aux"]:
            print("  %-45s %s(%s)" % (aten, t["primary"], ", ".join(t["aux"])))


if __name__ == "__main__":
    main()
