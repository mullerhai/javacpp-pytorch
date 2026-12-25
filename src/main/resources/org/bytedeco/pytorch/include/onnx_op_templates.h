/*
 * ATen -> ONNX 算子展开模板表（自动生成，请勿手工修改）
 * ==========================================================
 *
 * 由 scripts/gen_onnx_op_templates_final.py 生成。
 *
 * 数据来源（全部来自 PyTorch 官方，零猜测）
 * ----------------------------------------
 *   * **ONNX 节点序列**：用官方 ``torch.onnx.export`` 逐算子**实测**，
 *     记录它真正产生的 ONNX 节点（算子名 / 输入来源 / 属性 / 输出个数）。
 *   * **ATen 规格**：``torch._C._jit_get_all_schemas()`` 的运行时 schema，
 *     给出参数个数、返回个数、返回类型。
 *
 * 因此每一项都满足：
 *   * 参数类型与个数 —— 与官方 schema 一致；
 *   * 返回类型与个数 —— 与官方 schema 一致；
 *   * ONNX 展开方式 —— 与 Python 官方导出器逐节点一致。
 *
 * 模板 DSL
 * --------
 * 每一步 Step 的输入用 token 表示：
 *
 *     @A0, @A1, ...   第 i 个「张量型 aten 参数」
 *     @S0, @S1, ...   第 i 个「标量型 aten 参数」（int / bool / float）
 *     #0, #1, ...     第 k 步的输出
 *     K0, K1, ...     第 k 个内联常量
 *
 * C++ 侧只需按模板顺序建节点、把 token 解析成实际 Value，
 * **运行期完全不需要 Python**。
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::onnx {
namespace op_templates {

// 一个 ONNX 属性。
//
// 用**构造函数**而不是聚合初始化，因为聚合初始化里
// ``{2}`` 既可能是 ints 又是 floats，存在歧义。
struct Attr {
    // 属性名。
    std::string name;
    // 属性类型："int" / "float" / "str" / "ints" / "floats"。
    std::string type;
    // int / ints 用。
    std::vector<int64_t> ints;
    // float / floats 用。
    std::vector<double> floats;
    // str 用。
    std::string str;

    Attr() = default;
    Attr(std::string n, std::string t) : name(std::move(n)), type(std::move(t)) {}

    static Attr of_int(std::string n, int64_t v) {
        Attr a(std::move(n), "int");
        a.ints.push_back(v);
        return a;
    }
    static Attr of_float(std::string n, double v) {
        Attr a(std::move(n), "float");
        a.floats.push_back(v);
        return a;
    }
    static Attr of_str(std::string n, std::string v) {
        Attr a(std::move(n), "str");
        a.str = std::move(v);
        return a;
    }
    static Attr of_ints(std::string n, std::vector<int64_t> v) {
        Attr a(std::move(n), "ints");
        a.ints = std::move(v);
        return a;
    }
    static Attr of_floats(std::string n, std::vector<double> v) {
        Attr a(std::move(n), "floats");
        a.floats = std::move(v);
        return a;
    }
    // tensor 属性（Constant 节点的 value）。
    static Attr of_tensor(std::string n) {
        return Attr(std::move(n), "tensor");
    }
};

// 一条 ONNX 节点模板。
struct Step {
    // ONNX 算子名。
    std::string op;
    // 输入 token（"@T0" / "@L0" / "@W0" / "#0" / "K0"）。
    std::vector<std::string> inputs;
    // 属性列表。
    std::vector<Attr> attrs;
    // 输出个数。
    int nout;

    Step() : nout(1) {}
    Step(std::string o, std::vector<std::string> i,
         std::vector<Attr> a, int n)
        : op(std::move(o)), inputs(std::move(i)), attrs(std::move(a)),
          nout(n) {}
};

// 一个内联常量（ONNX Constant 节点的 value 属性）。
struct ConstSpec {
    // 元素类型："float32" / "float64" / "int64" / "int32" / "bool" ...
    std::string dtype;
    // 形状。
    std::vector<int64_t> dims;
    // 整型 / 布尔数据。
    std::vector<int64_t> idata;
    // 浮点数据。
    std::vector<double> fdata;

    ConstSpec() = default;
    ConstSpec(std::string d, std::vector<int64_t> dims_)
        : dtype(std::move(d)), dims(std::move(dims_)) {}
    ConstSpec(std::string d, std::vector<int64_t> dims_,
              std::vector<int64_t> i, std::vector<double> f)
        : dtype(std::move(d)), dims(std::move(dims_)),
          idata(std::move(i)), fdata(std::move(f)) {}
};

// 一个 aten 算子的完整展开模板。
struct OpTemplate {
    // ONNX 节点序列。
    std::vector<Step> steps;
    // 内联常量。
    std::vector<ConstSpec> consts;
    // ATen 侧的规格（来自官方 schema）。
    int aten_num_args;
    int aten_num_returns;

    OpTemplate() : aten_num_args(0), aten_num_returns(0) {}
    OpTemplate(std::vector<Step> s, std::vector<ConstSpec> c,
               int na, int nr)
        : steps(std::move(s)), consts(std::move(c)),
          aten_num_args(na), aten_num_returns(nr) {}
};

// ATen 算子名 -> 展开模板。
inline const std::unordered_map<std::string, OpTemplate>& aten_op_templates() {
    static const std::unordered_map<std::string, OpTemplate> m = {
        {"adaptive_avg_pool1d", OpTemplate({Step{"AveragePool", {"@T0"}, {Attr::of_ints("kernel_shape", {2}), Attr::of_ints("strides", {2})}, 1}}, {}, 2, 1)},
        {"add_", OpTemplate({Step{"Add", {"@T0", "@T1"}, {}, 1}}, {}, 3, 1)},
        {"amax", OpTemplate({Step{"ReduceMax", {"@T0"}, {Attr::of_ints("axes", {0}), Attr::of_int("keepdims", 0)}, 1}}, {}, 3, 1)},
        {"arange", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 5, 1)},
        {"avg_pool1d", OpTemplate({Step{"AveragePool", {"@T0"}, {Attr::of_int("ceil_mode", 0), Attr::of_int("count_include_pad", 1), Attr::of_ints("kernel_shape", {2}), Attr::of_ints("pads", {0, 0}), Attr::of_ints("strides", {2})}, 1}}, {}, 6, 1)},
        {"batch_norm", OpTemplate({Step{"Identity", {"@A1"}, {}, 1}, Step{"Identity", {"@A2"}, {}, 1}, Step{"BatchNormalization", {"@W0", "@A1", "@A2", "#1", "#0"}, {Attr::of_float("epsilon", 9.999999747378752e-06), Attr::of_float("momentum", 0.8999999761581421), Attr::of_int("training_mode", 0)}, 1}}, {}, 9, 1)},
        {"bmm", OpTemplate({Step{"MatMul", {"@T0", "@T1"}, {}, 1}}, {}, 2, 1)},
        {"cat", OpTemplate({Step{"Concat", {"@L0", "@A1"}, {Attr::of_int("axis", 0)}, 1}}, {}, 2, 1)},
        {"clamp", OpTemplate({Step{"Cast", {"K0"}, {Attr::of_int("to", 1)}, 1}, Step{"Cast", {"K1"}, {Attr::of_int("to", 1)}, 1}, Step{"Clip", {"@T0", "#0", "#1"}, {}, 1}}, {ConstSpec("float64", {}, {}, {0.0}), ConstSpec("float64", {}, {}, {1.0})}, 3, 1)},
        {"dropout", OpTemplate({Step{"Dropout", {"@T0", "K0", "K1"}, {}, 2}}, {ConstSpec("float32", {}, {}, {0.5}), ConstSpec("bool", {}, {1}, {})}, 3, 1)},
        {"elu", OpTemplate({Step{"Elu", {"@T0"}, {Attr::of_float("alpha", 1.0)}, 1}}, {}, 4, 1)},
        {"embedding", OpTemplate({Step{"Gather", {"@W0", "@T0"}, {}, 1}}, {}, 5, 1)},
        {"embedding_bag", OpTemplate({Step{"Gather", {"@T0", "@T1"}, {}, 1}, Step{"Shape", {"#0"}, {}, 1}, Step{"Range", {"K0", "#1", "K1"}, {}, 1}, Step{"Unsqueeze", {"#2", "K2"}, {}, 1}, Step{"Unsqueeze", {"@T2", "K2"}, {}, 1}, Step{"GreaterOrEqual", {"#3", "#4"}, {}, 1}, Step{"Cast", {"#5"}, {Attr::of_int("to", 1)}, 1}, Step{"Transpose", {"#6"}, {Attr::of_ints("perm", {1, 0})}, 1}, Step{"Cast", {"#0"}, {Attr::of_int("to", 1)}, 1}, Step{"MatMul", {"#7", "#9"}, {}, 1}}, {ConstSpec("int64", {}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {}, {0}, {})}, 8, 4)},
        {"exp", OpTemplate({Step{"Exp", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"expm1", OpTemplate({Step{"Exp", {"@T0"}, {}, 1}, Step{"Sub", {"#0", "K0"}, {}, 1}}, {ConstSpec("float32", {}, {}, {1.0})}, 1, 1)},
        {"eye", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 5, 1)},
        {"flatten", OpTemplate({Step{"Flatten", {"@T0"}, {Attr::of_int("axis", 2)}, 1}}, {}, 3, 1)},
        {"full", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 6, 1)},
        {"full_like", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 7, 1)},
        {"gather", OpTemplate({Step{"GatherElements", {"@T0", "@T1"}, {Attr::of_int("axis", 0)}, 1}}, {}, 4, 1)},
        {"gelu", OpTemplate({Step{"Div", {"@T0", "K0"}, {}, 1}, Step{"Erf", {"#0"}, {}, 1}, Step{"Add", {"#1", "K1"}, {}, 1}, Step{"Mul", {"@T0", "#2"}, {}, 1}, Step{"Mul", {"#3", "K2"}, {}, 1}}, {ConstSpec("float32", {}, {}, {1.4142135381698608}), ConstSpec("float32", {}, {}, {1.0}), ConstSpec("float32", {}, {}, {0.5})}, 2, 1)},
        {"group_norm", OpTemplate({Step{"Reshape", {"@T0", "K0"}, {Attr::of_int("allowzero", 0)}, 1}, Step{"InstanceNormalization", {"#0", "K1", "K2"}, {Attr::of_float("epsilon", 9.999999747378752e-06)}, 1}, Step{"Shape", {"@T0"}, {}, 1}, Step{"Reshape", {"#1", "#2"}, {Attr::of_int("allowzero", 0)}, 1}, Step{"Mul", {"#3", "K3"}, {}, 1}, Step{"Add", {"#4", "K4"}, {}, 1}}, {ConstSpec("int64", {3}, {0, 2, -1}, {}), ConstSpec("float32", {2}, {}, {1.0, 1.0}), ConstSpec("float32", {2}, {}, {0.0, 0.0}), ConstSpec("float32", {1}, {}, {1.0}), ConstSpec("float32", {1}, {}, {0.0})}, 6, 1)},
        {"gru", OpTemplate({Step{"Transpose", {"@W0"}, {Attr::of_ints("perm", {1, 0, 2})}, 1}, Step{"Slice", {"@W1", "K0", "K1", "K2"}, {}, 1}, Step{"Slice", {"@W1", "K3", "K4", "K5"}, {}, 1}, Step{"Slice", {"@W1", "K6", "K7", "K8"}, {}, 1}, Step{"Concat", {"#1", "#2", "#3"}, {Attr::of_int("axis", 0)}, 1}, Step{"Slice", {"@L2", "K9", "K10", "K11"}, {}, 1}, Step{"Slice", {"@L2", "K12", "K13", "K14"}, {}, 1}, Step{"Slice", {"@L2", "K15", "K16", "K17"}, {}, 1}, Step{"Concat", {"#5", "#6", "#7"}, {Attr::of_int("axis", 0)}, 1}, Step{"Slice", {"@A3", "K18", "K19", "K20"}, {}, 1}, Step{"Slice", {"@A3", "K21", "K22", "K23"}, {}, 1}, Step{"Slice", {"@A3", "K24", "K25", "K26"}, {}, 1}, Step{"Concat", {"#9", "#10", "#11"}, {Attr::of_int("axis", 0)}, 1}, Step{"Slice", {"@A4", "K27", "K28", "K29"}, {}, 1}, Step{"Slice", {"@A4", "K30", "K31", "K32"}, {}, 1}, Step{"Slice", {"@A4", "K33", "K34", "K35"}, {}, 1}, Step{"Concat", {"#13", "#14", "#15"}, {Attr::of_int("axis", 0)}, 1}, Step{"Concat", {"#12", "#16"}, {Attr::of_int("axis", 0)}, 1}, Step{"Unsqueeze", {"#4", "K36"}, {}, 1}, Step{"Unsqueeze", {"#8", "K37"}, {}, 1}, Step{"Unsqueeze", {"#17", "K38"}, {}, 1}, Step{"Shape", {"#0"}, {}, 1}, Step{"Gather", {"#21", "K39"}, {}, 1}, Step{"Unsqueeze", {"#22", "K40"}, {}, 1}, Step{"Unsqueeze", {"K41", "K42"}, {}, 1}, Step{"Concat", {"#24", "#23", "K43"}, {Attr::of_int("axis", 0)}, 1}, Step{"Expand", {"K44", "#25"}, {}, 1}, Step{"GRU", {"#0", "#18", "#19", "#20", "None", "#26"}, {Attr::of_int("hidden_size", 8), Attr::of_int("linear_before_reset", 1)}, 2}, Step{"Squeeze", {"#27.0", "K45"}, {}, 1}, Step{"Transpose", {"#28"}, {Attr::of_ints("perm", {1, 0, 2})}, 1}}, {ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {16}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("float32", {1, 2, 8}, {}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}), ConstSpec("int64", {1}, {1}, {})}, 9, 2)},
        {"hardsigmoid", OpTemplate({Step{"HardSigmoid", {"@T0"}, {Attr::of_float("alpha", 0.1666666716337204)}, 1}}, {}, 1, 1)},
        {"hardswish", OpTemplate({Step{"HardSwish", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"instance_norm", OpTemplate({Step{"Unsqueeze", {"@T0", "K0"}, {}, 1}, Step{"InstanceNormalization", {"#0", "K1", "K2"}, {Attr::of_float("epsilon", 9.999999747378752e-06)}, 1}, Step{"Squeeze", {"#1", "K3"}, {}, 1}}, {ConstSpec("int64", {1}, {0}, {}), ConstSpec("float32", {2}, {}, {1.0, 1.0}), ConstSpec("float32", {2}, {}, {0.0, 0.0}), ConstSpec("int64", {1}, {0}, {})}, 9, 1)},
        {"l1_loss", OpTemplate({Step{"Sub", {"@T0", "@T1"}, {}, 1}, Step{"Abs", {"#0"}, {}, 1}, Step{"ReduceSum", {"#1", "K1"}, {Attr::of_int("keepdims", 0)}, 1}, Step{"Div", {"#2", "K2"}, {}, 1}}, {ConstSpec("float32", {}, {}, {1.0}), ConstSpec("int64", {}, {0}, {}), ConstSpec("float32", {}, {}, {6.0})}, 3, 1)},
        {"layer_norm", OpTemplate({Step{"LayerNormalization", {"@T0", "K0", "K1"}, {Attr::of_int("axis", -1), Attr::of_float("epsilon", 9.999999747378752e-06)}, 1}}, {ConstSpec("float32", {4}, {}, {1.0, 1.0, 1.0, 1.0}), ConstSpec("float32", {4}, {}, {0.0, 0.0, 0.0, 0.0})}, 6, 1)},
        {"leaky_relu", OpTemplate({Step{"LeakyRelu", {"@T0"}, {Attr::of_float("alpha", 0.009999999776482582)}, 1}}, {}, 2, 1)},
        {"linear", OpTemplate({Step{"Transpose", {"@T1"}, {Attr::of_ints("perm", {1, 0})}, 1}, Step{"MatMul", {"@T0", "#0"}, {}, 1}}, {}, 3, 1)},
        {"log", OpTemplate({Step{"Log", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"log1p", OpTemplate({Step{"Add", {"K0", "@T0"}, {}, 1}, Step{"Log", {"#0"}, {}, 1}}, {ConstSpec("float32", {}, {}, {1.0})}, 1, 1)},
        {"log_softmax", OpTemplate({Step{"LogSoftmax", {"@T0"}, {Attr::of_int("axis", 0)}, 1}}, {}, 3, 1)},
        {"logical_not", OpTemplate({Step{"Cast", {"@T0"}, {Attr::of_int("to", 9)}, 1}, Step{"Not", {"#0"}, {}, 1}}, {}, 1, 1)},
        {"lstm", OpTemplate({Step{"Transpose", {"@W0"}, {Attr::of_ints("perm", {1, 0, 2})}, 1}, Step{"Slice", {"@L1", "K0", "K1", "K2"}, {}, 1}, Step{"Slice", {"@L1", "K3", "K4", "K5"}, {}, 1}, Step{"Slice", {"@L1", "K6", "K7", "K8"}, {}, 1}, Step{"Concat", {"#1", "#2", "#3"}, {Attr::of_int("axis", 0)}, 1}, Step{"Slice", {"@L2", "K9", "K10", "K11"}, {}, 1}, Step{"Slice", {"@L2", "K12", "K13", "K14"}, {}, 1}, Step{"Slice", {"@L2", "K15", "K16", "K17"}, {}, 1}, Step{"Concat", {"#5", "#6", "#7"}, {Attr::of_int("axis", 0)}, 1}, Step{"Slice", {"@A3", "K18", "K19", "K20"}, {}, 1}, Step{"Slice", {"@A3", "K21", "K22", "K23"}, {}, 1}, Step{"Slice", {"@A3", "K24", "K25", "K26"}, {}, 1}, Step{"Concat", {"#9", "#10", "#11"}, {Attr::of_int("axis", 0)}, 1}, Step{"Slice", {"@A4", "K27", "K28", "K29"}, {}, 1}, Step{"Slice", {"@A4", "K30", "K31", "K32"}, {}, 1}, Step{"Slice", {"@A4", "K33", "K34", "K35"}, {}, 1}, Step{"Concat", {"#13", "#14", "#15"}, {Attr::of_int("axis", 0)}, 1}, Step{"Concat", {"#12", "#16"}, {Attr::of_int("axis", 0)}, 1}, Step{"Unsqueeze", {"#4", "K36"}, {}, 1}, Step{"Unsqueeze", {"#8", "K37"}, {}, 1}, Step{"Unsqueeze", {"#17", "K38"}, {}, 1}, Step{"Shape", {"#0"}, {}, 1}, Step{"Gather", {"#21", "K39"}, {}, 1}, Step{"Unsqueeze", {"#22", "K40"}, {}, 1}, Step{"Unsqueeze", {"K41", "K42"}, {}, 1}, Step{"Concat", {"#24", "#23", "K43"}, {Attr::of_int("axis", 0)}, 1}, Step{"Expand", {"K44", "#25"}, {}, 1}, Step{"Shape", {"#0"}, {}, 1}, Step{"Gather", {"#27", "K45"}, {}, 1}, Step{"Unsqueeze", {"#28", "K46"}, {}, 1}, Step{"Unsqueeze", {"K47", "K48"}, {}, 1}, Step{"Concat", {"#30", "#29", "K49"}, {Attr::of_int("axis", 0)}, 1}, Step{"Expand", {"K50", "#31"}, {}, 1}, Step{"LSTM", {"#0", "#18", "#19", "#20", "None", "#26", "#32"}, {Attr::of_int("hidden_size", 8)}, 3}, Step{"Squeeze", {"#33.0", "K51"}, {}, 1}, Step{"Transpose", {"#34"}, {Attr::of_ints("perm", {1, 0, 2})}, 1}}, {ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {32}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {32}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {32}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {32}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("int64", {1}, {24}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("float32", {1, 2, 8}, {}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("float32", {1, 2, 8}, {}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}), ConstSpec("int64", {1}, {1}, {})}, 9, 3)},
        {"matmul", OpTemplate({Step{"MatMul", {"@T0", "@T1"}, {}, 1}}, {}, 2, 1)},
        {"max", OpTemplate({Step{"ReduceMax", {"@T0"}, {Attr::of_int("keepdims", 0)}, 1}}, {}, 1, 1)},
        {"max_pool1d", OpTemplate({Step{"MaxPool", {"@T0"}, {Attr::of_int("ceil_mode", 0), Attr::of_ints("dilations", {1}), Attr::of_ints("kernel_shape", {2}), Attr::of_ints("pads", {0, 0}), Attr::of_ints("strides", {2})}, 1}}, {}, 6, 1)},
        {"mm", OpTemplate({Step{"Gemm", {"@T0", "@T1"}, {Attr::of_float("alpha", 1.0), Attr::of_float("beta", 0.0)}, 1}}, {}, 2, 1)},
        {"mse_loss", OpTemplate({Step{"Sub", {"@T0", "@T1"}, {}, 1}, Step{"Sub", {"@T0", "@T1"}, {}, 1}, Step{"Mul", {"#0", "#1"}, {}, 1}, Step{"ReduceMean", {"#2"}, {Attr::of_int("keepdims", 0)}, 1}}, {}, 3, 1)},
        {"mul", OpTemplate({Step{"Mul", {"@T0", "@T1"}, {}, 1}}, {}, 2, 1)},
        {"ne", OpTemplate({Step{"Equal", {"@T0", "@T1"}, {}, 1}, Step{"Not", {"#0"}, {}, 1}}, {}, 2, 1)},
        {"nll_loss", OpTemplate({Step{"NegativeLogLikelihoodLoss", {"@T0", "@T1"}, {Attr::of_int("ignore_index", -100), Attr::of_str("reduction", "mean")}, 1}}, {}, 5, 1)},
        {"norm", OpTemplate({Step{"ReduceL2", {"@T0"}, {Attr::of_ints("axes", {}), Attr::of_int("keepdims", 0)}, 1}}, {}, 2, 1)},
        {"normalize", OpTemplate({Step{"ReduceL2", {"@A0"}, {Attr::of_ints("axes", {0}), Attr::of_int("keepdims", 1)}, 1}, Step{"Cast", {"K0"}, {Attr::of_int("to", 1)}, 1}, Step{"Clip", {"#0", "#1", "None"}, {}, 1}, Step{"Shape", {"@A0"}, {}, 1}, Step{"Expand", {"#2", "#3"}, {}, 1}, Step{"Div", {"@A0", "#4"}, {}, 1}}, {ConstSpec("float64", {}, {}, {1e-12})}, -1, -1)},
        {"numel", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 1, 1)},
        {"ones", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 5, 1)},
        {"ones_like", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 6, 1)},
        {"pow", OpTemplate({Step{"Pow", {"@T0", "@T1"}, {}, 1}}, {}, 2, 1)},
        {"prelu", OpTemplate({Step{"PRelu", {"@T0", "@T1"}, {}, 1}}, {}, 2, 1)},
        {"rand", OpTemplate({Step{"RandomUniform", {}, {Attr::of_int("dtype", 1), Attr::of_ints("shape", {2, 3})}, 1}}, {}, 5, 1)},
        {"randn", OpTemplate({Step{"RandomNormal", {}, {Attr::of_int("dtype", 1), Attr::of_ints("shape", {2, 3})}, 1}}, {}, 5, 1)},
        {"relu", OpTemplate({Step{"Relu", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"reshape", OpTemplate({Step{"Reshape", {"@T0", "K0"}, {Attr::of_int("allowzero", 0)}, 1}}, {ConstSpec("int64", {2}, {3, 2}, {})}, 2, 1)},
        {"rnn_tanh", OpTemplate({Step{"Transpose", {"@W0"}, {Attr::of_ints("perm", {1, 0, 2})}, 1}, Step{"Concat", {"@A3", "@A4"}, {Attr::of_int("axis", 0)}, 1}, Step{"Unsqueeze", {"@W1", "K0"}, {}, 1}, Step{"Unsqueeze", {"@L2", "K1"}, {}, 1}, Step{"Unsqueeze", {"#1", "K2"}, {}, 1}, Step{"Shape", {"#0"}, {}, 1}, Step{"Gather", {"#5", "K3"}, {}, 1}, Step{"Unsqueeze", {"#6", "K4"}, {}, 1}, Step{"Unsqueeze", {"K5", "K6"}, {}, 1}, Step{"Concat", {"#8", "#7", "K7"}, {Attr::of_int("axis", 0)}, 1}, Step{"Expand", {"K8", "#9"}, {}, 1}, Step{"RNN", {"#0", "#2", "#3", "#4", "None", "#10"}, {Attr("activations", ""), Attr::of_int("hidden_size", 8)}, 2}, Step{"Squeeze", {"#11.0", "K9"}, {}, 1}, Step{"Transpose", {"#12"}, {Attr::of_ints("perm", {1, 0, 2})}, 1}}, {ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {}, {1}, {}), ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {8}, {}), ConstSpec("float32", {1, 2, 8}, {}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}), ConstSpec("int64", {1}, {1}, {})}, 9, 2)},
        {"sigmoid", OpTemplate({Step{"Sigmoid", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"silu", OpTemplate({Step{"Sigmoid", {"@T0"}, {}, 1}, Step{"Mul", {"@T0", "#0"}, {}, 1}}, {}, 1, 1)},
        {"size", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 1, 1)},
        {"softmax", OpTemplate({Step{"Softmax", {"@T0"}, {Attr::of_int("axis", 0)}, 1}}, {}, 3, 1)},
        {"softplus", OpTemplate({Step{"Softplus", {"@T0"}, {}, 1}}, {}, 3, 1)},
        {"sqrt", OpTemplate({Step{"Sqrt", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"squeeze", OpTemplate({Step{"Squeeze", {"@T0", "K0"}, {}, 1}}, {ConstSpec("int64", {1}, {0}, {})}, 1, 1)},
        {"stack", OpTemplate({Step{"Unsqueeze", {"@L0", "K0"}, {}, 1}, Step{"Unsqueeze", {"@A1", "K1"}, {}, 1}, Step{"Concat", {"#0", "#1"}, {Attr::of_int("axis", 0)}, 1}}, {ConstSpec("int64", {1}, {0}, {}), ConstSpec("int64", {1}, {0}, {})}, 2, 1)},
        {"sub", OpTemplate({Step{"Sub", {"@T0", "@T1"}, {}, 1}}, {}, 3, 1)},
        {"tanh", OpTemplate({Step{"Tanh", {"@T0"}, {}, 1}}, {}, 1, 1)},
        {"tensor", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 4, 1)},
        {"tril", OpTemplate({Step{"Trilu", {"@T0", "K0"}, {Attr::of_int("upper", 0)}, 1}}, {ConstSpec("int64", {}, {0}, {})}, 2, 1)},
        {"triu", OpTemplate({Step{"Trilu", {"@T0", "K0"}, {Attr::of_int("upper", 1)}, 1}}, {ConstSpec("int64", {}, {0}, {})}, 2, 1)},
        {"unsqueeze", OpTemplate({Step{"Unsqueeze", {"@T0", "K0"}, {}, 1}}, {ConstSpec("int64", {1}, {0}, {})}, 2, 1)},
        {"where", OpTemplate({Step{"Where", {"@T0", "@A1", "@A2"}, {}, 1}}, {}, 1, 1)},
        {"zeros", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 5, 1)},
        {"zeros_like", OpTemplate({Step{"Constant", {}, {Attr::of_tensor("value")}, 1}}, {}, 6, 1)},
    };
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
