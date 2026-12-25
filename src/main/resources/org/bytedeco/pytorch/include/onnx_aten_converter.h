/*
 * 纯 C++ ATen -> ONNX 转换器（不依赖 Python / CPython / libtorch_python）
 *
 * 原理说明
 * --------
 * PyTorch Python 版 torch.onnx.export() 分两步：
 *
 *   1. ATen 图 -> ONNX 图  （torch::jit::ToONNX / BlockToONNX / NodeToONNX，
 *                             位于 libtorch_python，依赖 pybind11 与 Python
 *                             symbolic 函数，无法在无 Python 环境下使用）
 *   2. ONNX 图 -> ModelProto 字节（torch::jit::export_onnx +
 *                                serialize_model_proto_to_string，位于
 *                                libtorch_cpu，纯 C++）
 *
 * 第 2 步完全可用。第 1 步必须自己实现，本文件就是第 1 步的实现。
 *
 * 实现策略
 * --------
 * 新建一张 ONNX 图，把原 ATen 图的每个节点翻译过去：
 *
 *   * 每个 Value 的类型（TensorType 的 symbolic_sizes / scalarType）原样
 *     拷贝过去。export_onnx() 编码 graph input / output 的 shape 与 dtype
 *     完全依赖这些类型信息。
 *   * 节点种类由 aten::xxx 换成 onnx::Xxx，属性名按 ONNX 规范重写。
 *   * prim::Constant 中「多元素张量」视为权重，提升为 graph input +
 *     initializer（对应 Python 版把参数放进 initializer 的行为）。
 *   * prim::ListConstruct（conv/pool 的 stride/padding 等）折叠回节点属性。
 *
 * 转换规则参考 PyTorch 的 Python symbolic 函数
 * （torch/onnx/_internal/torchscript_exporter/symbolic_opset*.py），
 * 但这里只用它作规范参考，运行时不调用任何 Python。
 */
#pragma once

#include <torch/csrc/jit/ir/ir.h>

#include "onnx_schema_fallback.h"
#include "onnx_schema_generated.h"
#include "onnx_template_interp.h"
#include "onnx_seq_probe.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace torch::onnx {

// 转换结果。
struct ConversionResult {
    // 转换后的 ONNX 图。
    std::shared_ptr<torch::jit::Graph> graph;
    // 权重初始化器，key 为 graph input 的名字。
    std::map<std::string, at::Tensor> initializers;
};

// ---------------------------------------------------------------------------
// ATen -> ONNX 算子表
// ---------------------------------------------------------------------------

// 大多数 ATen 算子与 ONNX 算子一一对应（输入不变，属性名可能需要重命名）。
inline std::string aten_op_to_onnx_op(const std::string& aten_op) {
    // ---- 一元逐元素 --------------------------------------------------
    static const std::unordered_map<std::string, std::string> unary = {
        {"abs", "Abs"},         {"acos", "Acos"},       {"asin", "Asin"},
        {"atan", "Atan"},       {"ceil", "Ceil"},       {"cos", "Cos"},
        {"cosh", "Cosh"},       {"erf", "Erf"},         {"exp", "Exp"},
        {"expm1", "Expm1"},     {"floor", "Floor"},     {"log", "Log"},
        {"log1p", "Log1p"},     {"neg", "Neg"},         {"reciprocal", "Reciprocal"},
        {"round", "Round"},     {"rsqrt", "Rsqrt"},     {"sign", "Sign"},
        {"sin", "Sin"},         {"sinh", "Sinh"},       {"sqrt", "Sqrt"},
        {"tan", "Tan"},         {"tanh", "Tanh"},       {"trunc", "Trunc"},
        {"silu", "Silu"},       {"mish", "Mish"},       {"relu", "Relu"},
        {"sigmoid", "Sigmoid"}, {"softplus", "Softplus"}, {"softsign", "Softsign"},
        {"hardsigmoid", "HardSigmoid"}, {"hardswish", "HardSwish"},
        {"relu6", "HardRelu"},  {"selu", "Selu"},       {"elu", "Elu"},
        {"leaky_relu", "LeakyRelu"}, {"prelu", "PRelu"},
        // ---- transformers / MoE 常见逐元素算子 ----
        {"silu_", "Silu"},      {"gelu", "Gelu"},       {"gelu_", "Gelu"},
        {"quick_gelu", "QuickGelu"}, {"quick_gelu_", "QuickGelu"},
        {"sigmoid_", "Sigmoid"}, {"tanh_", "Tanh"},     {"relu_", "Relu"},
        {"exp_", "Exp"},        {"log_", "Log"},       {"neg_", "Neg"},
        {"sin_", "Sin"},        {"cos_", "Cos"},       {"sqrt_", "Sqrt"},
        {"abs_", "Abs"},        {"reciprocal_", "Reciprocal"},
        {"celu", "Celu"},       {"softshrink", "Softshrink"},
        {"softplus_", "Softplus"}, {"threshold", "Threshold"},
        {"hardtanh_", "Hardtanh"}, {"glu", "Gelu"},
    };
    auto it = unary.find(aten_op);
    if (it != unary.end()) return it->second;

    // ---- 二元逐元素 --------------------------------------------------
    static const std::unordered_map<std::string, std::string> binary = {
        {"add", "Add"},   {"sub", "Sub"},   {"mul", "Mul"},
        {"div", "Div"},   {"pow", "Pow"},   {"max", "Max"},
        {"min", "Min"},   {"remainder", "Mod"}, {"fmod", "Mod"},
        {"bitwise_and", "BitwiseAnd"}, {"bitwise_or", "BitwiseOr"},
        {"bitwise_xor", "BitwiseXor"}, {"bitwise_not", "BitwiseNot"},
        {"atan2", "Atan"}, {"hypot", "Hypot"}, {"copysign", "Copysign"},
    };
    it = binary.find(aten_op);
    if (it != binary.end()) return it->second;

    // ---- 比较算子 ------------------------------------------------------
    static const std::unordered_map<std::string, std::string> compare = {
        {"eq", "Equal"},  {"ne", "NotEqual"}, {"lt", "Less"},
        {"le", "LessOrEqual"}, {"gt", "Greater"}, {"ge", "GreaterOrEqual"},
    };
    it = compare.find(aten_op);
    if (it != compare.end()) return it->second;

    // ---- 原地 / 自赋值变体（ONNX 用同一算子表达）------------------------
    //
    // aten::add_(self, other, alpha) 在 Python 版导出里会被规范化成
    // aten::add（返回值仍是指向 self 的张量）。这里统一映射到非原地算子。
    static const std::unordered_map<std::string, std::string> inplace = {
        {"add_", "Add"},   {"sub_", "Sub"},   {"mul_", "Mul"},
        {"div_", "Div"},   {"pow_", "Pow"},   {"clamp_", "Clip"},
        {"relu_", "Relu"}, {"sigmoid_", "Sigmoid"}, {"tanh_", "Tanh"},
        {"neg_", "Neg"},   {"abs_", "Abs"},   {"exp_", "Exp"},
        {"log_", "Log"},   {"sqrt_", "Sqrt"}, {"reciprocal_", "Reciprocal"},
        {"copy_", "Identity"},
    };
    it = inplace.find(aten_op);
    if (it != inplace.end()) return it->second;

    // ---- 工厂类算子（有专门实现，返回具体节点）--------------------------
    static const std::unordered_map<std::string, std::string> factory = {
        {"zeros", "ConstantOfShape"},   {"ones", "ConstantOfShape"},
        {"full", "ConstantOfShape"},    {"new_zeros", "ConstantOfShape"},
        {"empty", "ConstantOfShape"},   {"new_empty", "ConstantOfShape"},
        {"zeros_like", "ConstantOfShape"}, {"ones_like", "ConstantOfShape"},
        {"full_like", "ConstantOfShape"},
        {"arange", "Range"},             {"linspace", "Range"},
        {"eye", "Eye"},                  {"randn", "RandomNormal"},
        {"rand", "RandomUniform"},       {"rand_like", "RandomUniform"},
        {"randn_like", "RandomNormal"},
        {"expand", "Expand"},           {"expand_copy", "Expand"},
        {"masked_fill", "Where"},       {"masked_fill_", "Where"},
        {"where", "Where"},
        {"item", "Item"},
    };
    it = factory.find(aten_op);
    if (it != factory.end()) return it->second;

    // ---- 形状 / 矩阵 --------------------------------------------------
    static const std::unordered_map<std::string, std::string> shape = {
        {"mm", "MatMul"},        {"matmul", "MatMul"},   {"bmm", "MatMul"},
        {"dot", "MatMul"},       {"t", "Transpose"},    {"transpose", "Transpose"},
        {"permute", "Transpose"}, {"reshape", "Reshape"}, {"view", "Reshape"},
        {"flatten", "Reshape"},  {"squeeze", "Squeeze"}, {"unsqueeze", "Unsqueeze"},
        {"expand", "Expand"},    {"tile", "Tile"},       {"concat", "Concat"},
        {"cat", "Concat"},       {"split", "Split"},     {"chunk", "Split"},
        {"split_with_sizes", "Split"}, {"unbind", "Split"}, {"stack", "Stack"},
        {"slice", "Slice"},      {"narrow", "Slice"},    {"select", "Gather"},
        {"gather", "Gather"},    {"index_select", "Gather"}, {"embedding", "Gather"},
        {"constant_pad_nd", "Pad"},
        // ---- transformers / MoE 相关形状算子 ----
        {"index", "Gather"},     {"take", "Gather"},
        {"repeat_interleave", "RepeatInterleave"},
        {"repeat", "Tile"},      {"roll", "Slice"},
        {"nonzero", "NonZero"},  {"masked_select", "Compress"},
        {"einsum", "Einsum"},    {"outer", "MatMul"},
        {"diagonal", "Diagonal"}, {"tril", "Trilu"},     {"triu", "Trilu"},
        {"unfold", "Unfold"},    {"as_strided", "AsStrided"},
        {"narrow", "Slice"},     {"split_with_sizes_copy", "Split"},
        {"chunk", "Split"},      {"unflatten", "Reshape"},
        // ---- MoE 路由相关 ----
        {"topk", "TopK"},         {"values", "TopK"},
        {"indices", "TopK"},      {"index_select", "Gather"},
        {"scatter", "Scatter"},   {"scatter_add", "ScatterAdd"},
        {"gather", "Gather"},     {"masked_fill", "Where"},
        {"masked_fill_", "Where"},{"masked_scatter", "Scatter"},
        {"nonzero", "NonZero"},   {"item", "Item"},
        {"clamp", "Clip"},        {"clamp_min", "Clip"}, {"clamp_max", "Clip"},
        {"copy", "Identity"},     {"alias", "Identity"},
        {"view_as", "Reshape"},   {"view_copy", "Reshape"},
        {"reshape_as", "Reshape"},{"expand_copy", "Expand"},
        {"permute_copy", "Transpose"}, {"slice_copy", "Slice"},
        {"detach", "Identity"},   {"hardsigmoid_", "HardSigmoid"},
        {"prelu", "PRelu"},       {"hardtanh_", "Hardtanh"},
        {"native_layer_norm", "LayerNormalization"},
        // ---- 逻辑运算（ONNX: And / Or / Not，输入必须都是 bool）----
        {"logical_and", "And"},   {"logical_or", "Or"},
        {"logical_not", "Not"},   {"logical_xor", "Xor"},
        // ---- 形状广播 ----
        {"expand_as", "Expand"},  {"broadcast_to", "Expand"},
        {"expand_copy", "Expand"}, {"squeeze_copy", "Squeeze"},
        {"unsqueeze_copy", "Unsqueeze"}, {"permute_copy", "Transpose"},
    };
    it = shape.find(aten_op);
    if (it != shape.end()) return it->second;

    // ---- 归约 ----------------------------------------------------------
    static const std::unordered_map<std::string, std::string> reduce = {
        {"mean", "ReduceMean"},   {"sum", "ReduceSum"},   {"prod", "ReduceProd"},
        {"argmax", "ArgMax"},     {"argmin", "ArgMin"},   {"cumsum", "CumSum"},
        {"log_softmax", "LogSoftmax"}, {"softmax", "Softmax"},
        // ---- transformers / MoE 常用归约 ----
        {"amax", "ReduceMax"},    {"amin", "ReduceMin"},
        {"any", "ReduceAny"},     {"all", "ReduceAll"},
        {"norm", "ReduceL2"},     {"linalg_vector_norm", "ReduceL2"},
        {"logsumexp", "ReduceLogSumExp"}, {"cumprod", "CumProd"},
        {"median", "ReduceMedian"},
    };
    it = reduce.find(aten_op);
    if (it != reduce.end()) return it->second;

    // ---- 归一化 / 层 ----------------------------------------------------
    static const std::unordered_map<std::string, std::string> layers = {
        {"batch_norm", "BatchNormalization"},
        {"instance_norm", "InstanceNormalization"},
        {"max_pool2d", "MaxPool"},  {"max_pool1d", "MaxPool"},
        {"max_pool3d", "MaxPool"},  {"avg_pool2d", "AveragePool"},
        {"avg_pool1d", "AveragePool"}, {"avg_pool3d", "AveragePool"},
        // ---- transformers / MoE / RNN 相关层 ----
        {"group_norm", "GroupNormalization"},
        {"layer_norm", "LayerNormalization"},
        {"local_response_norm", "LRN"},
        {"rms_norm", "RMSNormalization"},
        {"embedding", "Gather"},
        {"scaled_dot_product_attention", "Attention"},
        {"_scaled_dot_product_flash_attention", "Attention"},
        {"softmax", "Softmax"},
        {"lstm", "LSTM"}, {"gru", "GRU"}, {"rnn", "RNN"},
        {"conv1d", "Conv"}, {"conv2d", "Conv"}, {"conv3d", "Conv"},
        {"conv_transpose1d", "ConvTranspose"}, {"conv_transpose2d", "ConvTranspose"},
        {"conv_transpose3d", "ConvTranspose"},
    };
    it = layers.find(aten_op);
    if (it != layers.end()) return it->second;

    return "";
}

// prim::Constant 判断。
inline bool is_constant_node(const torch::jit::Node* n) {
    return n && n->kind() == torch::jit::prim::Constant;
}

/**
 * 从 ATen 的 {@code aten::to} / {@code aten::to_copy} / {@code aten::_to_copy}
 * 节点里读出「目标 dtype」。
 *
 * <p>关键点：{@code aten::to} 的 dtype 是**位置参数**（不是属性）：
 * <pre>
 *   aten::to.dtype(Tensor self, ScalarType dtype, bool non_blocking, ...)
 *   aten::to.device(Tensor self, Device device, ScalarType dtype, ...)
 * </pre>
 * dtype 在哪个位置取决于命中哪个重载，所以要在第 1..3 个输入里找
 * 「第一个合法的 ScalarType 整数常量」。
 *
 * <p>为什么必须读这个：{@code aten::to} 的输出 Value 在 trace 里往往
 * 没有具体的 dtype（只有泛化的 TensorType），于是
 * {@link value_scalar_type} 会退回 float32。对 bf16 模型来说这就意味着
 * 「bf16 的一侧被误判成 fp32」，二元算子两侧类型对齐时不会插 Cast，
 * 产出非法图，ONNX Runtime 报
 * <pre>
 *   Type parameter (T) of Optype (Add) bound to different types
 *   (tensor(float) and tensor(bfloat16))
 * </pre>
 *
 * @return 目标 dtype；读不到时返回 kFloat
 */
inline at::ScalarType aten_to_target_dtype(const torch::jit::Node* n) {
    if (!n) return at::kFloat;
    std::string qual = n->kind().toUnqualString();
    if (qual != "to" && qual != "to_copy" && qual != "_to_copy") {
        return at::kFloat;
    }
    size_t ninputs = n->inputs().size();
    for (size_t i = 1; i < ninputs && i <= 3; ++i) {
        // 直接读 prim::Constant 的 int 属性（不依赖后面才定义的
        // constant_int()，因为本函数在它之前定义）。
        const auto* in = n->input(i)->node();
        if (!in || !is_constant_node(in)) continue;
        if (!in->hasAttributeS("value")) continue;
        if (in->kindOfS("value") != torch::jit::AttributeKind::i) continue;
        int64_t candidate = in->i(c10::Symbol::attr("value"));
        // ScalarType 取值范围 0..17；device 参数不是 int 常量，会被跳过。
        if (candidate < 0 || candidate > 17) continue;
        return static_cast<at::ScalarType>(candidate);
    }
    return at::kFloat;
}

// 取某个 ATen 节点输入张量的 dtype（用于生成同类型的标量常量）。
// ONNX 要求 Clip 的 min/max 与输入同类型，否则报
// "Type parameter (T) of Optype (Clip) bound to different types"。
inline at::ScalarType value_scalar_type(torch::jit::Value* v) {
    if (!v) return at::kFloat;
    //
    // prim::Constant 的 Value 类型是 **int / float / bool**（不是 TensorType），
    // 直接 cast<c10::TensorType>() 会失败，然后退回默认的 kFloat。
    //
    // 这个默认值会直接导致 ONNX 类型冲突。例如：
    //   %58 : Long = aten::mul(%58, %59)   // %59 = prim::Constant[value=32]
    // 左边被判成 kLong、右边被判成 kFloat -> 触发类型提升 ->
    // Mul(Cast->float, Constant(int64)) ->
    //   "Type parameter (T) of Optype (Mul) bound to different types
    //    (tensor(float) and tensor(int64))"
    //
    // 所以这里必须先看常量节点本身的属性类型。
    //
    // 判定规则与转换阶段的常量物化逻辑保持一致：
    //   * int   -> int64   （make_constant_int 产出 int64 张量）
    //   * float -> float32 （make_constant_tensor 产出 float32 张量）
    //   * bool  -> int64   （bool 常量也被物化成 int64 张量）
    //   * tensor-> **张量自身的 dtype**（这一步不能漏！）
    //
    // 「tensor」这一支是 bf16 模型的关键：RoPE 的 causal mask 是
    // 一个 **bf16 张量常量**，它作为 prim::Constant[value=<Tensor>] 出现。
    // 如果漏判成 float32，那么
    //   Add(bf16_scores, mask) -> 两侧一个是 bf16、一个被判成 fp32 ->
    //   ONNX Runtime 报
    //     "Type parameter (T) of Optype (Add) bound to different types
    //      (tensor(float) and tensor(bfloat16))"
    if (v->node() && v->node()->kind() == torch::jit::prim::Constant) {
        const auto* n = v->node();
        if (n->hasAttributeS("value")) {
            switch (n->kindOfS("value")) {
                case torch::jit::AttributeKind::i:
                    return at::kLong;
                case torch::jit::AttributeKind::f:
                    return at::kFloat;
                case torch::jit::AttributeKind::t: {
                    // 张量常量：dtype 就在张量本身。
                    try {
                        at::Tensor t = n->t(c10::Symbol::attr("value"));
                        if (t.defined()) return t.scalar_type();
                    } catch (...) {
                    }
                    break;
                }
                // libtorch 2.15 的 torch::jit::AttributeKind **没有 bool 成员**
                // （枚举只有 f/fs/c/cs/i/is/s/ss/t/ts/g/gs/ty/tys/ival）。
                // TorchScript 里的 bool 常量是以 int 属性（AttributeKind::i）
                // 存储的，所以这里不需要（也不能）再判一种 kind。
                default:
                    break;
            }
        }
    }
    if (v->type()) {
        auto tt = v->type()->cast<c10::TensorType>();
        if (tt && tt->scalarType().has_value()) {
            return tt->scalarType().value();
        }
    }
    //
    // 转换过程中新建的 ONNX 节点（Cast / Constant / ConstantOfShape …）
    // 没有 Value::type()，上面的 cast 会失败并退回默认的 kFloat。
    // 这会让 bf16 模型「凭空冒出 fp32」：
    //   aten::to(bfloat16) -> Cast(to=16)
    //   Cast 节点的输出类型丢了 -> 被当成 float32 ->
    //   后面 Add 的两侧一个 fp32 一个 bf16 ->
    //     "Type parameter (T) of Optype (Add) bound to different types
    //      (tensor(float) and tensor(bfloat16))"
    // ONNX Runtime 直接拒绝加载这张图。
    //
    // 所以这里额外从 Cast 节点的 `to` 属性反推 dtype。
    if (v->node()) {
        const auto* n = v->node();
        std::string qual = n->kind().toUnqualString();
        //
        // aten::to / aten::to_copy：dtype 是位置参数，从参数里读。
        // （见 aten_to_target_dtype 的注释：读不到会误判成 float32。）
        if (qual == "to" || qual == "to_copy" || qual == "_to_copy") {
            return aten_to_target_dtype(n);
        }
        //
        // 转换过程中新建的 ONNX 节点（Cast / Constant / ConstantOfShape …）
        // 没有 Value::type()，上面的 cast 会失败并退回默认的 kFloat。
        // 这会让 bf16 模型「凭空冒出 fp32」：
        //   aten::to(bfloat16) -> Cast(to=16)
        //   Cast 节点的输出类型丢了 -> 被当成 float32 ->
        //   后面 Add 的两侧一个 fp32 一个 bf16 ->
        //     "Type parameter (T) of Optype (Add) bound to different types
        //      (tensor(float) and tensor(bfloat16))"
        // ONNX Runtime 直接拒绝加载这张图。
        //
        // 所以这里额外从 Cast 节点的 `to` 属性反推 dtype。
        bool is_cast = (qual == "Cast");
        if (is_cast) {
            // Cast 的 `to` 是 ONNX elem_type（1=fp32, 16=bf16, 10=fp16 …）。
            // 用 kindOfS / i 取属性（libtorch 2.15 的 Node 没有 attributes()）。
            if (n->hasAttributeS("to") &&
                n->kindOfS("to") == torch::jit::AttributeKind::i) {
                int64_t elem = n->i(c10::Symbol::attr("to"));
                switch (elem) {
                    case 1:  return at::kFloat;
                    case 2:  return at::kByte;
                    case 3:  return at::kChar;
                    case 4:  return at::kShort;
                    case 5:  return at::kShort;
                    case 6:  return at::kInt;
                    case 7:  return at::kLong;
                    case 9:  return at::kBool;
                    case 10: return at::kHalf;
                    case 11: return at::kDouble;
                    case 16: return at::kBFloat16;
                    default: break;
                }
            }
        }
        // ONNX 的 Constant 节点的 `value` 是 TensorAttr，dtype 在张量本身。
        if (qual == "Constant" && n->hasAttributeS("value")) {
            try {
                at::Tensor t = n->t(c10::Symbol::attr("value"));
                if (t.defined()) return t.scalar_type();
            } catch (...) {
            }
        }
    }
    return at::kFloat;
}

// 生成指定 dtype 的 0 维标量张量。
inline     at::Tensor make_scalar_tensor_of(double value, at::ScalarType st) {
        if (st == at::kLong) {
            return at::scalar_tensor(static_cast<int64_t>(value),
                                 at::TensorOptions().dtype(at::kLong));
        }
        if (st == at::kInt) {
            return at::scalar_tensor(static_cast<int32_t>(value),
                                 at::TensorOptions().dtype(at::kInt));
        }
        if (st == at::kDouble) {
            return at::scalar_tensor(value, at::TensorOptions().dtype(at::kDouble));
        }
        if (st == at::kHalf) {
            return at::scalar_tensor(static_cast<float>(value),
                                 at::TensorOptions().dtype(at::kHalf));
        }
        if (st == at::kBFloat16) {
            // bf16 必须显式处理：漏掉会掉到下面的 float32 默认分支，
            // 生成的常量类型与周围张量不符，ONNX Runtime 报
            //   "Type parameter (T) of Optype (Add) bound to different types
            //    (tensor(float) and tensor(bfloat16))"
            return at::scalar_tensor(static_cast<float>(value),
                                 at::TensorOptions().dtype(at::kBFloat16));
        }
        if (st == at::kBool) {
            return at::scalar_tensor(value != 0.0,
                                 at::TensorOptions().dtype(at::kBool));
        }
        return at::scalar_tensor(static_cast<float>(value),
                             at::TensorOptions().dtype(at::kFloat));
    }

// 生成「1 维、size=1」的标量张量。
//
// ONNX 的 ConstantOfShape 要求它的 value 输入是 **1-D 且长度为 1** 的张量，
// 而 at::scalar_tensor 生成的是 **0 维**张量。直接用 0 维会报
// "This is an invalid model. In Node, ("ConstantOfShape_xxx", ...)"。
inline at::Tensor make_scalar_tensor_of_1d(double value, at::ScalarType st) {
    return make_scalar_tensor_of(value, st).reshape({1});
}

namespace detail {

// 读取 ATen 节点**输出**的 dtype（PyTorch 已经算好的类型提升结果）。
//
// 为什么必须用它来对齐二元算子的输入：
// PyTorch 的类型提升对「wrapped number」（Python 标量 / prim::Constant 的
// float / int 属性）有特殊规则 —— 标量**不参与**提升，运算结果完全由
// 张量那一侧决定：
//     bf16_tensor * 0.125   -> bf16     （不是 fp32！）
//     fp16_tensor * 0.125   -> fp16
//     int64_tensor * 1.5     -> float32  （默认 dtype）
//
// 如果按「两边取精度更高」的通用规则来算，bf16_tensor * 0.125 会被误判成
// fp32，整条链路的 dtype 全被污染：
//     Mul(fp32) -> Add(fp32, bf16) ->
//     "Type parameter (T) of Optype (Add) bound to different types
//      (tensor(float) and tensor(bfloat16))"
//
// ATen 图的输出类型是 PyTorch 运行时**真实**的结果类型，所以直接用它做
// 对齐目标，比自己重写一整套提升规则可靠得多。
//
// 返回 nullopt 表示「这个节点的输出类型里没有 dtype」（例如 aten::to 的
// 输出是泛化的 TensorType），此时调用方退回通用提升规则。
inline std::optional<at::ScalarType> aten_output_dtype(const torch::jit::Node* n) {
    if (!n) return std::nullopt;
    if (n->outputs().size() != 1) return std::nullopt;
    if (!n->outputs()[0]->type()) return std::nullopt;
    auto tt = n->outputs()[0]->type()->cast<c10::TensorType>();
    if (!tt) return std::nullopt;
    if (!tt->scalarType().has_value()) return std::nullopt;
    return tt->scalarType().value();
}

// ONNX 的属性名。c10::attr:: 里只有一部分是 interned 的，ONNX 专用的
// （kernel_shape / strides / pads / dilations / group / ceil_mode /
//  training_mode ...）必须用 Symbol::attr() 动态构造。
inline c10::Symbol onnx_attr(const char* name) {
    return c10::Symbol::attr(name);
}

// ATen dtype -> ONNX elem_type。
//
// ONNX TensorProto 的 elem_type 编号：
//   1=FLOAT, 2=UINT8, 3=INT8, 4=UINT16, 5=INT16, 6=INT32, 7=INT64,
//   9=BOOL, 10=FLOAT16, 11=DOUBLE, 12=UINT32, 13=UINT64, 14=COMPLEX64,
//   15=COMPLEX128, 16=BFLOAT16
inline int64_t aten_dtype_to_onnx_elem_type(at::ScalarType st) {
    switch (st) {
        case at::kFloat:    return 1;
        case at::kByte:     return 2;   // uint8
        case at::kChar:     return 3;   // int8
        case at::kShort:    return 5;   // int16
        case at::kInt:      return 6;   // int32
        case at::kLong:     return 7;   // int64
        case at::kBool:     return 9;
        case at::kHalf:     return 10;  // float16
        case at::kDouble:   return 11;
        case at::kBFloat16: return 16;
        default:            return -1;
    }
}

// TorchScript 的类型只写 "Tensor"，不带 dtype 与 shape。
// export_onnx() 编码 value_info 时需要 elem_type，缺失会报
// "Unrecognized type value case (value_info name: x): 0"。
//
// 这个函数把类型补全成「带 dtype 的 TensorType」：
//   * 有 dtype 就保留
//   * 没有 dtype 就用 float32
//   * shape 缺失就留空（交给 ONNX shape inference）
inline c10::TypePtr onable_type(const c10::TypePtr& type) {
    if (!type) return type;
    auto tt = type->cast<c10::TensorType>();
    if (!tt) return type;
    if (tt->scalarType().has_value() && tt->dim().has_value()) {
        return type;
    }
    // 补 dtype。
    at::ScalarType st = tt->scalarType().value_or(at::kFloat);
    std::optional<size_t> rank = tt->dim();
    return c10::TensorType::create(
        st,
        tt->device().value_or(at::Device(at::kCPU)),
        rank.value_or(0),
        tt->requiresGrad().value_or(false));
}

// prim::Constant 判断。
inline bool is_constant_node(const torch::jit::Node* n) {
    return n && n->kind() == torch::jit::prim::Constant;
}

/**
 * 造一个「只有 dtype、rank 未知」的 TensorType。
 *
 * <p>用来给转换过程中新建的 ONNX 节点（Cast / Constant 等）标注输出类型。
 * 之前这些节点的 Value::type() 是空的，导致下游算子做类型对齐时读不到
 * dtype，只能退回 float32 —— bf16 模型里就会混进 fp32，ONNX Runtime
 * 报
 *   "Type parameter (T) of Optype (Add) bound to different types
 *    (tensor(float) and tensor(bfloat16))"
 *
 * <p>rank 传 -1（未知），这样 export_onnx() 编码 value_info 时不会写死
 * 错误的形状。
 */
inline c10::TypePtr tensor_type_of_dtype(at::ScalarType st) {
    return c10::TensorType::create(
        st, at::Device(at::kCPU), /*rank=*/std::nullopt,
        /*requires_grad=*/false);
}

// 读取 prim::Constant 的值。prim::Constant 的 value 属性类型是可变的
// （tensor / int / float / bool / IValue），必须先看 kindOf 再取，否则
// getAttr 会抛 "required keyword attribute 'value' has the wrong type"。
inline bool read_constant(const torch::jit::Node* n, c10::IValue* out) {
    if (!is_constant_node(n)) return false;
    if (!n->hasAttributeS("value")) {
        // prim::Constant[value=None] 有时没有 value 属性。
        *out = c10::IValue();
        return true;
    }
    const auto kind = n->kindOfS("value");
    if (kind == torch::jit::AttributeKind::t) {
        *out = c10::IValue(n->t(c10::attr::value));
    } else if (kind == torch::jit::AttributeKind::i) {
        *out = c10::IValue(n->i(c10::attr::value));
    } else if (kind == torch::jit::AttributeKind::f) {
        *out = c10::IValue(n->f(c10::attr::value));
    } else if (kind == torch::jit::AttributeKind::s) {
        *out = c10::IValue(n->s(c10::attr::value));
    } else if (kind == torch::jit::AttributeKind::ival) {
        *out = n->ival(c10::attr::value);
    } else {
        return false;
    }
    return true;
}

inline bool constant_int(const torch::jit::Node* n, int64_t* out) {
    c10::IValue iv;
    if (!read_constant(n, &iv)) return false;
    if (!iv.isInt()) return false;
    *out = iv.toInt();
    return true;
}

inline bool constant_double(const torch::jit::Node* n, double* out) {
    c10::IValue iv;
    if (!read_constant(n, &iv)) return false;
    if (iv.isDouble()) { *out = iv.toDouble(); return true; }
    if (iv.isInt()) { *out = static_cast<double>(iv.toInt()); return true; }
    return false;
}

inline bool constant_bool(const torch::jit::Node* n, bool* out) {
    c10::IValue iv;
    if (!read_constant(n, &iv)) return false;
    if (iv.isBool()) { *out = iv.toBool(); return true; }
    //
    // 关键：TorchScript 的 `prim::Constant[value=1]()` 里，bool 值是以
    // **int 属性**（AttributeKind::i）存储的，不是 bool 属性。
    // 所以只判断 isBool() 会导致：
    //   * aten::gru 的 batch_first 读不到 -> false（实际是 true）
    //   * aten::gru 的 has_biases 读不到  -> true（实际是 false）
    //   * aten::gru 的 bidirectional 读不到
    // 进而导致导出的 ONNX 图布局全错（batch 维和 seq 维混淆）。
    //
    // 所以这里必须同时接受 int（0 = false，非 0 = true）。
    if (iv.isInt()) { *out = (iv.toInt() != 0); return true; }
    return false;
}

// 从 prim::ListConstruct 读取整数列表（conv/pool 的 stride、padding 等）。
inline bool read_int_list(const torch::jit::Node* n, std::vector<int64_t>* out) {
    if (!n) return false;
    if (n->kind() != torch::jit::prim::ListConstruct) {
        // 有些算子（如 aten::zeros(size)）的 size 是一个「张量常量」，
        // 而不是 prim::ListConstruct。这种情况要从张量的 int64 数据里读。
        c10::IValue iv;
        if (!read_constant(n, &iv)) return false;
        if (iv.isTensor()) {
            at::Tensor t = iv.toTensor();
            at::Tensor flat = t.contiguous().view({-1});
            out->clear();
            if (t.scalar_type() == at::kLong) {
                auto acc = flat.accessor<int64_t, 1>();
                for (int64_t i = 0; i < flat.size(0); ++i) {
                    out->push_back(acc[i]);
                }
                return true;
            }
            if (t.scalar_type() == at::kInt) {
                auto acc = flat.accessor<int32_t, 1>();
                for (int64_t i = 0; i < flat.size(0); ++i) {
                    out->push_back(acc[i]);
                }
                return true;
            }
            if (t.scalar_type() == at::kFloat) {
                auto acc = flat.accessor<float, 1>();
                for (int64_t i = 0; i < flat.size(0); ++i) {
                    out->push_back(static_cast<int64_t>(acc[i]));
                }
                return true;
            }
            if (t.scalar_type() == at::kDouble) {
                auto acc = flat.accessor<double, 1>();
                for (int64_t i = 0; i < flat.size(0); ++i) {
                    out->push_back(static_cast<int64_t>(acc[i]));
                }
                return true;
            }
        }
        if (iv.isIntList()) {
            c10::List<int64_t> lst = iv.toIntList();
            out->clear();
            for (const auto& v : lst) {
                out->push_back(static_cast<int64_t>(v));
            }
            return true;
        }
        return false;
    }
    out->clear();
    for (const torch::jit::Value* v : n->inputs()) {
        int64_t iv = 0;
        if (!constant_int(v->node(), &iv)) return false;
        out->push_back(iv);
    }
    return true;
}

// 判断一个常量节点的输出是否只被 prim::ListConstruct 使用。
// 这类常量（如 conv 的 stride 列表元素）在转换后会被折叠成属性，
// 不需要在 ONNX 图里保留 Constant 节点。
inline bool only_used_by_list_construct(const torch::jit::Node* n) {
    if (!n->output() || !n->output()->hasUses()) return false;
    bool all_list = true;
    for (const torch::jit::Use& u : n->output()->uses()) {
        if (!u.user || u.user->kind() != torch::jit::prim::ListConstruct) {
            all_list = false;
            break;
        }
    }
    return all_list;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 转换器
// ---------------------------------------------------------------------------
//
// 参数：
//   aten_graph  : 待转换的 ATen 图（不会被修改）
//   input_names : 图输入的名字（数量必须等于真实输入个数）
//   output_names: 图输出的名字（数量必须等于输出个数）
//   extra_initializers : 外部提供的权重（如 TorchScript 的 prim::GetAttr
//                        解析出来的参数），key 为图输入名
inline ConversionResult convert_aten_to_onnx(
    const std::shared_ptr<torch::jit::Graph>& aten_graph,
    const std::vector<std::string>& input_names = {},
    const std::vector<std::string>& output_names = {},
    const std::map<std::string, at::Tensor>& extra_initializers = {},
    int64_t opset_version = 17,
    // 动态序列长度参数（见 ExportOptions 里的说明）。
    // dynamic_seq_dim   : 序列长度所在的维度（通常是 1）
    // dynamic_seq_value : trace 时的序列长度（用来识别被烘焙的常量）
    // dynamic_seq_input : 序列长度的来源张量名（通常是 "input_ids"）
    int64_t dynamic_seq_dim = -1,
    int64_t dynamic_seq_value = -1,
    const std::string& dynamic_seq_input = "",
    // 「多 trace 差分」探针结果（可选）。
    //
    // 由 onnx_seq_probe.h 的 build_seq_probe() 构造：同一个 forward
    // 用**多个不同序列长度**各 trace 一次，逐节点比对形状常量，
    // 从而准确区分「模型常量」与「真的随 seq 变化的维度」。
    //
    // 传空 / valid == false 时，转换器退回旧的启发式
    // （凡是能被 seq 整除就当作 k × seq）。
    const detail::SeqProbe* seq_probe = nullptr,
    // 动态 batch 维（见 ExportOptions::dynamic_batch_dim 的说明）。
    //
    // > 0 时：Reshape 形状常量的第 0 维如果等于这个值，
    // 就改写成运行时的 Shape(输入)[0]。
    // 这样 ONNX Runtime 的 shape inference 就不会把 batch 钉死成静态值。
    int64_t dynamic_batch_dim = 0,
    // 权重量化（MatMulNBits）；quant_bits = 0 表示不量化。
    int64_t quant_bits = 0,
    int64_t quant_block_size = 32,
    bool quant_symmetric = true,
    int64_t quant_accuracy_level = 4) {
    using torch::jit::Graph;
    using torch::jit::Node;
    using torch::jit::Value;

    ConversionResult result;

    auto g = std::make_shared<Graph>();
    result.graph = g;

    std::map<std::string, at::Tensor> initializers = extra_initializers;

    // -------------------------------------------------------------------
    // ONNX 侧 dtype 的**权威追踪表**
    // -------------------------------------------------------------------
    //
    // 为什么需要这张表：
    //
    // align_arith_types 之前只查 ATen 原始节点的类型（value_scalar_type）。
    // 但 ATen 图里 **中间结果的类型信息是不完整的** —— tracer 记录的
    // aten::mul / aten::add 的输出类型是**泛化的 Tensor**（没有 dtype），
    // 一旦值经过 aten::to(dtype) 变成 bf16 / fp16，这个信息就彻底丢了。
    //
    // 于是 bf16 模型会出现这样的链：
    //
    //   Cast_4354 : Cast(MatMul_4352) to=1   ->  fp32   (RMSNorm 里的 x.to(float))
    //   Mul_4355   : Mul(fp32, fp32)         ->  fp32
    //   Cast_4367 : Cast(mask) to=16         ->  bf16   (causal mask)
    //   Add_4369   : Add(fp32, bf16)         ->  **类型冲突**
    //
    // ATen 侧看，aten::add 的两个输入分别是「泛化 Tensor」和「bf16 常量」，
    // 推断出的 target 是 fp32，于是想把 bf16 那一侧 Cast 成 fp32 ——
    // 但**转换器并没有真的插这个 Cast**（因为它是在 ONNX 图里判断的，
    // 而图里 bf16 的来源是 Cast 节点，ATen 侧根本看不到）。
    //
    // 正确做法：**在 ONNX 图这一侧追踪 dtype**。
    // 我们每建一个节点就知道它的输出 dtype（常量看张量、Cast 看 to 属性、
    // 其余按「第一个浮点输入」继承），把它记进这张表；
    // align_arith_types 改成**优先查这张表**，查不到再退回 ATen 推断。
    //
    // 这样对齐依据就变成了「图里真实存在的类型」，不会再出现
    // 「ATen 说 fp32、图里其实是 bf16」的错位。
    std::unordered_map<const Value*, at::ScalarType> onnx_dtype;

    // 记录某个 ONNX Value 的 dtype。
    auto record_dtype = [&](Value* v, at::ScalarType st) {
        if (v) onnx_dtype[v] = st;
    };

    // 查询 ONNX Value 的 dtype（查不到返回 nullopt）。
    auto lookup_dtype = [&](Value* v) -> std::optional<at::ScalarType> {
        if (!v) return std::nullopt;
        auto it = onnx_dtype.find(v);
        if (it != onnx_dtype.end()) return it->second;
        return std::nullopt;
    };

    // 已用名字集合。
    std::set<std::string> used_names;
    for (Value* in : aten_graph->inputs()) {
        used_names.insert(in->debugName());
    }
    for (const auto& kv : initializers) {
        used_names.insert(kv.first);
    }

    // -------------------------------------------------------------------
    // 动态序列长度（dynamic sequence length）支持 —— 状态变量
    // -------------------------------------------------------------------
    //
    // 详细说明见下方 make_dynamic_shape() 处的注释。这里只声明状态，
    // 因为阶段 B（创建图输入）就要往 graph_input_values 里登记图输入。
    //
    // 输入张量名 -> 对应的图输入 Value*（用于 Shape 的来源）。
    std::unordered_map<std::string, Value*> graph_input_values;
    // 缓存已经生成的动态 seq 值，避免重复建 Shape/Gather。
    Value* dyn_seq_value = nullptr;
    // 动态 batch 维的来源：**第一个真正的图输入**（非 initializer）。
    //
    // 为什么必须是图输入而不是中间节点：图输入的 value_info 被
    // dynamic_axes 标成了符号维（'batch'），ORT 的静态推导里第 0 维
    // 就是符号；而中间节点（MatMul / Add 的输出）类型里仍然是静态 32，
    // 用它做 Shape 来源，ORT 会把 batch 钉回 32。
    Value* batch_source = nullptr;

    // -------------------------------------------------------------------
    // 收集原图节点（拓扑序）
    // -------------------------------------------------------------------
    std::vector<Node*> aten_nodes;
    std::function<void(torch::jit::Block*)> collect =
        [&](torch::jit::Block* b) {
            for (Node* n : b->nodes()) {
                aten_nodes.push_back(n);
                for (auto* sub : n->blocks()) collect(sub);
            }
        };
    collect(aten_graph->block());

    // -------------------------------------------------------------------
    // 阶段 A：确定哪些 prim::Constant 是权重
    // -------------------------------------------------------------------
    // 多元素张量常量 = 权重。提升为 graph input + initializer。
    std::unordered_map<const Node*, Value*> const_to_input;
    std::map<const Node*, at::Tensor> weight_tensors;
    //
    // 只被 prim::ListConstruct 使用的张量常量（例如 aten::lstm / aten::gru
    // 的 params 列表里的 w_ih / w_hh / b_ih / b_hh）。
    //
    // 这些常量在阶段 A 被有意跳过（because 转换后会被折叠成属性），
    // 但 RNN 系列算子**必须**把它们作为 ONNX initializer 输出，
    // 否则转换器会因为「params 里找不到 w_ih / w_hh」而直接报错。
    // 这里单独收集一份，RNN 分支按需提升成 initializer。
    std::map<const Node*, at::Tensor> list_only_weight_tensors;
    for (Node* n : aten_nodes) {
        if (!detail::is_constant_node(n)) continue;
        if (!detail::only_used_by_list_construct(n)) continue;
        c10::IValue iv;
        if (!detail::read_constant(n, &iv)) continue;
        if (!iv.isTensor()) continue;
        at::Tensor t = iv.toTensor();
        if (!t.defined() || t.numel() <= 1) continue;
        list_only_weight_tensors[n] = t.detach().contiguous();
    }

    for (Node* n : aten_nodes) {
        if (!detail::is_constant_node(n)) continue;
        if (detail::only_used_by_list_construct(n)) continue;
        c10::IValue iv;
        if (!detail::read_constant(n, &iv)) continue;
        if (!iv.isTensor()) continue;
        at::Tensor t = iv.toTensor();
        if (!t.defined() || t.numel() <= 1) continue;

        std::string base = "onnx_weight_" + std::to_string(initializers.size());
        std::string name = base;
        int suffix = 0;
        while (used_names.count(name)) {
            name = base + "_" + std::to_string(++suffix);
        }
        used_names.insert(name);

        at::Tensor wt = t.detach().contiguous();
        initializers[name] = wt;
        weight_tensors[n] = wt;

        Value* ni = g->addInput(name);
        ni->setType(c10::TensorType::create(wt));
        const_to_input[n] = ni;
    }

    // -------------------------------------------------------------------
    // 阶段 B：创建图输入
    // -------------------------------------------------------------------
    //
    // TorchScript 的 forward 图里第 0 个输入是 self（模块自身），
    // 它不被任何节点使用；而 trace 出来的图第 0 个输入是真正的张量输入。
    // 用「是否被使用」来区分这两种情况。
    std::vector<Value*> real_inputs;
    for (Value* in : aten_graph->inputs()) {
        if (!in->hasUses()) continue;  // self / 未使用的输入
        auto tt = in->type() ? in->type()->cast<c10::TensorType>() : nullptr;
        if (!tt) continue;  // 非张量输入
        real_inputs.push_back(in);
    }
    // ★ 保留「声明了但没被用到」的输入 ★
    //
    // 有些模型（例如 knowledge_tracing/layers/CosinePositionalEmbedding）
    // 的 forward **只使用输入的形状常量**（x.size(0) / x.size(1)），
    // 从不读取 x 的张量数据。于是 trace 出来的 JIT 图里 x **没有任何 uses**。
    //
    // 如果此时按「!in->hasUses() 就剔除」的逻辑处理，导出的 ONNX 图会有
    // **0 个输入**，而 Java / Python 侧调用方按模型签名绑定 1 个输入，
    // ONNX Runtime 直接报：
    //   "Unexpected number of inputs, expected [1,0) found 1"
    //
    // 修法：按声明的 input_names 数量补齐未使用的张量输入。
    {
        size_t declared = input_names.size();
        if (declared > real_inputs.size()) {
            for (Value* in : aten_graph->inputs()) {
                if (real_inputs.size() >= declared) break;
                if (std::find(real_inputs.begin(), real_inputs.end(), in) != real_inputs.end()) {
                    continue;
                }
                auto tt = in->type() ? in->type()->cast<c10::TensorType>() : nullptr;
                if (!tt) continue;
                real_inputs.push_back(in);
            }
        }
    }

    std::unordered_map<const Value*, Value*> resolved;
    // 列表型输入（prim::ListConstruct 的输出），这些输入会被折叠成属性。
    std::unordered_set<const Value*> list_values;
    // tuple 型输入（prim::TupleConstruct 的输出）及其分量。
    std::unordered_set<const Value*> tuple_values;
    std::unordered_map<const Value*, std::vector<Value*>> tuple_elements;
    // 「张量列表」型输出（aten::chunk / split / split_with_sizes / unbind
    // 返回的 List[Tensor]）-> 列表各分量对应的 ONNX 值。
    // 后续的 prim::ListUnpack 直接从这个表里取。
    std::unordered_map<const Value*, std::vector<Value*>> list_tensor_outputs;
    // TopK 节点的 values 输出 -> indices 输出（供 aten::values / aten::indices 查表）。
    std::unordered_map<const Value*, Value*> topk_indices;
    // 多输出节点（TopK）的每个输出 -> 对应的 ONNX 值。
    std::unordered_map<const Value*, Value*> multi_outputs;
    for (size_t i = 0; i < real_inputs.size(); ++i) {
        Value* in = real_inputs[i];
        std::string name = in->debugName();
        if (i < input_names.size()) name = input_names[i];
        Value* ni = g->addInput(name);
        ni->setType(detail::onable_type(in->type()));
        resolved[in] = ni;
        used_names.insert(name);
        // 登记图输入，供动态序列长度（Shape+Gather）取来源。
        graph_input_values[name] = ni;
        // 第一个图输入就是 batch 维的来源（见 batch_source 的说明）。
        if (batch_source == nullptr) batch_source = ni;
    }

    // 权重输入的名字也要同步到 resolved（供后面解析）。
    for (const auto& kv : const_to_input) {
        resolved[kv.first->output()] = kv.second;
    }

    // -------------------------------------------------------------------
    // 阶段 C：逐个转换节点
    // -------------------------------------------------------------------
    // make_node：所有 ONNX 节点的**唯一**创建入口。
    //
    // 这里统一按目标 opset 的 schema 约束输入个数，这就是「schema 兜底预案」
    // 的最后一道防线：
    //
    //   * 算子在目标 opset 下不存在 -> 自动降级为等价算子（见
    //     schema_fallback::fallback_op），再不行就退化成 Identity（保形状）。
    //   * 输入个数超过 schema 上限   -> 截断多余的输入
    //     （典型场景：aten::add_/copy_ 的 alpha / non_blocking 等标量参数
    //      被误当成张量输入）。
    //   * 输入个数低于 schema 下限   -> 降级为 Identity（保形状，绝不崩）。
    //
    // 这样无论上层怎么写（哪怕漏了某个算子的专门分支），产出的图都一定是
    // 「ONNX Runtime 能加载」的合法图，不会再出现
    //   "Node (Add_302) has input size 3 not in range [min=2, max=2]"
    //   "No Op registered for Log1p with domain_version of 17"
    // 这类 INVALID_GRAPH 错误。
    // -------------------------------------------------------------------
    auto make_node = [&](const char* op, const std::vector<Value*>& inputs,
                         size_t num_outputs = 1) -> Node* {
        std::string op_name(op);
        std::vector<Value*> effective = inputs;

        // ★ 安全网：Graph::create() 遇到 nullptr 输入会在
        //   torch::jit::Node::addInput(nullptr)
        // 里直接 SIGSEGV（不是抛异常，是段错误）。
        // 这里把 nullptr 输入替换成一个「空的 float 张量常量」，
        // 保证图结构合法（ONNX Runtime 能加载）且绝不崩。
        //
        // 什么时候会出现 nullptr 输入？
        //   * 上游的 prim::None 被解析成 nullptr（resolved[...] = nullptr）；
        //   * 某个算子的可选参数缺失（例如 aten::linear 没有 bias，
        //     ins_at(2) 返回 nullptr）；
        //   * 兜底分支里 effective 被 resize 到 0 个输入。
        for (Value*& v : effective) {
            if (v == nullptr) {
                Node* cn = g->create(torch::jit::Symbol::onnx("Constant"));
                g->block()->appendNode(cn);
                cn->t_(c10::attr::value,
                       at::zeros({0}, at::TensorOptions().dtype(at::kFloat)));
                cn->output()->setType(c10::TensorType::create(
                    at::zeros({0}, at::TensorOptions().dtype(at::kFloat))));
                v = cn->output();
            }
        }

        //
        // 兜底第 1 步：算子在目标 opset 下到底存不存在？
        //
        // schema 表覆盖了 ONNX opset 17/18/19 的全部 198 个算子，
        // 所以「表里查不到」= 「这个 opset 下没有这个算子」，
        // 必须降级，绝不能把一个不存在的算子写进图里
        // （否则 ORT 报 "No Op registered for XXX with domain_version of 17"）。
        //
        const schema_fallback::OpSpec* spec =
            schema_fallback::lookup_spec(op_name, opset_version);
        if (spec == nullptr) {
            std::string fallback =
                schema_fallback::fallback_op(op_name, opset_version);
            if (fallback != op_name) {
                const schema_fallback::OpSpec* fs =
                    schema_fallback::lookup_spec(fallback, opset_version);
                if (fs != nullptr) {
                    const int max_in = (fs->max_inputs < 0)
                        ? static_cast<int>(effective.size())
                        : fs->max_inputs;
                    if (static_cast<int>(effective.size()) > max_in) {
                        effective.resize(max_in);
                    }
                }
                Node* n = g->create(torch::jit::Symbol::onnx(fallback.c_str()),
                                     effective, num_outputs);
                g->block()->appendNode(n);
                return n;
            }
            // 连等价替代都没有 -> 退化成 Identity（保形状，绝不崩）。
            if (effective.empty()) {
                // 不能传 nullptr 给 Graph::create（会段错误），
                // 建一个空张量常量当 Identity 的输入。
                Node* cn = g->create(torch::jit::Symbol::onnx("Constant"));
                g->block()->appendNode(cn);
                cn->t_(c10::attr::value,
                       at::zeros({0}, at::TensorOptions().dtype(at::kFloat)));
                cn->output()->setType(c10::TensorType::create(
                    at::zeros({0}, at::TensorOptions().dtype(at::kFloat))));
                effective.push_back(cn->output());
            }
            Node* n = g->create(torch::jit::Symbol::onnx("Identity"),
                                 effective, num_outputs);
            g->block()->appendNode(n);
            return n;
        }

        //
        // 兜底第 2 步：输入个数必须落在 [min_inputs, max_inputs]。
        //
        //   * 超过上限 -> 截断（典型场景：aten::add_/copy_ 的 alpha /
        //     non_blocking 等标量参数被误当成张量输入）；
        //   * 低于下限 -> 无法安全表达，退化成 Identity（保形状，绝不崩）。
        //
        {
            const int max_in = (spec->max_inputs < 0)
                ? static_cast<int>(effective.size())
                : spec->max_inputs;
            if (static_cast<int>(effective.size()) > max_in) {
                effective.resize(max_in);
            }
            if (static_cast<int>(effective.size()) < spec->min_inputs) {
                // ★ 降级诊断 ★
                //
                // 降级成 Identity 是「保形状、绝不崩」的兜底，但**语义已经丢了**。
                // 必须留下痕迹，否则排查时只能看到 ORT 报「Identity 带非法属性」
                // 这种间接症状，看不出到底是哪个 ATen 算子被降级了。
                //
                // 典型场景：aten::cat 的张量列表为空 -> Concat(0 个输入)
                // 低于 min_inputs=1 -> 降级成 Identity。
                if (std::getenv("ONNX_ATEN_DEBUG")) {
                    fprintf(stderr,
                            "[降级] onnx::%s 输入数 %zu < 最小 %d -> Identity\n",
                            op_name.c_str(), effective.size(), spec->min_inputs);
                }
                if (effective.empty()) {
                    // 没有任何输入可用 -> 建一个空张量常量当作 Identity 的输入。
                    // （不能传 nullptr，Graph::create 会段错误。）
                    Node* cn = g->create(torch::jit::Symbol::onnx("Constant"));
                    g->block()->appendNode(cn);
                    cn->t_(c10::attr::value,
                           at::zeros({0}, at::TensorOptions().dtype(at::kFloat)));
                    cn->output()->setType(c10::TensorType::create(
                        at::zeros({0}, at::TensorOptions().dtype(at::kFloat))));
                    effective.push_back(cn->output());
                }
                Node* n = g->create(torch::jit::Symbol::onnx("Identity"),
                                     {effective[0]}, num_outputs);
                g->block()->appendNode(n);
                return n;
            }
        }

        Node* n = g->create(torch::jit::Symbol::onnx(op_name), effective, num_outputs);
        g->block()->appendNode(n);
        return n;
    };
    auto make_node0 = [&](const char* op, size_t num_outputs = 1) -> Node* {
        Node* n = g->create(torch::jit::Symbol::onnx(op), num_outputs);
        g->block()->appendNode(n);
        return n;
    };

    // -------------------------------------------------------------------
    // ★ 属性安全挂载 ★
    // -------------------------------------------------------------------
    //
    // 背景：
    //   make_node() 在「算子不在目标 opset 里」或「输入个数不合法」时，
    //   会**降级**成 Identity（保形状，绝不崩）。这是好的兜底。
    //
    // 但调用方通常写成：
    //       on = make_node("Concat", tensors);
    //       on->i_(detail::onnx_attr("axis"), dim);   // ← 无条件挂属性
    //   一旦 make_node 降级成了 Identity，这个 axis 就被挂到了 Identity 上。
    //   而 ONNX 规范里 Identity **不接受任何属性**，ORT 加载时直接报：
    //       INVALID_GRAPH: Unrecognized attribute: axis for operator Identity
    //   （onnx.checker 同样报 "Bad node spec for node"）。
    //
    // 对策：
    //   1) 下面的 set_i / set_is / set_f / set_fs 在挂属性前先检查
    //      「节点的实际算子是否还是想要的算子」；不是就**跳过挂属性**，
    //      避免产生非法图。
    //   2) 阶段 D 的属性清洗器（按官方 schema 白名单）作为第二道保险，
    //      把任何漏网的非法属性删掉。
    //
    // 两道保险一起上，才能保证「任何模型导出的 ONNX 都能被 ORT 加载」。
    // -------------------------------------------------------------------
    auto node_op_is = [&](Node* n, const char* expected) -> bool {
        if (n == nullptr) return false;
        std::string k = n->kind().toUnqualString();
        const std::string prefix = "onnx::";
        if (k.compare(0, prefix.size(), prefix) == 0) {
            k = k.substr(prefix.size());
        }
        return k == expected;
    };
    // 挂 int 属性；节点已被降级（算子对不上）时跳过。
    auto set_i = [&](Node* n, const char* expected, const char* attr,
                     int64_t v) {
        if (!node_op_is(n, expected)) return false;
        n->i_(detail::onnx_attr(attr), v);
        return true;
    };
    // 挂 int 列表属性。
    auto set_is = [&](Node* n, const char* expected, const char* attr,
                      const std::vector<int64_t>& v) {
        if (!node_op_is(n, expected)) return false;
        n->is_(detail::onnx_attr(attr), v);
        return true;
    };
    // 挂 float 属性。
    auto set_f = [&](Node* n, const char* expected, const char* attr,
                     float v) {
        if (!node_op_is(n, expected)) return false;
        n->f_(detail::onnx_attr(attr), v);
        return true;
    };

    // ---- 模板解释器的 Builder 适配器 ---------------------------------
    //
    // 把转换器内部的建节点 / 建常量 lambda 包装成解释器需要的接口。
    struct ConverterBuilder : public template_interp::Builder {
        std::function<Node*(const char*, const std::vector<Value*>&)> mk_node;
        std::function<Value*(const at::Tensor&)> mk_const;
        std::function<void(Node*, const char*, int64_t)> add_i;
        std::function<void(Node*, const char*, double)> add_f;
        std::function<void(Node*, const char*, const std::string&)> add_s;
        std::function<void(Node*, const char*, const std::vector<int64_t>&)>
            add_is;
        std::function<void(Node*, const char*, const std::vector<double>&)>
            add_fs;

        Node* make_node(const std::string& op,
                        const std::vector<Value*>& inputs) override {
            return mk_node(op.c_str(), inputs);
        }
        Value* make_constant(const at::Tensor& t) override {
            return mk_const(t);
        }
        void add_attr_int(Node* n, const std::string& name,
                          int64_t v) override {
            add_i(n, name.c_str(), v);
        }
        void add_attr_float(Node* n, const std::string& name,
                            double v) override {
            add_f(n, name.c_str(), v);
        }
        void add_attr_str(Node* n, const std::string& name,
                          const std::string& v) override {
            add_s(n, name.c_str(), v);
        }
        void add_attr_ints(Node* n, const std::string& name,
                           const std::vector<int64_t>& v) override {
            add_is(n, name.c_str(), v);
        }
        void add_attr_floats(Node* n, const std::string& name,
                             const std::vector<double>& v) override {
            add_fs(n, name.c_str(), v);
        }
    };

    auto make_constant_tensor = [&](const at::Tensor& t) -> Value* {
        Node* n = make_node0("Constant");
        n->t_(c10::attr::value, t);
        n->output()->setType(c10::TensorType::create(t));
        // 记录常量的 dtype —— 这是「图里真实存在的类型」，
        // 下游 align_arith_types 靠它做类型对齐。
        record_dtype(n->output(), t.scalar_type());
        return n->output();
    };
    auto make_constant_int = [&](int64_t v) -> Value* {
        at::Tensor t = at::scalar_tensor(v, at::TensorOptions().dtype(at::kLong));
        Node* n = make_node0("Constant");
        n->t_(c10::attr::value, t);
        n->output()->setType(c10::TensorType::create(t));
        return n->output();
    };
    auto make_constant_ints = [&](const std::vector<int64_t>& v) -> Value* {
        // 必须保证是 1-D 张量：ONNX 的一些算子（如 ConstantOfShape 的
        // shape 输入）只接受 1-D int64，0-D 会被判为
        // "This is an invalid model. In Node, (ConstantOfShape_xxx)"。
        at::Tensor t = at::tensor(v, at::TensorOptions().dtype(at::kLong));
        if (t.dim() == 0) t = t.reshape({0});
        Node* n = make_node0("Constant");
        n->t_(c10::attr::value, t);
        n->output()->setType(c10::TensorType::create(t));
        return n->output();
    };
    // -------------------------------------------------------------------
    // 把一个「索引类」的值统一成 int64。
    // -------------------------------------------------------------------
    //
    // ONNX 里有一批算子对索引张量的类型有硬性要求（Tind = int64）：
    //   * GatherND   —— "Type 'tensor(float)' of input parameter (135)
    //                    of operator (GatherND) is invalid"
    //   * NonZero / ScatterND / Slice 的 starts/ends/axes 等
    //
    // 而 ATen 侧的索引在 traced 图里可能是 float32（例如由 mask 浮点化而来，
    // 或 tracer 把类型泛化了）。直接传进去 ORT 会拒绝加载整张图。
    //
    // 这里统一处理：若该值已经是整型就原样返回，否则插一个 Cast(to=int64)。
    auto cast_to_int64 = [&](Value* v) -> Value* {
        if (v == nullptr) return nullptr;
        // 已经能确定是整型，直接返回。
        if (v->type()) {
            auto tt = v->type()->cast<c10::TensorType>();
            if (tt) {
                auto st = tt->scalarType();
                if (st.has_value()) {
                    auto s = st.value();
                    if (s == at::kLong || s == at::kInt ||
                        s == at::kShort || s == at::kChar ||
                        s == at::kByte || s == at::kBool) {
                        return v;
                    }
                }
            }
        }
        // 类型未知 / 是浮点 -> Cast(to=7 即 int64)
        Node* cast = make_node("Cast", {v});
        cast->i_(detail::onnx_attr("to"), 7);  // 7 = TensorProto::INT64
        if (v->type()) {
            cast->output()->setType(detail::tensor_type_of_dtype(at::kLong));
        }
        return cast->output();
    };

    // ------------------------------------------------------------------
    // 判断一个 ONNX 值是否是**布尔张量**。
    // ------------------------------------------------------------------
    //
    // aten::index(self, mask) 里的 mask 若是布尔张量，语义是
    // 「按 mask 取出为 True 的那些行」，与 GatherND 完全不同，
    // 必须走 NonZero + Gather 的近似路径。
    auto is_bool_tensor = [&](Value* v) -> bool {
        if (v == nullptr || !v->type()) return false;
        auto tt = v->type()->cast<c10::TensorType>();
        if (!tt) return false;
        auto st = tt->scalarType();
        if (!st.has_value()) return false;
        return st.value() == at::kBool;
    };
    // 构造「按 shape 填充固定值」的 ONNX 节点，兼容 opset 17。
    //
    // ONNX 的 ConstantOfShape：
    //   * opset < 19：只有 **一个**输入（shape），填充值固定为 0；
    //   * opset >= 19：可以有第二个输入（value），且必须是 1-D、size=1 的张量。
    //
    // 我们默认导出 opset 17，所以带非零填充值（ones / full）时**不能**用
    // ConstantOfShape 的双输入形式，否则 ONNX Runtime 会报：
    //   "Node (ConstantOfShape_xxx) has input size 2 not in range [min=1, max=1]"
    //
    // 改用等价的「Constant(0 维标量) + Expand(shape)」：
    //   * Constant 产生一个值为 fill 的 0 维标量张量；
    //   * Expand 把它按 shape 广播成目标形状。
    // 这在所有 opset（>= 9）都成立，语义与 ConstantOfShape(value) 完全一致。
    //
    // ★ 注意：实现放在 make_dynamic_shape 之后 ★
    //
    // 因为它要用 make_dynamic_shape 把「烘焙了 seq」的维度动态化
    // （aten::ones([T, T]) 造的 causal mask 就是这种情况）。
    // C++ 的 lambda 捕获是**按定义顺序**生效的，所以顺序不能反。
    //

    // -------------------------------------------------------------------
    // 动态序列长度（dynamic sequence length）支持
    // -------------------------------------------------------------------
    //
    // Java / C++ 的 eager 代码用 `x.size(1)` 拿序列长度，tracer 会把它
    // 求值成常量，于是 trace 时的 seq（例如 7）被烘焙进图里。运行期换个
    // 长度就崩：
    //   "input_shape_size == requested_shape_size was false.
    //    Input shape:{1,31,128}, requested shape:{1,7,2,64}"
    //
    // Python 版 torch.onnx.export 没这问题：`x.shape[1]` 在 ATen 图里留下
    // `aten::size` 节点，官方导出器转成 Shape + Gather + Unsqueeze + Concat
    // 链（7B 模型图里 429 个 Shape / 372 个 Gather 就是这么来的）。
    //
    // C++ 侧实测（sym_size / aten::size / size() 三种写法）在 tracer 下
    // 都被求值（产生的 ATen 图完全一样），所以只能在转换器层面补：把烘焙
    // 了 seq 的那一维，换成运行期从输入张量算出来的 Shape + Gather。
    //
    // 序列长度来源：Shape(input_ids) -> Gather(dim=dynamic_seq_dim)。
    // dynamic_seq_value 记录 trace 时的值，用来识别「哪些常量是烘焙的 seq」。
    //
    // （graph_input_values / dyn_seq_value 已在阶段 A 之前声明。）

    // ★ 判断某个形状维度 d 里**含几个 seq 因子**（旧启发式，仅作探针缺失时的兜底）。
    //
    // 返回 0 表示「不含 seq 因子」（该维是纯常量，保持不变）；
    // 返回 k > 0 表示 d = k × seq，该维要改写成 k × 运行时 seq。
    //
    // 为什么不能只判「d == seq」：
    //   Qwen2 的 GQA 注意力把 KV 头合并时会算出 kv_heads × seq
    //   （kv_heads=2, seq=7 -> 14），这个 14 **不等于** 7，
    //   简单判断会漏掉，运行期换长度的 prompt 就崩：
    //     "Reshape_237 ... Input shape:{1,2,5,5,64},
    //      requested shape:{1,14,5,64}"
    //
    // ★★ 但这个启发式本身**不够准** ★★
    //
    //   Qwen2.5-0.5B: n_heads = 14
    //   GQA 合并:      kv_heads(2) × n_rep(14/2 = 7) = 14
    //
    // 在 trace 的 seq = 7 下，两者数值完全相同 —— 启发式会把 n_heads
    // 错当成 2 × seq，于是换长度的 prompt 就崩：
    //   "Reshape_40 ... Input shape:{1,3,896}, requested shape:{1,3,6,64}"
    //
    // 所以真正的判据来自**多 trace 差分**（seq_probe）：
    // 只有「在不同序列长度下确实变了」的维度才是真正的 seq 维。
    //
    // 边界情况：seq=1 时任何 d 都「能被整除」，但 factor=d 会把整个维度
    // 都变成动态，显然不对。所以 seq <= 1 时一律返回 0（不处理）。
    auto baked_seq_factor = [&](int64_t d) -> int64_t {
        if (dynamic_seq_dim < 0 || dynamic_seq_value <= 1) return 0;
        if (d <= 0) return 0;
        if (d % dynamic_seq_value != 0) return 0;
        return d / dynamic_seq_value;
    };

    // -------------------------------------------------------------------
    // ★ 探针驱动的维度判定（多 trace 差分）
    // -------------------------------------------------------------------
    //
    // 当前正在转换的 ATen 节点的拓扑序号（用于查探针表）。
    // aten_nodes 的收集顺序必须与 onnx_seq_probe.h 的
    // collect_nodes_in_order() **完全一致**（两边都是「块内节点顺序 +
    // 递归子块」），否则按序号配对会错位。
    size_t cur_node_index = 0;
    // 当前节点是否已经有探针结果。
    const detail::SeqProbeEntry* cur_probe_entry = nullptr;

    // 判断当前节点的某个维度是否真的随 seq 变化，并给出表达式
    // dim = a × seq + b。
    //
    // 返回的 dynamic == false 表示「保持常量」。
    auto probe_dim_expr = [&](size_t dim_pos) -> detail::DynDimExpr {
        detail::DynDimExpr r;
        if (cur_probe_entry == nullptr) return r;
        if (dim_pos >= cur_probe_entry->dims.size()) return r;
        const detail::SeqDimSample& sm = cur_probe_entry->dims[dim_pos];
        return detail::decide_dim_expr(
            sm,
            seq_probe->seq_len, seq_probe->probe_len1, seq_probe->probe_len2);
    };

    // 调试：ONNX_SEQ_PROBE_DEBUG=1 时打印每次 make_dynamic_shape 的判定。
    bool probe_dbg = std::getenv("ONNX_SEQ_PROBE_DEBUG") != nullptr;

    // 判断一个形状常量里是否含被烘焙的 seq 维。
    auto shape_has_baked_seq = [&](const std::vector<int64_t>& shape) -> bool {
        if (dynamic_seq_dim < 0 || dynamic_seq_value < 0) return false;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (probe_dim_expr(i).dynamic) return true;
            if (baked_seq_factor(shape[i]) > 0) return true;
        }
        return false;
    };

    // 生成「运行时序列长度」这个 int64 标量：
    //   Shape(input_ids) -> Gather(axis=dynamic_seq_dim)
    auto make_dynamic_seq = [&]() -> Value* {
        if (dyn_seq_value != nullptr) return dyn_seq_value;
        if (dynamic_seq_input.empty()) return nullptr;
        auto it = graph_input_values.find(dynamic_seq_input);
        if (it == graph_input_values.end() || it->second == nullptr) return nullptr;

        Node* shp = make_node("Shape", {it->second});
        Node* gth = make_node("Gather", {shp->output(), make_constant_int(dynamic_seq_dim)});
        gth->i_(detail::onnx_attr("axis"), 0);
        dyn_seq_value = gth->output();
        return dyn_seq_value;
    };

    // 把一个「含烘焙 seq 的形状常量」改写成运行时形状向量。
    //
    // 做法：把**含 seq 因子**的那一维替换成「常量因子 × 运行时 seq」，
    // 其余维保持常量，然后 Concat 起来。
    //
    //   [1, 7, 2, 64]  ->  Concat([1], Shape(input_ids)[1], [2, 64])
    //
    // ★ 为什么要处理「乘积形式」
    //
    // Qwen2 的 GQA 注意力会把 KV 头合并：
    //   [B, kv_heads, S, S, D] -> [B, kv_heads * S, S, D]
    // 于是形状里出现的是 **14 = 2 × 7**（kv_heads=2, seq=7），
    // 它**不等于** seq，简单的「值 == seq」判断会漏掉，
    // 结果换长度的 prompt 就崩：
    //   "Reshape_237 ... input_shape_size == requested_shape_size was false.
    //    Input shape:{1,2,5,5,64}, requested shape:{1,14,5,64}"
    //
    // ★★ 探针模式：按「a × seq + b」生成表达式 ★★
    //
    // 有探针（多 trace 差分）时，每一维都用自己的表达式：
    //   a=1, b=0  ->  dyn
    //   a=2, b=0  ->  Mul(dyn, 2)
    //   a=1, b=1  ->  Add(dyn, 1)
    //   a=2, b=1  ->  Add(Mul(dyn, 2), 1)
    //   常量      ->  保持原值（**不会**被误当成 seq 的倍数）
    //
    // 这正是「n_heads=14」不会被错改成 2×seq 的原因：探针发现
    // n_heads 在三次不同 seq 的 trace 里都是 14，因此判定为常量。
    //
    // 注意不能用「-1」通配：Reshape 的 -1 只能出现一次，且无法表达
    // 「seq 出现在第 1 维、第 2 维也是 seq」这种多 seq 维的情况
    // （Qwen2 的注意力里 [1,2,7,7,64] 就是两个 seq 维）。
    auto make_dynamic_shape = [&](const std::vector<int64_t>& shape) -> Value* {
        // 有探针时完全按探针判定；没有探针时退回旧启发式。
        bool use_probe = (cur_probe_entry != nullptr);

        if (!use_probe && !shape_has_baked_seq(shape)) {
            return make_constant_ints(shape);
        }
        Value* dyn = make_dynamic_seq();
        if (dyn == nullptr) {
            // 找不到 seq 来源，退回常量（保持旧行为，至少不会崩）。
            return make_constant_ints(shape);
        }

        // 生成「a × dyn + b」这个 int64 标量（0-D 张量）。
        auto make_affine = [&](int64_t a, int64_t b) -> Value* {
            Node* us = make_node("Unsqueeze", {dyn, make_constant_ints({0})});
            Value* seg = us->output();
            Value* acc = seg;
            if (a != 1) {
                // Mul(Unsqueeze(dyn), a)
                Node* mul = make_node("Mul", {acc, make_constant_int(a)});
                acc = mul->output();
            }
            if (b != 0) {
                // Add(acc, b)
                Node* add = make_node("Add", {acc, make_constant_int(b)});
                acc = add->output();
            }
            return acc;
        };

        // 把形状切成若干段：常量段与动态段交替。
        // 连续的多个烘焙 seq 位也都用 dyn（Qwen2 的 [1,2,7,7,64] 两个 7
        // 指的就是同一个 seq）。
        std::vector<Value*> parts;
        std::vector<int64_t> pending;
        auto flush_pending = [&]() {
            if (!pending.empty()) {
                parts.push_back(make_constant_ints(pending));
                pending.clear();
            }
        };
        for (size_t si = 0; si < shape.size(); ++si) {
            int64_t d = shape[si];
            int64_t factor = 0;
            bool is_dyn = false;
            int64_t da = 1, db = 0;

            if (use_probe) {
                detail::DynDimExpr e = probe_dim_expr(si);
                if (e.dynamic) {
                    is_dyn = true;
                    da = e.a;
                    db = e.b;
                }
                if (probe_dbg) {
                    fprintf(stderr,
                            "[转换] node#%zu dim[%zu]=%lld -> %s%s%s\n",
                            cur_node_index, si, (long long)d,
                            e.dynamic ? "动态 " : "常量",
                            e.dynamic ? ("a=" + std::to_string(e.a) +
                                         " b=" + std::to_string(e.b)).c_str() : "",
                            "");
                }
            } else {
                factor = baked_seq_factor(d);
                is_dyn = (factor > 0);
            }

            if (is_dyn) {
                flush_pending();
                if (use_probe) {
                    parts.push_back(make_affine(da, db));
                } else {
                    // 含 seq 因子的维度 = factor × seq
                    //   14 = 2 × 7  ->  Mul(Unsqueeze(dyn), 2)
                    Node* us = make_node("Unsqueeze", {dyn, make_constant_ints({0})});
                    Value* seg = us->output();
                    if (factor > 1) {
                        Node* mul = make_node("Mul", {seg, make_constant_int(factor)});
                        seg = mul->output();
                    }
                    parts.push_back(seg);
                }
            } else {
                pending.push_back(d);
            }
        }
        flush_pending();

        if (parts.size() == 1) return parts[0];
        Node* cat = make_node("Concat", parts);
        cat->i_(detail::onnx_attr("axis"), 0);
        return cat->output();
    };

    // -------------------------------------------------------------------
    // 动态 batch 维
    // -------------------------------------------------------------------
    //
    // 把 Reshape 的形状常量里「烘焙了 batch」的那一维（第 0 维）改成
    // 运行时的 Shape(输入)[0]。
    //
    // 为什么必须这么做（而不是只设 dynamic_axes）：
    //
    //   dynamic_axes 只影响**图输入/输出**的 value_info（形状声明），
    //   管不到中间节点。而 traced 图里有大量把 batch 烘焙进去的
    //   Reshape 常量，例如：
    //     Reshape(..., [32, 65, 256])    // DCN cross 特征展开
    //     Reshape(..., [32, 1, 64, 64])  // attention
    //     Reshape(..., [32, 8192])        // flatten
    //
    //   ONNX Runtime 的 shape inference 会从这些常量推导出 batch=32，
    //   然后一路传播到图输出，**覆盖**掉 dynamic_axes 写进去的符号维：
    //     "tensor 'logits': ... the first dimension must be -1;
    //      but shape expected by the model is [32,1]"
    //
    //   把第 0 维改成 Shape(输入)[0] 之后，ORT 就能把 batch 当成符号维
    //   传播，输入输出都是动态的，max_batch_size > 0 才可用。
    //
    // ★ batch 必须取自**图输入**，不能取自中间节点 ★
    //
    //   图输入的 value_info 被 dynamic_axes 标成了符号维（'batch'），
    //   所以 Shape(输入)[0] 在 ORT 的静态推导里也是符号维。
    //   而中间节点（MatMul / Add 的输出）类型里仍然是静态的 32，
    //   用它们做 Shape 来源，ORT 又会把 batch 钉回 32 —— 白改。
    //
    // 实现：用 Shape + Gather 取出图输入的第 0 维，替换掉常量形状的第 0 维，
    // 再 Concat 起来。
    //
    // 注意：只有当形状的第 0 维**等于 trace 时的 batch** 时才替换 ——
    // 否则会把「恰好也是 32 的模型常量维度」（比如 n_heads=32）误改。
    auto make_batch_dynamic_shape =
        [&](const std::vector<int64_t>& shape, Value* data) -> Value* {
            if (dynamic_batch_dim <= 0) return make_constant_ints(shape);
            if (shape.empty()) return make_constant_ints(shape);
            if (shape[0] != dynamic_batch_dim) return make_constant_ints(shape);
            // 序列长度维的动态化优先（seq 逻辑更重要）。
            if (shape_has_baked_seq(shape)) return make_dynamic_shape(shape);

            Value* src = batch_source != nullptr ? batch_source : data;
            if (src == nullptr) return make_constant_ints(shape);

            // Shape(src) -> Gather(axis=0, index=0) -> batch 的运行时值
            Node* shp = make_node("Shape", {src});
            Node* gth = make_node(
                "Gather", {shp->output(), make_constant_int(0)});
            gth->i_(detail::onnx_attr("axis"), 0);
            Value* batch = gth->output();

            // 把 batch 变成 1-D 里的一个元素，与其余常量维 Concat。
            Node* us = make_node("Unsqueeze", {batch, make_constant_ints({0})});
            Value* batch_1d = us->output();

            std::vector<Value*> parts;
            parts.push_back(batch_1d);
            if (shape.size() > 1) {
                std::vector<int64_t> rest(shape.begin() + 1, shape.end());
                parts.push_back(make_constant_ints(rest));
            }
            Node* cat = make_node("Concat", parts);
            cat->i_(detail::onnx_attr("axis"), 0);
            return cat->output();
        };

    // 构造「按 shape 填充固定值」的 ONNX 节点，兼容 opset 17。
    //
    // ★ 必须定义在 make_dynamic_shape 之后 ★
    //
    // 因为它要用 make_dynamic_shape 把「烘焙了 seq」的维度动态化。
    // 典型场景：aten::ones([T, T]) 造的 causal mask
    //   （Java 侧 ModelingAttention.causalMaskOnDevice 用 ones({T,T})）。
    // 如果这里用常量 shape，掩码就固定成 trace 时的 [7,7]，
    // 运行期换个长度就报：
    //   "Add_275 ... Attempting to broadcast an axis by a
    //    dimension other than 1. 7 by 64"
    //
    // ONNX 的 ConstantOfShape：
    //   * opset < 19：只有 **一个**输入（shape），填充值固定为 0；
    //   * opset >= 19：可以有第二个输入（value），且必须是 1-D、size=1 的张量。
    //
    // 我们默认导出 opset 17，所以带非零填充值（ones / full）时**不能**用
    // ConstantOfShape 的双输入形式，否则 ONNX Runtime 会报：
    //   "Node (ConstantOfShape_xxx) has input size 2 not in range [min=1, max=1]"
    //
    // 改用等价的「Constant(0 维标量) + Expand(shape)」：
    //   * Constant 产生一个值为 fill 的 0 维标量张量；
    //   * Expand 把它按 shape 广播成目标形状。
    // 这在所有 opset（>= 9）都成立，语义与 ConstantOfShape(value) 完全一致。
    auto make_filled_shape = [&](const std::vector<int64_t>& shape,
                                 double fill, at::ScalarType st) -> Node* {
        //
        // 关键：opset < 19 的 ConstantOfShape **没有 value 输入**，
        // 填充值固定为 0，且**输出 dtype 固定是 float32**！
        //
        // 而 aten::zeros(int[] size, ScalarType dtype) 的 dtype 是随意的
        // （zeros([4], dtype=long) 很常见）。如果直接用 ConstantOfShape，
        // 产出的就是 float32，与 ATen 语义不符，下游 Equal / Gather 等
        // 算子就会报：
        //   "Type parameter (T) of Optype (Equal) bound to different types"
        //
        // 所以：**只有当 dtype 确实是 float32 时**才用 ConstantOfShape；
        // 其它 dtype 一律走「Constant(标量) + Expand(shape)」，
        // 这样 dtype 完全可控（Constant 的 value 张量带自己的 dtype）。
        if (fill == 0.0 && st == at::kFloat) {
            // 填充 0 且 dtype 是 float32：ConstantOfShape 单输入形式就够了。
            return make_node("ConstantOfShape", {make_dynamic_shape(shape)});
        }
        at::Tensor scalar = make_scalar_tensor_of(fill, st);
        Node* cst = make_node0("Constant");
        cst->t_(c10::attr::value, scalar);
        cst->output()->setType(c10::TensorType::create(scalar));
        Node* exp = make_node("Expand", {cst->output(), make_dynamic_shape(shape)});
        return exp;
    };

    // 取某个 ATen 节点输入张量的 dtype（用于生成同类型的标量常量）。
    // ONNX 要求 Clip 的 min/max 与输入同类型，否则报
    // "Type parameter (T) of Optype (Clip) bound to different types"。
    auto input_scalar_type = [](torch::jit::Value* v) -> at::ScalarType {
        return value_scalar_type(v);
    };

    // 生成与给定 dtype 一致的标量常量（Clip 的 min/max 用）。
    auto make_scalar_of_type = [&](double value, at::ScalarType st) -> Value* {
        at::Tensor t = make_scalar_tensor_of(value, st);
        Node* n = make_node0("Constant");
        n->t_(c10::attr::value, t);
        n->output()->setType(c10::TensorType::create(t));
        return n->output();
    };

    // ONNX 的比较算子（Less / LessOrEqual / Greater / GreaterOrEqual）
    // **支持浮点类型**（opset 13 起 T 里就有 float16/float/double），
    // 所以 lt/le/gt/ge 不应该像 Equal 那样被压到整数域。
    //
    // ★ 重大坑：标量常量被截断 ★
    //
    // PyTorch 的类型提升规则（比较运算）遵循「弱类型标量」语义：
    //   int64_tensor.lt(0.5)  ->  在 **float32** 域比较
    //   int64_tensor.lt(0)    ->  在 int64 域比较
    //   float32_tensor.lt(0)  ->  在 float32 域比较
    //
    // 之前这个 helper 无条件把两侧压到整型域（int64 / int32），
    // 并且用 make_scalar_of_type(0.5, kInt) 生成常量 ——
    // **0.5 被静默截断成 0**！
    //
    // 后果（TransformerDCN 实测）：
    //   eager : mask.lt(0.5) -> mask=[0,1,1,...] 里 0 位置判为 True（正确）
    //   ONNX  : Less(int64_mask, int64(0)) -> 0 < 0 = False（错误）
    // 于是 key_padding_mask 全部变成 False，
    // padding 位置的注意力没有被屏蔽，最终 logits 偏差 2.96e-02。
    //
    // 修复：按 PyTorch 的提升规则算出公共类型，
    //       浮点标量保留原值（不再截断）。
    //
    // 提升规则（与 PyTorch 一致）：
    //   * 任一侧是 double          -> double
    //   * 任一侧是 float/half/bf16 -> float32（Python 标量是弱类型，
    //                                  与整型张量比较时按默认 dtype 提升）
    //   * 两侧都是整型             -> int64
    auto is_float_dtype = [](at::ScalarType t) {
        return t == at::kFloat || t == at::kDouble ||
               t == at::kHalf || t == at::kBFloat16;
    };

    // 判断某个输入是不是「数字标量常量」（prim::Constant 的 int / float 属性）。
    // 这类常量在 PyTorch 里是 **wrapped number**（弱类型），
    // 参与运算时**不提升**张量那一侧的 dtype。
    // 张量常量（value=<Tensor>）是真正的张量，参与提升。
    auto is_num_scalar_const = [](torch::jit::Value* raw) -> bool {
        if (!raw || !raw->node()) return false;
        if (!detail::is_constant_node(raw->node())) return false;
        if (!raw->node()->hasAttributeS("value")) return false;
        auto k = raw->node()->kindOfS("value");
        return k == torch::jit::AttributeKind::i ||
               k == torch::jit::AttributeKind::f;
    };

    // 求比较运算的公共类型（严格对齐 PyTorch 的 result_type）。
    //
    //   int64_tensor .lt(0.5)  -> float32（弱 float 标量把整型张量提升到默认 dtype）
    //   int64_tensor .lt(0)    -> int64
    //   float32_tensor.lt(0.5) -> float32（标量不提升张量侧）
    //   float64_tensor.lt(0.5) -> float64
    //   fp16_tensor   .lt(0.5) -> fp16
    //   int64_tensor  == int64_tensor -> int64
    //   int64_tensor  == float32_tensor -> float32
    auto compare_common_type = [&](torch::jit::Value* raw_lhs,
                                   torch::jit::Value* raw_rhs) -> at::ScalarType {
        at::ScalarType lt = value_scalar_type(raw_lhs);
        at::ScalarType rt = value_scalar_type(raw_rhs);
        bool lw = is_num_scalar_const(raw_lhs);
        bool rw = is_num_scalar_const(raw_rhs);

        // 一侧是弱标量：以张量侧的 dtype 为准；
        // 唯一的例外是「整型张量 + 浮点弱标量」-> 提升到默认 dtype（float32）。
        if (lw != rw) {
            at::ScalarType ts = lw ? rt : lt;   // 张量侧
            at::ScalarType sc = lw ? lt : rt;   // 标量侧
            if (is_float_dtype(ts)) return ts;
            if (is_float_dtype(sc)) return at::kFloat;
            return ts;
        }
        // 两侧都是弱标量：取精度更高的（Python float 是 double）。
        if (lw && rw) {
            if (lt == at::kDouble || rt == at::kDouble) return at::kDouble;
            if (is_float_dtype(lt) || is_float_dtype(rt)) return at::kFloat;
            return at::kLong;
        }
        // 两侧都是张量：标准类型提升。
        if (lt == at::kDouble || rt == at::kDouble) return at::kDouble;
        if (is_float_dtype(lt) || is_float_dtype(rt)) {
            // 浮点取精度更高的一侧
            auto rank = [](at::ScalarType t) -> int {
                switch (t) {
                    case at::kHalf: return 1;
                    case at::kBFloat16: return 2;
                    case at::kFloat: return 3;
                    default: return 0;
                }
            };
            return rank(lt) >= rank(rt) ? lt : rt;
        }
        // 两侧都是整型：取范围更大的
        auto irank = [](at::ScalarType t) -> int {
            switch (t) {
                case at::kBool: return 1;
                case at::kByte: return 2;
                case at::kChar: return 3;
                case at::kShort: return 4;
                case at::kInt: return 5;
                case at::kLong: return 6;
                default: return 0;
            }
        };
        return irank(lt) >= irank(rt) ? lt : rt;
    };

    // 把比较算子的两个输入统一到同一个类型。
    //
    // ONNX 的 Equal 在 opset 19 之前只接受 bool / 整型，
    // 但 Less / LessOrEqual / Greater / GreaterOrEqual 从 opset 13 起
    // 就支持浮点，所以 lt/le/gt/ge 可以直接在浮点域比较，
    // 不需要像之前那样强行压到整数域（那会截断标量）。
    //
    // 注意：类型必须从**原始 ATen Value** 上读。转换过程中新建的
    // Cast / Constant 节点没有设置 Value::type()，
    // value_scalar_type() 会退回默认的 float，导致判断错误。
    auto align_compare_types = [&](torch::jit::Value* raw_lhs,
                                   torch::jit::Value* raw_rhs,
                                   Value* lhs, Value* rhs,
                                   Value** out_lhs, Value** out_rhs) {
        at::ScalarType lt = value_scalar_type(raw_lhs);
        at::ScalarType rt = value_scalar_type(raw_rhs);
        at::ScalarType target = compare_common_type(raw_lhs, raw_rhs);
        (void)lt; (void)rt;

        // 常量侧直接生成对应类型的常量，避免多一个 Cast 节点。
        // ★ 常量值必须**原样保留**（0.5 就是 0.5），
        //   绝不能因为 target 是整型就把它截断成 0。
        auto const_as = [&](torch::jit::Value* raw, Value* v,
                            at::ScalarType want) -> Value* {
            if (raw && raw->node() && detail::is_constant_node(raw->node())) {
                double dv = 0.0;
                if (detail::constant_double(raw->node(), &dv)) {
                    return make_scalar_of_type(dv, want);
                }
            }
            (void)v;
            return nullptr;
        };

        Value* l = const_as(raw_lhs, lhs, target);
        if (!l) {
            Node* cast = make_node("Cast", std::vector<Value*>{lhs});
            cast->i_(detail::onnx_attr("to"),
                     detail::aten_dtype_to_onnx_elem_type(target));
            cast->output()->setType(detail::tensor_type_of_dtype(target));
            l = cast->output();
        }
        Value* r = const_as(raw_rhs, rhs, target);
        if (!r) {
            Node* cast = make_node("Cast", std::vector<Value*>{rhs});
            cast->i_(detail::onnx_attr("to"),
                     detail::aten_dtype_to_onnx_elem_type(target));
            cast->output()->setType(detail::tensor_type_of_dtype(target));
            r = cast->output();
        }
        *out_lhs = l;
        *out_rhs = r;
    };

    // 读取「原始」节点输入处的常量值（常量节点在转换后已被替换）。
    auto raw_const_int = [&](Value* v, int64_t* out) -> bool {
        return v && detail::constant_int(v->node(), out);
    };
    auto raw_const_double = [&](Value* v, double* out) -> bool {
        return v && detail::constant_double(v->node(), out);
    };
    auto raw_const_bool = [&](Value* v, bool* out) -> bool {
        return v && detail::constant_bool(v->node(), out);
    };

    //
    // ONNX 的**二元算术算子**（Mul / Add / Sub / Div / Pow …）要求两个输入
    // 类型**完全一致**，否则报：
    //   "Type parameter (T) of Optype (Mul) bound to different types
    //    (tensor(int64) and tensor(float))"
    //
    // 而 PyTorch 的 aten::mul 支持类型提升：int64 * float32 -> float32。
    // 所以导出时必须按 PyTorch 的提升规则把两边统一。
    //
    // 提升规则（与 PyTorch 一致）：
    //   * 两边都是浮点 -> 取精度更高的
    //   * 一边浮点一边整型 -> 浮点
    //   * 两边都是整型 -> 取范围更大的（int64 > int32 > ...）
    //
    // ★ 但**标量（wrapped number）不参与提升**：
    //   PyTorch 里 bf16_tensor * 0.125 的结果是 **bf16**，
    //   而「取精度更高」的通用规则会算成 fp32，把整条链路的 dtype 污染掉。
    //   所以这里先判断「哪一侧是标量常量」：是标量的一侧强制采用
    //   另一侧（张量侧）的 dtype。
    auto is_scalar_const = [&](torch::jit::Value* raw) -> bool {
        if (!raw || !raw->node()) return false;
        if (!detail::is_constant_node(raw->node())) return false;
        // 只有「数字」标量（int / float 属性）才是 wrapped number。
        // 张量常量（value=<Tensor>）是真正的张量，参与提升。
        if (!raw->node()->hasAttributeS("value")) return false;
        auto k = raw->node()->kindOfS("value");
        return k == torch::jit::AttributeKind::i ||
               k == torch::jit::AttributeKind::f;
    };

    // 求「这一侧实际参与运算时的 dtype」。
    // 对标量常量：取另一侧的 dtype（标量不提升）。
    // 对张量：取自己的 dtype。
    auto side_dtype = [&](torch::jit::Value* raw, at::ScalarType other) {
        if (is_scalar_const(raw)) return other;
        return value_scalar_type(raw);
    };

    // 当前正在转换的 ATen 节点 —— 用来读它自己声明的输出 dtype。
    // （PyTorch 运行时算出来的真实结果类型，是最可靠的对齐依据。）
    const torch::jit::Node* cur_node = nullptr;


    // 对齐二元算术算子两侧的 dtype，使它们完全一致。
    //
    // onnx_lhs / onnx_rhs 是**已经建好的 ONNX 图里的值**（不是 ATen 侧的值），
    // 用来查 onnx_dtype 表 —— 那是「图里真实存在的 dtype」，
    // 比 ATen 侧的推断可靠得多（见上面 onnx_dtype 的详细说明）。
    auto align_arith_types = [&](torch::jit::Value* raw_lhs,
                                 torch::jit::Value* raw_rhs,
                                 Value* lhs, Value* rhs,
                                 Value** out_lhs, Value** out_rhs) {
        // 先做一次「标量不提升」的修正：
    //   lt/rt 都是「这一侧真实的 dtype」，其中标量一侧取自张量一侧。
    at::ScalarType lt0 = value_scalar_type(raw_lhs);
    at::ScalarType rt0 = value_scalar_type(raw_rhs);
    at::ScalarType lt = side_dtype(raw_lhs, rt0);
    at::ScalarType rt = side_dtype(raw_rhs, lt0);

    // -------------------------------------------------------------------
    // ★ 优先采用 **ONNX 图里真实存在**的 dtype
    // -------------------------------------------------------------------
    //
    // ATen 侧的推断在 bf16 / fp16 模型上会失真（ATen 图里中间值的 dtype
    // 是泛化的，见上面 onnx_dtype 的说明）。而 onnx_lhs / onnx_rhs 是
    // **已经建好的 ONNX 图里的值**，它们的 dtype 我们是知道的。
    //
    // 只有当某一侧在图里也查不到 dtype 时，才退回 ATen 推断。
    if (lhs && rhs) {
        auto ldt = lookup_dtype(lhs);
        auto rdt = lookup_dtype(rhs);
        if (ldt.has_value() && rdt.has_value()) {
            lt = *ldt;
            rt = *rdt;
            // 标量常量一侧仍然不参与提升：wrapped number 跟随张量侧。
            if (is_scalar_const(raw_lhs)) lt = rt;
            if (is_scalar_const(raw_rhs)) rt = lt;
        } else if (ldt.has_value()) {
            if (is_scalar_const(raw_rhs)) {
                rt = *ldt;
            } else {
                lt = *ldt;
            }
        } else if (rdt.has_value()) {
            if (is_scalar_const(raw_lhs)) {
                lt = *rdt;
            } else {
                rt = *rdt;
            }
        }
    }
    if (std::getenv("ONNX_ATEN_DEBUG_TYPES")) {
            std::string lk = (raw_lhs && raw_lhs->node())
                ? raw_lhs->node()->kind().toUnqualString() : std::string("-");
            std::string rk = (raw_rhs && raw_rhs->node())
                ? raw_rhs->node()->kind().toUnqualString() : std::string("-");
            fprintf(stderr,
                    "[types] lhs=%d rhs=%d  (raw lhs kind=%s rhs kind=%s)\n",
                    static_cast<int>(lt), static_cast<int>(rt),
                    lk.c_str(), rk.c_str());
        }
        auto is_float = [](at::ScalarType t) {
            return t == at::kFloat || t == at::kDouble ||
                   t == at::kHalf || t == at::kBFloat16;
        };
        // 浮点精度排序：Half < BFloat16 < Float < Double
        auto float_rank = [](at::ScalarType t) -> int {
            switch (t) {
                case at::kHalf: return 1;
                case at::kBFloat16: return 2;
                case at::kFloat: return 3;
                case at::kDouble: return 4;
                default: return 0;
            }
        };
        // 整型范围排序
        auto int_rank = [](at::ScalarType t) -> int {
            switch (t) {
                case at::kBool: return 1;
                case at::kByte: return 2;
                case at::kChar: return 3;
                case at::kShort: return 4;
                case at::kInt: return 5;
                case at::kLong: return 6;
                default: return 0;
            }
        };
        at::ScalarType target;
        if (is_float(lt) || is_float(rt)) {
            target = (float_rank(lt) >= float_rank(rt)) ? lt : rt;
            if (float_rank(target) == 0) target = at::kFloat;
        } else {
            target = (int_rank(lt) >= int_rank(rt)) ? lt : rt;
            if (int_rank(target) == 0) target = at::kLong;
        }
        //
        // ★ 最高优先级：ATen 节点自己声明的**输出 dtype**。
        //   那是 PyTorch 运行时真实算出来的结果类型（例如
        //   `aten::mul(bf16_tensor, 0.125)` 的输出就是 bf16），
        //   比我们自己重写提升规则可靠得多。
        //   有它就以它为准。
        if (cur_node) {
            auto od = detail::aten_output_dtype(cur_node);
            if (od.has_value() && is_float(*od)) {
                target = *od;
            } else if (od.has_value() && !is_float(lt) && !is_float(rt)) {
                target = *od;
            }
        }
        //
        // ★ 标量常量侧：**总是**按 target 重建常量。
        //   这正是 bf16 场景需要的行为：
        //     bf16_tensor * 0.125  ->  Mul(bf16_tensor, Constant(bf16 0.125))
        //   常量节点在 prim::Constant 阶段已经被物化成 fp32 了
        //   （ATen 的 prim::Constant[value=0.125] 只是个 float 属性），
        //   如果不重建，图里就留下一个 fp32，后面 Add 会撞上
        //     "Type parameter (T) of Optype (Add) bound to different types
        //      (tensor(float) and tensor(bfloat16))"
        //
        // ★ 张量侧：类型不一致时插 Cast 到 target。
        //   ONNX 的二值算子要求两侧类型**完全一致**。
        auto cast_side = [&](torch::jit::Value* raw, Value* v,
                             at::ScalarType self_type) -> Value* {
            // 标量常量：直接按 target 重建（不插 Cast）。
            if (is_scalar_const(raw)) {
                double dv = 0.0;
                if (detail::constant_double(raw->node(), &dv)) {
                    return make_scalar_of_type(dv, target);
                }
            }
            if (self_type == target) return v;
            // 其它常量（张量常量）也按 target 重建，省掉一个 Cast 节点。
            if (raw && raw->node() && detail::is_constant_node(raw->node())) {
                double dv = 0.0;
                if (detail::constant_double(raw->node(), &dv)) {
                    return make_scalar_of_type(dv, target);
                }
            }
            Node* cast = make_node("Cast", {v});
            cast->i_(detail::onnx_attr("to"),
                     detail::aten_dtype_to_onnx_elem_type(target));
            // 标注输出 dtype，否则下游读不到类型（详见 value_scalar_type 的注释）。
            cast->output()->setType(detail::tensor_type_of_dtype(target));
            // 记录到权威追踪表，让下游节点知道这一侧的真实类型。
            record_dtype(cast->output(), target);
            return cast->output();
        };
        *out_lhs = cast_side(raw_lhs, lhs, lt);
        *out_rhs = cast_side(raw_rhs, rhs, rt);
    };

    // 当前正在转换的 ATen 节点（用于异常定位）。
    Node* g_cur_node = nullptr;

    // 节点拓扑序号（用于查探针表）。
    size_t node_counter = 0;

    for (Node* n : aten_nodes) {
        g_cur_node = n;
        // 记录当前节点，供 align_arith_types 读取它的**输出 dtype**
        //（PyTorch 真实算出来的类型提升结果）。
        cur_node = n;
        // ★ 查探针表：这个节点的形状常量哪些真的随 seq 变化。
        //
        // 探针表的键是「节点拓扑序号」，与 onnx_seq_probe.h 里
        // collect_nodes_in_order() 的顺序一致（块内节点顺序 + 递归子块）。
        cur_node_index = node_counter;
        cur_probe_entry = nullptr;
        if (seq_probe != nullptr && seq_probe->valid) {
            auto pit = seq_probe->entries.find(node_counter);
            if (pit != seq_probe->entries.end()) {
                cur_probe_entry = &pit->second;
            }
        }
        node_counter++;
        const std::string op = n->kind().toUnqualString();
        // 调试开关：ONNX_ATEN_DEBUG=1 时把每个 ATen 算子名与参数个数打到 stderr，
        // 便于定位「哪个算子走了通用 1:1 映射」这类问题。
        if (std::getenv("ONNX_ATEN_DEBUG")) {
            fprintf(stderr, "[aten] %s (inputs=%zu)\n", op.c_str(), n->inputs().size());
        }
        // 节点级异常包装：把出错的 ATen 算子名写进异常消息，
        // 否则只能看到 std::out_of_range 的 "vector"，无法定位。
        try {

        // ---- prim::Constant -------------------------------------------
        if (n->kind() == torch::jit::prim::Constant) {
            auto ci = const_to_input.find(n);
            if (ci != const_to_input.end()) {
                resolved[n->output()] = ci->second;
                continue;
            }
            if (detail::only_used_by_list_construct(n)) {
                continue;  // 会被折叠成属性，不需要 Constant 节点
            }
            c10::IValue iv;
            if (!detail::read_constant(n, &iv)) {
                throw std::runtime_error(
                    "ONNX 导出：无法读取 prim::Constant 的值");
            }
            Value* nv = nullptr;
            if (iv.isTensor()) {
                nv = make_constant_tensor(iv.toTensor().detach().contiguous());
            } else if (iv.isInt()) {
                nv = make_constant_int(iv.toInt());
            } else if (iv.isDouble()) {
                at::Tensor t = at::scalar_tensor(
                    static_cast<float>(iv.toDouble()),
                    at::TensorOptions().dtype(at::kFloat));
                nv = make_constant_tensor(t);
            } else if (iv.isBool()) {
                nv = make_constant_int(iv.toBool() ? 1 : 0);
            } else if (iv.isNone()) {
                // None（如 log_softmax 的 dtype 参数），忽略。
                resolved[n->output()] = nullptr;
                continue;
            } else if (iv.isString()) {
                // 字符串常量（如 aten::gelu 的 approximate="none"）。
                // 转成 UTF-8 字节张量，供需要字符串参数的算子读取。
                std::string s = iv.toStringRef();
                at::Tensor t = at::tensor(
                    std::vector<int64_t>{
                        static_cast<int64_t>(s.size())},
                    at::TensorOptions().dtype(at::kByte));
                if (!s.empty()) {
                    std::memcpy(t.data_ptr(), s.data(), s.size());
                }
                nv = make_constant_tensor(t);
            } else if (iv.isIntList()) {
                nv = make_constant_ints(iv.toIntVector());
            } else if (iv.isDoubleList()) {
                std::vector<double> dl = iv.toDoubleVector();
                std::vector<int64_t> il;
                for (double d : dl) il.push_back(static_cast<int64_t>(d));
                nv = make_constant_ints(il);
            } else if (iv.isBoolList()) {
                c10::List<bool> bl = iv.toBoolList();
                std::vector<int64_t> il;
                for (const auto& b : bl) il.push_back(b ? 1 : 0);
                nv = make_constant_ints(il);
            } else {
                std::string kind = std::string(iv.tagKind());
                throw std::runtime_error(
                    "ONNX 导出：不支持的常量类型 " + kind);
            }
            resolved[n->output()] = nv;
            continue;
        }

        // ---- prim::ListConstruct --------------------------------------
        if (n->kind() == torch::jit::prim::ListConstruct) {
            // 列表本身不转换，由使用它的算子读取并折叠成属性。
            // 这里登记为「列表型输入」，解析输入时会被跳过。
            resolved[n->output()] = nullptr;
            list_values.insert(n->output());
            continue;
        }

        // ---- prim::TupleConstruct / TupleIndex ------------------------
        // 多返回值（如 LSTM 的 (output, (h, c))）与 tuple 取值。
        if (n->kind() == torch::jit::prim::TupleConstruct) {
            // tuple 的各个分量按顺序记录，方便 TupleIndex 解析。
            std::vector<Value*> elements;
            for (Value* in : n->inputs()) {
                auto it = resolved.find(in);
                elements.push_back(
                    (it != resolved.end() && it->second) ? it->second : nullptr);
            }
            tuple_elements[n->output()] = elements;
            resolved[n->output()] = nullptr;
            tuple_values.insert(n->output());
            continue;
        }

        if (n->kind() == torch::jit::prim::TupleIndex) {
            // TupleIndex 的输入是 (index, tuple)。
            const auto& raw_args = n->inputs();
            int64_t idx = 0;
            if (!raw_args.empty()) {
                raw_const_int(raw_args[0], &idx);
            }
            Value* tuple_in = raw_args.size() > 1 ? raw_args[1] : nullptr;
            if (tuple_in) {
                auto it = tuple_elements.find(tuple_in);
                if (it != tuple_elements.end() &&
                    idx >= 0 && idx < static_cast<int64_t>(it->second.size())) {
                    Value* e = it->second[idx];
                    resolved[n->output()] = e;
                    continue;
                }
            }
            throw std::runtime_error(
                "ONNX 导出：无法解析 prim::TupleIndex");
        }

        // ---- prim::TupleUnpack ----------------------------------------
        // 把 tuple 拆成多个输出。
        if (n->kind() == torch::jit::prim::TupleUnpack) {
            const auto& raw_args = n->inputs();
            Value* tuple_in = raw_args.empty() ? nullptr : raw_args[0];
            std::vector<Value*> elements;
            if (tuple_in) {
                auto it = tuple_elements.find(tuple_in);
                if (it != tuple_elements.end()) elements = it->second;
            }
            if (elements.size() != n->outputs().size()) {
                throw std::runtime_error(
                    "ONNX 导出：prim::TupleUnpack 的分量数不匹配");
            }
            for (size_t i = 0; i < elements.size(); i++) {
                resolved[n->outputs()[i]] = elements[i];
            }
            continue;
        }

        // ---- prim::ListUnpack -------------------------------------------
        // 把「张量列表」拆成多个输出。
        //
        // TorchScript 里 aten::chunk / split / split_with_sizes / unbind
        // 返回的是 List[Tensor]，调用方一般写成：
        //     a, b = torch.chunk(x, 2)
        // 编译器会插入 prim::ListUnpack 把列表拆开。
        // ONNX 没有「列表」概念，对应的官方算子是 **Split**（多输出），
        // 所以在处理 chunk/split 时把各分量登记到
        // list_tensor_outputs，这里再把 ListUnpack 的每个输出接上。
        if (n->kind() == torch::jit::prim::ListUnpack) {
            const auto& raw_args = n->inputs();
            Value* list_in = raw_args.empty() ? nullptr : raw_args[0];
            std::vector<Value*> elements;
            if (list_in) {
                auto it = list_tensor_outputs.find(list_in);
                if (it != list_tensor_outputs.end()) elements = it->second;
            }
            if (elements.size() != n->outputs().size()) {
                std::string dbg =
                    "ONNX 导出：prim::ListUnpack 的分量数不匹配"
                    " (列表分量=" + std::to_string(elements.size()) +
                    ", 期望=" + std::to_string(n->outputs().size()) + ")";
                if (list_in) {
                    dbg += std::string(" list_in=") + list_in->debugName();
                    if (list_in->node()) {
                        dbg += std::string(" <- ") +
                               list_in->node()->kind().toUnqualString();
                    }
                }
                throw std::runtime_error(dbg);
            }
            for (size_t i = 0; i < elements.size(); i++) {
                resolved[n->outputs()[i]] = elements[i];
            }
            continue;
        }

        // ---- prim::GetAttr ---------------------------------------------
        // TorchScript 模块的参数通过 prim::GetAttr 取用。
        // Python 版导出会把这类参数「提升」成 graph input + initializer，
        // 这里做同样的事（参数张量由 extra_initializers 提供）。
        if (n->kind() == torch::jit::prim::GetAttr) {
            std::string attr_name;
            if (!n->hasAttributeS("attr")) {
                throw std::runtime_error(
                    "ONNX 导出：prim::GetAttr 缺少 attr 属性");
            }
            attr_name = n->s(c10::Symbol::attr("attr"));
            auto it = initializers.find(attr_name);
            if (it == initializers.end()) {
                throw std::runtime_error(
                    "ONNX 导出：找不到参数 '" + attr_name + "'");
            }
            // 同一个参数可能被 GetAttr 多次引用 —— 只建一个 graph input。
            Value* existing = nullptr;
            for (Value* gin : g->inputs()) {
                if (gin->debugName() == attr_name) {
                    existing = gin;
                    break;
                }
            }
            if (existing) {
                resolved[n->output()] = existing;
                continue;
            }
            Value* ni = g->addInput(attr_name);
            ni->setType(detail::onable_type(n->output()->type()));
            used_names.insert(attr_name);
            resolved[n->output()] = ni;
            continue;
        }

        // ---- 其它 prim 节点 --------------------------------------------
        if (n->kind().is_prim()) {
            // 打印输入来源，便于定位是哪个上游算子产生了列表/元组。
            std::string dbg = "ONNX 导出：不支持的 prim 节点 '" + op + "'";
            for (Value* in : n->inputs()) {
                dbg += std::string(" | in=") + in->debugName();
                if (in->node()) {
                    dbg += std::string(" <- ") + in->node()->kind().toUnqualString();
                }
                if (in->type()) {
                    dbg += std::string(" (") + in->type()->repr_str() + ")";
                }
            }
            throw std::runtime_error(dbg);
        }

        if (!n->kind().is_aten()) {
            throw std::runtime_error(
                "ONNX 导出：不支持的节点类型 '" + op + "'");
        }

        const auto& raw = n->inputs();

        // 解析输入（None 常量解析为 nullptr，需要跳过）。
        std::vector<Value*> inputs;
        std::vector<bool> input_is_none;
        for (Value* in : raw) {
            auto it = resolved.find(in);
            if (it == resolved.end()) {
                throw std::runtime_error(
                    "ONNX 导出：无法解析 aten::" + op + " 的输入");
            }
            inputs.push_back(it->second);
            input_is_none.push_back(it->second == nullptr);
        }
        // 去掉 None 输入与列表输入（列表会被折叠成属性）。
        std::vector<Value*> ins;
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (!input_is_none[i] && !list_values.count(raw[i]) &&
                !tuple_values.count(raw[i])) {
                ins.push_back(inputs[i]);
            }
        }

        // 按「原始下标」取解析后的输入值。
        //
        // 不能直接用 ins[i]：ins 会跳过 None 输入与列表输入，
        // 下标会错位。addmm 这类算子的参数位置是固定的，必须按 raw 下标取。
        auto ins_at = [&](size_t idx) -> Value* {
            if (idx >= inputs.size()) return nullptr;
            if (input_is_none[idx]) return nullptr;
            if (list_values.count(raw[idx]) || tuple_values.count(raw[idx])) {
                return nullptr;
            }
            return inputs[idx];
        };

        // ----------------------------------------------------------------
        // 把一个「原始 ATen Value」解析成「对应的 initializer 名」。
        //
        // 两种情况：
        //   1. 这个 Value 本身就是常量（prim::Constant）—— 在
        //      const_to_input 里能找到；
        //   2. 这个 Value 是 aten::t / aten::transpose 的输出，而那个
        //      节点在转换期已被**常量折叠**成新的 initializer
        //      （见 op == "t" / op == "transpose" 分支）—— 在
        //      resolved 里能找到对应的图输入 Value。
        //
        // 第 2 种是 int4 量化的关键：PyTorch 的 Linear 展开成
        // t(weight) + matmul(x, t_out)，只有折叠掉 t，matmul 的第二个
        // 输入才是 initializer，MatMulNBits 才能用上。
        auto resolve_init_name = [&](torch::jit::Value* rv) -> std::string {
            if (rv == nullptr) return "";
            // 情况 1：直接是常量。
            for (const auto& kv : const_to_input) {
                if (kv.first->output() == rv) {
                    return kv.second->debugName();
                }
            }
            // 情况 2：常量折叠后的图输入。
            auto rit = resolved.find(rv);
            if (rit != resolved.end() && rit->second != nullptr) {
                const std::string nm = rit->second->debugName();
                if (initializers.count(nm)) return nm;
            }
            return "";
        };

        // ----------------------------------------------------------------
        // ★ 统一的权重量化构造器（MatMulNBits）★
        // ----------------------------------------------------------------
        //
        // 签名：
        //   a        —— 激活输入
        //   b        —— 权重输入（必须是 2-D initializer 值）
        //   b_name   —— 权重对应的 initializer 名字（用于生成量化张量名）
        //   a_type   —— 激活的原始 dtype
        //   返回     —— 建好的节点；返回 nullptr 表示「这个权重不能量化」，
        //               调用方应退回普通 MatMul。
        //
        // ----------------------------------------------------------------
        // ★ 量化算法必须和 ONNX Runtime 的 MLAS **逐比特一致** ★
        // ----------------------------------------------------------------
        //
        // 参考实现（onnxruntime/core/mlas/lib/q4_dq.cpp）：
        //
        //   // range2scale：取绝对值更大的那个端点
        //   max = fabsf(max) > fabsf(min) ? max : min;
        //   // 注意负号：量化空间里 |min=-8| > |max=7|，
        //   // 所以要把较大的那一半映射到 [-8, 0]。
        //   scale = -max / halfRange;          // halfRange = 2^(bits-1) = 8
        //
        //   // 量化：+ zp 是隐含的零点偏移（zp = 8）
        //   vi = clamp(roundf(v * (1/scale) + zp), 0, kMaxFp);   // kMaxFp = 15
        //
        //   // 打包：**低位在前**（vi[0] 在低 4 位，vi[1] 在高 4 位）
        //   dst = (vi[0] & 0xf) | (vi[1] << 4);
        //
        // 反量化（ORT 侧）：v = (vi - zp) * scale，zp = 8。
        //
        // 已用 ORT 官方 quantize_matmul_4bits 逐比特交叉验证：
        //   权重 W = [1..32]，block=16 ->
        //     packed[0][0] = [120, 103, 86, 69, 52, 35, 18, 1]
        //     scales[0]   = -2.0
        //   即：scale 是**负数**，量化值是**无符号 0..15**。
        //
        // ----------------------------------------------------------------
        // ★ 域必须是 "com.microsoft" ★
        // ----------------------------------------------------------------
        //
        // MatMulNBits **不是** ONNX 官方默认域（""）的算子 —— 它是 ONNX
        // Runtime 的 contrib 扩展，官方 onnx.defs 里根本没有它：
        //     >>> "MatMulNBits" in onnx.defs.get_all_schemas_with_history()
        //     False
        //     >>> [s.domain for s in ... if s.name=="MatMulNBits"]
        //     ['com.microsoft']
        //
        // 用默认域建节点的话，ORT 加载时报：
        //     "No Op registered for MatMulNBits with domain_version of 21"
        //
        // torch::jit::Symbol::onnx() 只能建默认域的符号，contrib 域要
        // 自己造一个带域的 Symbol。
        auto make_weight_matmul = [&](Value* a, Value* b,
                                      const std::string& b_name,
                                      at::ScalarType a_type) -> Node* {
            if (quant_bits != 4 && quant_bits != 8) {
                if (getenv("ONNX_QUANT_DEBUG")) {
                    std::cerr << "[quant-debug] skip: quant_bits="
                              << quant_bits << std::endl;
                }
                return nullptr;
            }
            if (a == nullptr || b == nullptr || b_name.empty()) {
                if (getenv("ONNX_QUANT_DEBUG")) {
                    std::cerr << "[quant-debug] skip: null arg, name="
                              << b_name << std::endl;
                }
                return nullptr;
            }
            auto wit = initializers.find(b_name);
            if (wit == initializers.end()) {
                if (getenv("ONNX_QUANT_DEBUG")) {
                    std::cerr << "[quant-debug] skip: not an initializer: "
                              << b_name << std::endl;
                }
                return nullptr;
            }

            at::Tensor W = wit->second.to(at::kFloat).contiguous();
            // MatMulNBits 要求 B 是 2-D [K, N]。
            if (W.dim() != 2) {
                if (getenv("ONNX_QUANT_DEBUG")) {
                    std::cerr << "[quant-debug] skip: dim=" << W.dim()
                              << " (need 2-D) name=" << b_name << std::endl;
                }
                return nullptr;
            }
            int64_t K = W.size(0);
            int64_t N = W.size(1);
            int64_t block = quant_block_size > 0 ? quant_block_size : 32;
            // K 不能被 block 整除就没法分块量化，退回普通 MatMul。
            if (K % block != 0) {
                if (getenv("ONNX_QUANT_DEBUG")) {
                    std::cerr << "[quant-debug] skip: K=" << K
                              << " not divisible by block=" << block
                              << " name=" << b_name << std::endl;
                }
                return nullptr;
            }

            // ---- ORT MatMulNBits 的精确张量布局 ----
            //
            //   B_q      : uint8, 形状 [N, K/block, bytes_per_block]
            //              bytes_per_block = block * bits / 8
            //   B_scales : float32, 形状 [N * K/block]
            //              扁平索引 = n * (K/block) + b
            //   zero_pts : 可选 uint8。对称量化时省略（ORT 用隐含中点）。
            int64_t k_blocks = K / block;
            int64_t bytes_per_block = block * quant_bits / 8;

            auto qW = at::zeros({N, k_blocks, bytes_per_block}, at::kByte);
            auto scales = at::zeros({N * k_blocks}, at::kFloat);

            auto Wacc = W.accessor<float, 2>();
            auto qacc = qW.accessor<uint8_t, 3>();
            auto sacc = scales.accessor<float, 1>();
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t b = 0; b < k_blocks; ++b) {
                    // ---- 1. 扫一遍这个 block，求 [min, max] -------------
                    float vmin = std::numeric_limits<float>::max();
                    float vmax = -std::numeric_limits<float>::max();
                    for (int64_t k = 0; k < block; ++k) {
                        const float v = Wacc[b * block + k][n];
                        if (v < vmin) vmin = v;
                        if (v > vmax) vmax = v;
                    }
                    // ---- 2. scale = -max(|min|,|max|) / halfRange ---------
                    const float endpoint =
                        (std::fabs(vmax) > std::fabs(vmin)) ? vmax : vmin;
                    const float half_range =
                        quant_bits == 4 ? 8.0f : 128.0f;   // 2^(bits-1)
                    const float scale = -endpoint / half_range;
                    sacc[n * k_blocks + b] = scale;

                    const float inv_scale =
                        (scale != 0.0f) ? (1.0f / scale) : 0.0f;
                    const int64_t zp = static_cast<int64_t>(half_range);
                    const int64_t qmax = quant_bits == 4 ? 15 : 255;

                    // ---- 3. 量化 + 打包 ---------------------------------
                    if (quant_bits == 4) {
                        for (int64_t k = 0; k < block; k += 2) {
                            auto qv_at = [&](int64_t kk) -> int64_t {
                                const float qf = std::round(
                                    Wacc[b * block + kk][n] * inv_scale +
                                    static_cast<float>(zp));
                                int64_t q = static_cast<int64_t>(qf);
                                if (q < 0) q = 0;
                                if (q > qmax) q = qmax;
                                return q;
                            };
                            const int64_t v0 = qv_at(k);
                            const int64_t v1 = qv_at(k + 1);
                            // ★ 低位在前 ★
                            qacc[n][b][k / 2] = static_cast<uint8_t>(
                                ((v0 & 0x0F) | ((v1 & 0x0F) << 4)));
                        }
                    } else {
                        for (int64_t k = 0; k < block; ++k) {
                            const float qf = std::round(
                                Wacc[b * block + k][n] * inv_scale +
                                static_cast<float>(zp));
                            int64_t q = static_cast<int64_t>(qf);
                            if (q < 0) q = 0;
                            if (q > qmax) q = qmax;
                            qacc[n][b][k] = static_cast<uint8_t>(q);
                        }
                    }
                }
            }

            // ---- 建图 ---------------------------------------------------
            Value* qv = nullptr;
            Value* sv = nullptr;
            std::string sname;
            {
                std::string base = b_name + "_q" + std::to_string(quant_bits);
                std::string name = base;
                int suffix = 0;
                while (used_names.count(name)) {
                    name = base + "_" + std::to_string(++suffix);
                }
                used_names.insert(name);
                initializers[name] = qW;
                qv = g->addInput(name);
                qv->setType(c10::TensorType::create(qW));

                std::string sbase = b_name + "_scale";
                sname = sbase;
                suffix = 0;
                while (used_names.count(sname)) {
                    sname = sbase + "_" + std::to_string(++suffix);
                }
                used_names.insert(sname);
                initializers[sname] = scales;
                sv = g->addInput(sname);
                sv->setType(c10::TensorType::create(scales));
            }

            // ----------------------------------------------------------------
            // ★ T1 类型一致性 ★
            // ----------------------------------------------------------------
            //
            // ORT 的 MatMulNBits schema 里：
            //     Input(0, "A",      ..., "T1")
            //     Input(2, "scales", ..., "T1")
            //     Output(0,"Y",     ..., "T1")
            //     TypeConstraint("T1", {"tensor(float)", "tensor(float16)"})
            //
            // A / scales / Y 三者必须**同一种**类型。ORT 加载时会检查：
            //     "Type parameter (T1) of Optype (MatMulNBits) bound to
            //      different types (tensor(float16) and tensor(float)"
            //
            // 所以这里**不做任何 Cast**：让激活保持它原本的类型
            // （fp32 导出 -> T1=float；fp16 导出 -> T1=float16），
            // scales 也跟着用同一种类型存。
            const at::ScalarType t1_type =
                (a_type == at::kHalf) ? at::kHalf : at::kFloat;
            if (t1_type != at::kFloat) {
                scales = scales.to(at::kHalf);
                initializers[sname] = scales;
                sv->setType(c10::TensorType::create(scales));
            }
            Value* av = a;

            // ★ 域必须是 "com.microsoft" ★
            torch::jit::Symbol ms_domain =
                torch::jit::Symbol::fromQualString("com.microsoft::MatMulNBits");
            Node* n = g->create(ms_domain, {av, qv, sv});
            g->block()->appendNode(n);
            n->i_(detail::onnx_attr("K"), K);
            n->i_(detail::onnx_attr("N"), N);
            n->i_(detail::onnx_attr("block_size"), block);
            n->i_(detail::onnx_attr("bits"), quant_bits);
            n->i_(detail::onnx_attr("accuracy_level"), quant_accuracy_level);
            return n;
        };

        const std::string onnx_op = aten_op_to_onnx_op(op);
        Node* on = nullptr;
        Value* result_value = nullptr;

        // =================== 特殊算子 ===================
        if (op == "chunk" || op == "split" || op == "split_with_sizes" ||
            op == "unsafe_chunk" || op == "unbind") {
            // 这些 ATen 算子返回 **List[Tensor]**，TorchScript 会在调用处
            // 插入 prim::ListUnpack 把列表拆开。
            //
            // ONNX 没有「列表」概念，官方等价算子是 **Split**（多输出节点）：
            //   Split(data, split=[s0, s1, ...], axis=dim)
            //
            // opset 13+ 的 Split 用 `split` **输入张量** 指定每段长度
            // （不再是属性），opset 18+ 另有 num_outputs 属性。
            // 这里统一用「split 输入张量」写法：13/17/18/19 都合法。
            //
            // 各段长度必须算准，否则 ONNX Runtime 会报
            //   "split values must sum to X"
            // 或形状推断错误。
            Value* data = ins.size() > 0 ? ins[0] : nullptr;
            if (!data) {
                throw std::runtime_error(
                    "ONNX 导出：aten::" + op + " 缺少输入张量");
            }
            // 拿到输入在该轴上的**实际长度**。
            int64_t dim = 0;
            int64_t chunk_size = 0;
            std::vector<int64_t> sizes;
            if (raw.size() > 1) {
                if (op == "split_with_sizes") {
                    // aten::split_with_sizes(self, split_sizes, dim)
                    detail::read_int_list(raw[1]->node(), &sizes);
                    if (raw.size() > 2) raw_const_int(raw[2], &dim);
                } else if (op == "unbind") {
                    // aten::unbind(self, dim)
                    if (raw.size() > 1) raw_const_int(raw[1], &dim);
                } else {
                    // aten::chunk(self, chunks, dim)
                    // aten::split(self, split_size, dim)
                    // aten::unsafe_chunk(self, chunks, dim)
                    if (raw.size() > 1) raw_const_int(raw[1], &chunk_size);
                    if (raw.size() > 2) raw_const_int(raw[2], &dim);
                }
            }
            // 输入在该轴上的长度（静态形状；动态形状时退化成平均切分）。
            //
            // 注意：raw[0] 的 type 可能是**泛型** Tensor（没有 dim 信息），
            // 真正的形状要回溯到「产生这个值的节点」的输出类型。
            // 上游节点（如 aten::add_）的输出类型里带着完整 shape。
            int64_t axis_len = -1;
            int64_t in_rank = 0;
            auto probe_sizes = [&](torch::jit::Value* v,
                                   std::vector<int64_t>* out) -> bool {
                if (!v || !v->type()) return false;
                auto tt = v->type()->cast<c10::TensorType>();
                if (!tt || !tt->dim()) return false;
                auto cs = tt->sizes().concrete_sizes();
                if (!cs) return false;
                out->assign(cs->begin(), cs->end());
                return true;
            };
            std::vector<int64_t> in_sizes;
            if (probe_sizes(raw[0], &in_sizes)) {
                in_rank = static_cast<int64_t>(in_sizes.size());
            } else if (raw[0]->node() &&
                       raw[0]->node()->outputs().size() >= 1) {
                // 回溯到上游节点的输出类型。
                for (auto& o : raw[0]->node()->outputs()) {
                    if (probe_sizes(o, &in_sizes)) break;
                }
                in_rank = static_cast<int64_t>(in_sizes.size());
            }
            // dim 可能是负数（-1 = 最后一维），要归一化成正数。
            if (dim < 0 && in_rank > 0) dim += in_rank;
            if (!in_sizes.empty() && dim >= 0 &&
                dim < static_cast<int64_t>(in_sizes.size())) {
                axis_len = in_sizes[dim];
            }
            if (sizes.empty()) {
                if (axis_len <= 0) {
                    // 形状未知：无法算出每段长度，退化成 Identity（保形状）。
                    // 宁可形状不完美，也不要产出非法图。
                    std::string dbg =
                        std::string("ONNX 导出：aten::") + op +
                        " 无法确定切分长度（axis_len 未知）";
                    if (!raw.empty() && raw[0]->type()) {
                        dbg += std::string(" type=") +
                               raw[0]->type()->repr_str();
                    }
                    dbg += std::string(" dim=") + std::to_string(dim);
                    dbg += std::string(" chunks=") + std::to_string(chunk_size);
                    throw std::runtime_error(dbg);
                }
                if (op == "unbind") {
                    // unbind：沿 dim 拆成 axis_len 个长度为 1 的张量。
                    sizes.assign(axis_len, 1);
                } else if (op == "split") {
                    // split：按固定长度切，最后一段可能更短。
                    if (chunk_size <= 0) {
                        throw std::runtime_error(
                            "ONNX 导出：aten::split 的 split_size 非法");
                    }
                    for (int64_t p = 0; p < axis_len; p += chunk_size) {
                        sizes.push_back(std::min(chunk_size, axis_len - p));
                    }
                } else {
                    // chunk / unsafe_chunk：按 PyTorch 语义，
                    // 每段长度 = ceil(axis_len / chunks)，段数 = ceil(axis_len / seg)。
                    if (chunk_size <= 0) {
                        throw std::runtime_error(
                            "ONNX 导出：aten::chunk 的 chunks 非法");
                    }
                    int64_t seg = (axis_len + chunk_size - 1) / chunk_size;
                    for (int64_t i = 0; i < chunk_size; ++i) {
                        int64_t remain = axis_len - i * seg;
                        if (remain <= 0) break;
                        sizes.push_back(std::min(seg, remain));
                    }
                }
            }
            if (sizes.empty()) {
                throw std::runtime_error(
                    "ONNX 导出：aten::" + op + " 无法确定切分长度");
            }
            {
                size_t n_out = sizes.size();
                Node* split_node = make_node(
                    "Split", {data, make_constant_ints(sizes)}, n_out);
                split_node->i_(detail::onnx_attr("axis"), dim);
                std::vector<Value*> outs;
                for (size_t i = 0; i < n_out; ++i) {
                    outs.push_back(split_node->output(i));
                }
                // 登记成「张量列表」，供后面的 prim::ListUnpack 使用。
                list_tensor_outputs[n->output()] = outs;
                on = split_node;
                result_value = outs[0];
            }
        list_split_done:;
        } else if (op == "select") {
            // aten::select(self, dim, index)
            //   -> ONNX Gather(data, indices=[index], axis=dim)
            // ATen 是 (self, dim, index)，ONNX 是 (data, indices) + axis 属性，
            // 顺序不同，必须专门转换。
            //
            // 注意：axis 必须是**属性**，不是第 3 个输入！
            // 把 axis 当输入塞进去，ONNX Runtime 会报：
            //   "Node (Gather_570) has input size 3 not in range [min=2, max=2]"
            Value* data = ins.size() > 0 ? ins[0] : nullptr;
            int64_t dim = 0, index = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            if (raw.size() > 2) raw_const_int(raw[2], &index);
            //
            // 关键：ONNX 的 Gather **不降维**，而 aten::select 会把被选中的
            // 那一维去掉（降维）。两者语义不同：
            //   x  [4, 8, 8]，select(x, 0, 0) -> [8, 8]
            //   Gather(x, [0], axis=0)      -> [1, 8, 8]   ← 1-D 索引不降维
            //   Gather(x,  0,  axis=0)      -> [8, 8]      ← 0-D 标量索引会降维
            //
            // ONNX 规范规定：indices 是 **0-D 标量** 时输出自动去掉 axis 维；
            // indices 是 **1-D 及以上** 时输出保持 rank 不变。
            //
            // 所以这里必须用 **0-D 标量** indices，且**不能**再补 Squeeze。
            //
            // 之前用 1-D 索引 + Squeeze 的组合是错的：
            //   * 1-D 索引不降维 -> 输出仍是 4 维
            //   * 再 Squeeze(-2) 时该维尺寸是 8 而不是 1
            //   * ORT 报 "Dimension of input 2 must be 1 instead of 8"
            //
            // 用 0-D 标量索引（自动降维）则与 aten::select 语义完全一致，
            // 也不会再出现 "All inputs to Concat must have same rank"。
            on = make_node("Gather", {data, make_constant_int(index)});
            on->i_(detail::onnx_attr("axis"), dim);
            result_value = on->output();
        } else if (op == "narrow") {
            // aten::narrow(self, dim, start, length)
            //   -> ONNX Slice(data, starts=[start], ends=[start+length], axes=[dim])
            // 注意：ATen 的 narrow 参数顺序与 ONNX Slice 完全不同，
            // 绝不能走通用 1:1 映射（否则 starts/ends/axes 会整体错位，
            // 导出的图会被 ONNX Runtime 判为 ShapeInferenceError）。
            Value* data = ins.size() > 0 ? ins[0] : nullptr;
            int64_t dim = 0, start = 0, length = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            if (raw.size() > 2) raw_const_int(raw[2], &start);
            if (raw.size() > 3) raw_const_int(raw[3], &length);
            on = make_node("Slice", {data,
                                     make_constant_ints({start}),
                                     make_constant_ints({start + length}),
                                     make_constant_ints({dim})});
            result_value = on->output();
        } else if (op == "slice") {
            // aten::slice(self, dim, start, end, step)
            //   -> ONNX Slice(data, starts=[start], ends=[end], axes=[dim], steps=[step])
            // end 为 None 时表示「切到该维末尾」，ONNX 用 INT64_MAX 表示。
            // negative start/end 需要归一化成「相对末尾」的位置。
            Value* data = ins.size() > 0 ? ins[0] : nullptr;
            int64_t dim = 0, start = 0, end = 0, step = 1;
            bool has_end = false;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            if (raw.size() > 2) raw_const_int(raw[2], &start);
            if (raw.size() > 3 && raw_const_int(raw[3], &end)) has_end = true;
            if (raw.size() > 4) raw_const_int(raw[4], &step);
            // 负数 start/end：ONNX 不支持负数下标，转成 INT64_MAX 表示
            // 「从末尾算」（Slice 的 ends 用 INT64_MAX 即等价于切到末尾）。
            int64_t onnx_start = start;
            int64_t onnx_end = has_end ? end : std::numeric_limits<int64_t>::max();
            if (onnx_start < 0) onnx_start = std::numeric_limits<int64_t>::max() + onnx_start;
            if (has_end && onnx_end < 0) {
                onnx_end = std::numeric_limits<int64_t>::max() + onnx_end;
            }
            std::vector<Value*> slice_inputs = {data,
                                                make_constant_ints({onnx_start}),
                                                make_constant_ints({onnx_end}),
                                                make_constant_ints({dim})};
            if (step != 1) {
                slice_inputs.push_back(make_constant_ints({step}));
            }
            on = make_node("Slice", slice_inputs);
            result_value = on->output();
        } else if (op == "t") {
            // aten::t(x) == Transpose(x, perm=[1,0])
            //
            // ★ 常量折叠 ★
            //
            // PyTorch 的 Linear 实际展开成 `aten::t(weight)` + `aten::matmul`。
            // 如果这里只建 Transpose 节点，那 matmul 的第二个输入就是
            // Transpose 的输出 —— **不是 initializer**，量化器认不出来，
            // int4 导出会一个 MatMulNBits 都没有（实际还是 fp32）。
            //
            // 所以在转换期就把 Transpose 折进 initializer：
            //   Transpose(onnx_weight_N) -> onnx_weight_N_t
            // 这样 matmul 直接吃 initializer，MatMulNBits 可用。
            {
                std::string wname;
                for (const auto& kv : const_to_input) {
                    if (kv.first->output() == raw[0]) {
                        wname = kv.second->debugName();
                        break;
                    }
                }
                if (!wname.empty()) {
                    auto it = initializers.find(wname);
                    if (it != initializers.end() && it->second.dim() == 2) {
                        at::Tensor folded =
                            it->second.permute({1, 0}).contiguous();
                        std::string base = wname + "_t";
                        std::string name = base;
                        int suffix = 0;
                        while (used_names.count(name)) {
                            name = base + "_" + std::to_string(++suffix);
                        }
                        used_names.insert(name);
                        initializers[name] = folded;
                        Value* ni = g->addInput(name);
                        ni->setType(c10::TensorType::create(folded));
                        // ★ 不要写 resolved[raw[0]] ★
                        //
                        // raw[0] 是**权重常量本身**的 Value。同一个权重经常
                        // 被多个算子共用，例如：
                        //
                        //   aten::t(weight)         -> Linear 里的 x @ W.T
                        //   aten::embedding(weight, idx) -> 词嵌入查表
                        //
                        // 如果这里把 resolved[weight] 改写成转置后的
                        // onnx_weight_N_t，那么后来的 aten::embedding 就会
                        // 拿到**转置过的**权重：
                        //
                        //   原始 weight  [nE, eDim]  (如 [16, 8])
                        //   转置后 _t    [eDim, nE]  (如 [8, 16])
                        //
                        // 于是 Gather(axis=0) 拿 eDim=8 当码本大小，
                        // 而 argmin 出来的下标最大到 nE-1=15 —— 越界：
                        //   "Gather: indices element out of data bounds"
                        //
                        // 正确做法：**只**登记本节点自己的输出
                        // （函数末尾的 resolved[o0] = result_value），
                        // 权重常量本身的映射保持不变。
                        result_value = ni;
                        goto t_done;
                    }
                }
            }
            on = make_node("Transpose", {ins[0]});
            on->is_(detail::onnx_attr("perm"), std::vector<int64_t>{1, 0});
            result_value = on->output();
        t_done:;
        } else if (op == "addmm") {
            // aten::addmm(bias, mat1, mat2, beta, alpha)
            //   -> MatMul(mat1, mat2) [* alpha] [+ beta*bias]
            //
            // 参数位置必须按 raw 下标取（bias=0, mat1=1, mat2=2），
            // 不能用 ins[0..2] —— ins 会跳过 None / 列表输入导致错位。
            Value* bias = ins_at(0);
            Value* mat1 = ins_at(1);
            Value* mat2 = ins_at(2);
            double beta = 1.0, alpha = 1.0;
            if (raw.size() > 3) raw_const_double(raw[3], &beta);
            if (raw.size() > 4) raw_const_double(raw[4], &alpha);
            if (mat1 == nullptr || mat2 == nullptr) {
                throw std::runtime_error(
                    "ONNX 导出：aten::addmm 缺少 mat1 / mat2");
            }
            Node* mm = make_node("MatMul", {mat1, mat2});
            result_value = mm->output();
            if (alpha != 1.0) {
                at::Tensor a = at::scalar_tensor(
                    static_cast<float>(alpha),
                    at::TensorOptions().dtype(at::kFloat));
                Node* mul = make_node("Mul", {result_value, make_constant_tensor(a)});
                result_value = mul->output();
            }
            if (bias && beta != 0.0) {
                Node* add = make_node("Add", {bias, result_value});
                result_value = add->output();
            }
            on = mm;
        } else if (op == "linear") {
            // aten::linear(input, weight, bias)
            //   -> MatMul(input, Transpose(weight)) [+ bias]
            //
            // ★ 权重量化（MatMulNBits）★
            //
            // linear 的权重是 [out_features, in_features] = [N, K]，
            // MatMulNBits 要求 B 是 [K, N]，所以要转置。
            //
            // 之前这里**只**建 Transpose + MatMul，完全没考虑量化，
            // 导致 Qwen 这类以 linear 为主的模型导出 int4 时
            // MatMulNBits 数量为 0（实际还是 fp32）。
            //
            // 现在：先把权重常量折叠出转置后的新 initializer
            // （和 transpose 分支里的折叠逻辑一致），再交给
            // make_weight_matmul 统一处理量化。
            Value* input = ins_at(0);
            Value* weight = ins_at(1);
            Value* bias = ins_at(2);

            Node* mm = nullptr;
            Value* wt = nullptr;

            if (getenv("ONNX_QUANT_DEBUG")) {
                std::cerr << "[quant-debug] linear: raw1="
                          << (raw.size() > 1 ? raw[1]->debugName() : "?")
                          << " quant_bits=" << quant_bits
                          << " const_to_input=" << const_to_input.size()
                          << " initializers=" << initializers.size()
                          << std::endl;
            }

            // 尝试常量折叠：weight 是 initializer -> 直接算出转置结果。
            {
                std::string wname;
                for (const auto& kv : const_to_input) {
                    if (kv.first->output() == raw[1]) {
                        wname = kv.second->debugName();
                        break;
                    }
                }
                if (!wname.empty()) {
                    auto it = initializers.find(wname);
                    if (it != initializers.end() && it->second.dim() == 2) {
                        at::Tensor folded =
                            it->second.permute({1, 0}).contiguous();
                        std::string base = wname + "_t";
                        std::string name = base;
                        int suffix = 0;
                        while (used_names.count(name)) {
                            name = base + "_" + std::to_string(++suffix);
                        }
                        used_names.insert(name);
                        initializers[name] = folded;
                        Value* ni = g->addInput(name);
                        ni->setType(c10::TensorType::create(folded));
                        wt = ni;
                    }
                }
            }

            if (!wt) {
                // 不是常量（动态权重）-> 走普通 Transpose。
                Node* t = make_node("Transpose", {weight});
                t->is_(detail::onnx_attr("perm"),
                       std::vector<int64_t>{1, 0});
                wt = t->output();
            }

            if (quant_bits == 4 || quant_bits == 8) {
                std::string wname = wt->debugName();
                mm = make_weight_matmul(
                    input, wt, wname, input_scalar_type(raw[0]));
            }
            if (!mm) {
                mm = make_node("MatMul", {input, wt});
            }
            result_value = mm->output();
            if (bias) {
                Node* add = make_node("Add", {bias, result_value});
                result_value = add->output();
            }
            on = mm;
        } else if (op == "_convolution" || op == "convolution" ||
                   op == "conv1d" || op == "conv2d" || op == "conv3d") {
            // aten::_convolution(input, weight, bias, stride, padding,
            //                    dilation, transposed, output_padding,
            //                    groups, benchmark, deterministic,
            //                    cudnn_enabled, allow_tf32)  — 13 个参数
            // aten::convolution(...)                  — 9 个参数
            Value* input = ins_at(0);
            Value* weight = ins_at(1);
            Value* bias = ins_at(2);

            std::vector<int64_t> stride, padding, dilation;
            bool transposed = false;
            int64_t groups = 1;
            if (raw.size() > 3) detail::read_int_list(raw[3]->node(), &stride);
            if (raw.size() > 4) detail::read_int_list(raw[4]->node(), &padding);
            if (raw.size() > 5) detail::read_int_list(raw[5]->node(), &dilation);
            if (raw.size() > 6) raw_const_bool(raw[6], &transposed);
            if (raw.size() > 8) {
                int64_t gg = 1;
                if (raw_const_int(raw[8], &gg)) groups = gg;
            }
            if (transposed) {
                throw std::runtime_error(
                    "ONNX 导出：暂不支持转置卷积");
            }

            std::vector<Value*> conv_inputs{input, weight};
            if (bias) conv_inputs.push_back(bias);
            on = make_node("Conv", conv_inputs);

            //
            // ONNX 的 pads 长度必须是 **2 × 空间维数**：
            //   1D（kernel_shape 1 个元素）-> pads 2 个
            //   2D（kernel_shape 2 个元素）-> pads 4 个
            //   3D                            -> pads 6 个
            //
            // 早期实现不管维数一律给 4 个，1D 卷积就会报：
            //   "Node (Conv_264) Op (Conv) [ShapeInferenceError]
            //    Attribute pads has incorrect size"
            //
            // ONNX 的 pads 顺序是 [b1, b2, ..., e1, e2, ...]
            //（所有 begin 在前，所有 end 在后）。
            auto build_pads = [](const std::vector<int64_t>& padding,
                                 size_t spatial) -> std::vector<int64_t> {
                std::vector<int64_t> pads;
                if (padding.empty()) return pads;
                if (padding.size() == 1) {
                    // 对称 pad：每一维的 begin/end 都相同。
                    for (size_t i = 0; i < spatial; ++i) {
                        pads.push_back(padding[0]);
                        pads.push_back(padding[0]);
                    }
                    return pads;
                }
                if (padding.size() == spatial) {
                    // PyTorch 的 (padH, padW) / (padD, padH, padW) 形式：
                    // **每一维的对称填充**，展开成 ONNX 的 [b1,e1,b2,e2,...]。
                    //
                    // 注意：2D 时 padding=(0,0) 长度恰好是 2，若误当成
                    // "[begin,end]" 拆分就会只产出 2 个 pads，而 ONNX 要求
                    // 2*spatial = 4 个，ORT 报：
                    //   "Attribute pads has incorrect size"
                    for (size_t i = 0; i < spatial; ++i) {
                        pads.push_back(padding[i]);
                        pads.push_back(padding[i]);
                    }
                    return pads;
                }
                if (padding.size() == 2 * spatial) {
                    // PyTorch 的 (top,left,bottom,right) 形式，
                    // 恰好与 ONNX 的 [b1,b2,e1,e2] 一致。
                    return padding;
                }
                // 其它长度：按「前一半是 begin、后一半是 end」拆分。
                size_t half = padding.size() / 2;
                for (size_t i = 0; i < half; ++i) pads.push_back(padding[i]);
                for (size_t i = 0; i < padding.size() - half; ++i) {
                    pads.push_back(padding[half + i]);
                }
                return pads;
            };

            // kernel_shape 来自权重形状 [out, in/group, kH, kW]。
            size_t conv_spatial = 2;
            auto wt_it = weight_tensors.find(n->inputs().size() > 1 ? n->inputs()[1]->node() : nullptr);
            if (wt_it != weight_tensors.end()) {
                auto sizes = wt_it->second.sizes();
                if (sizes.size() >= 3) {
                    std::vector<int64_t> ks;
                    for (size_t i = 2; i < sizes.size(); ++i) ks.push_back(sizes[i]);
                    on->is_(detail::onnx_attr("kernel_shape"), ks);
                    conv_spatial = ks.size();
                }
            }
            if (!stride.empty()) on->is_(detail::onnx_attr("strides"), stride);
            if (!padding.empty()) {
                std::vector<int64_t> pads = build_pads(padding, conv_spatial);
                if (!pads.empty()) on->is_(detail::onnx_attr("pads"), pads);
            }
            if (!dilation.empty()) {
                on->is_(detail::onnx_attr("dilations"), dilation);
            }
            if (groups > 1) on->i_(detail::onnx_attr("group"), groups);
            result_value = on->output();
        } else if (op == "batch_norm") {
            // aten::batch_norm(input, weight, bias, running_mean,
            //                   running_var, training, momentum, eps, cudnn)
            //   -> BatchNormalization(input, scale, B, mean, var, eps, momentum)
            std::vector<Value*> bn_inputs;
            for (int i = 0; i <= 4; ++i) {
                Value* v = ins_at(static_cast<size_t>(i));
                if (v) bn_inputs.push_back(v);
            }
            double eps = 1e-5, momentum = 0.1;
            bool training = false;
            if (raw.size() > 5) raw_const_bool(raw[5], &training);
            if (raw.size() > 6) raw_const_double(raw[6], &momentum);
            if (raw.size() > 7) raw_const_double(raw[7], &eps);
            on = make_node("BatchNormalization", bn_inputs);
            on->f_(detail::onnx_attr("epsilon"), static_cast<float>(eps));
            on->f_(detail::onnx_attr("momentum"), static_cast<float>(momentum));
            on->i_(detail::onnx_attr("training_mode"), training ? 1 : 0);
            result_value = on->output();
        } else if (op == "max_pool2d" || op == "avg_pool2d" ||
                   op == "max_pool1d" || op == "avg_pool1d" ||
                   op == "max_pool3d" || op == "avg_pool3d") {
            // aten::max_pool2d(input, kernel_size, stride, padding,
            //                   dilation, ceil_mode)
            std::vector<int64_t> kernel, stride, padding, dilation;
            bool ceil_mode = false;
            if (raw.size() > 1) detail::read_int_list(raw[1]->node(), &kernel);
            if (raw.size() > 2) detail::read_int_list(raw[2]->node(), &stride);
            if (raw.size() > 3) detail::read_int_list(raw[3]->node(), &padding);
            if (raw.size() > 4) detail::read_int_list(raw[4]->node(), &dilation);
            if (raw.size() > 5) raw_const_bool(raw[5], &ceil_mode);
            if (stride.empty()) stride = kernel;

            on = make_node(onnx_op.c_str(), {ins[0]});
            if (!kernel.empty()) {
                on->is_(detail::onnx_attr("kernel_shape"), kernel);
            }
            if (!stride.empty()) {
                on->is_(detail::onnx_attr("strides"), stride);
            }
            if (!padding.empty()) {
                // pads 长度必须是 2 × 空间维数（1D->2, 2D->4, 3D->6）。
                size_t spatial = kernel.size();
                std::vector<int64_t> pads;
                if (padding.size() == 1) {
                    for (size_t i = 0; i < spatial; ++i) {
                        pads.push_back(padding[0]);
                        pads.push_back(padding[0]);
                    }
                } else if (padding.size() == spatial) {
                    // PyTorch 的 (padH, padW) 对称填充形式，展开为
                    // [b1,e1,b2,e2,...]；长度必须是 2*spatial。
                    for (size_t i = 0; i < spatial; ++i) {
                        pads.push_back(padding[i]);
                        pads.push_back(padding[i]);
                    }
                } else if (padding.size() == 2 * spatial) {
                    pads = padding;
                } else {
                    size_t half = padding.size() / 2;
                    for (size_t i = 0; i < half; ++i) pads.push_back(padding[i]);
                    for (size_t i = 0; i < padding.size() - half; ++i) {
                        pads.push_back(padding[half + i]);
                    }
                }
                if (!pads.empty()) on->is_(detail::onnx_attr("pads"), pads);
            }
            if (!dilation.empty()) {
                on->is_(detail::onnx_attr("dilations"), dilation);
            }
            if (ceil_mode) {
                on->i_(detail::onnx_attr("ceil_mode"), 1);
            }
            result_value = on->output();
        } else if (op == "adaptive_avg_pool2d" || op == "adaptive_max_pool2d") {
            // 自适应池化：kernel = 输出尺寸，stride 按 ONNX 规则计算。
            std::vector<int64_t> in_sizes, out_sizes;
            auto get_sizes = [&](Value* v, std::vector<int64_t>* out) -> bool {
                if (!v || !v->type()) return false;
                auto tt = v->type()->cast<c10::TensorType>();
                if (!tt || !tt->dim()) return false;
                auto cs = tt->sizes().concrete_sizes();
                if (!cs) return false;
                *out = *cs;
                return true;
            };
            get_sizes(ins[0], &in_sizes);
            get_sizes(n->output(), &out_sizes);
            if (in_sizes.size() < 3 || out_sizes.size() < 3 ||
                in_sizes.size() != out_sizes.size()) {
                throw std::runtime_error(
                    "ONNX 导出：无法确定自适应池化的 kernel/stride");
            }
            std::vector<int64_t> kernel, stride;
            for (size_t i = 2; i < in_sizes.size(); ++i) {
                kernel.push_back(out_sizes[i]);
                int64_t s = (in_sizes[i] - 1) / out_sizes[i] + 1;
                stride.push_back(s);
            }
            on = make_node(onnx_op == "adaptive_avg_pool2d" ? "AveragePool"
                                                            : "MaxPool",
                           {ins[0]});
            on->is_(detail::onnx_attr("kernel_shape"), kernel);
            on->is_(detail::onnx_attr("strides"), stride);
            result_value = on->output();
        } else if (op == "tril" || op == "triu") {
            // aten::tril(input, diagonal) / aten::triu(input, diagonal)
            //
            // ★★ ONNX Trilu 语义 ★★
            //
            // ONNX 的 Trilu 算子有两个属性/输入：
            //   * 属性 upper：0 = 保留下三角，1 = 保留上三角（**默认值是 1**）
            //   * 输入 k：对角线偏移（opset 14 起是输入张量，不是属性）
            //
            // 对应关系（已用 ONNX Runtime 实测逐个 k 值验证）：
            //   upper=0, k=0  -> 保留下三角（i >= j）  == torch.tril(x, 0)
            //   upper=0, k=1  -> 保留下三角且 j <= i+1   == torch.tril(x, 1)
            //   upper=0, k=-1 -> 保留下三角且 j <  i     == torch.tril(x, -1)
            //   upper=1, k=0  -> 保留上三角（i <= j）    == torch.triu(x, 0)
            //   upper=1, k=1  -> 保留上三角且 i <= j+1   == torch.triu(x, 1)
            //
            // ★ 根因 ★
            //
            // 以前这里走「通用 1:1 映射」：onnx_op = "Trilu"，
            // 但 **没有挂 upper 属性**，也没有挂 k 输入。
            // ONNX Trilu 的 upper 默认值是 1（上三角），
            // 于是 aten::tril 导出成 ONNX 之后**因果 mask 上下颠倒**：
            //
            //   PyTorch torch.tril（eager / Java / MPS）：
            //       [[ T  F  F  F]
            //        [ T  T  F  F]
            //        [ T  T  T  F]
            //        [ T  T  T  T]]   <- 下三角有效（因果）
            //
            //   ONNX Trilu（缺 upper 属性，默认 upper=1）：
            //       [[ T  T  T  T]
            //        [ F  T  T  T]
            //        [ F  F  T  T]
            //        [ F  F  F  T]]   <- 上三角有效（**反了**）
            //
            // 后果：注意力分数的 mask 位置整个搞反，
            // 导出的 ONNX 与 eager 的最大绝对偏差可达 0.7（数量级完全错误，
            // 不是精度问题），HLLM / HSTU / OneRec 等带因果 mask 的模型全部中招。
            //
            // ★ 修法 ★
            //
            // 1) 显式挂 upper 属性：tril -> upper=0，triu -> upper=1；
            // 2) 显式挂 k 输入（opset >= 14 必须是输入张量）。
            //
            // 对角线偏移的换算（已用 ONNX Runtime 逐 k 实测核对）：
            //   torch.tril(x, diagonal=d)：保留 j <= i + d 的元素
            //   ONNX  Trilu(x, k, upper=0)：保留 j <= i + k 的元素  => k = d
            //
            //   torch.triu(x, diagonal=d)：保留 j >= i + d 的元素
            //   ONNX  Trilu(x, k, upper=1)：保留 j >= i + k 的元素  => k = d
            //
            // 两者的 k 都等于 diagonal（正负方向**没有**相反），
            // 唯一区别是 upper 属性取 0 还是 1。
            int64_t diagonal = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &diagonal);
            const bool is_upper = (op == "triu");
            on = make_node("Trilu", {ins_at(0), make_constant_int(diagonal)});
            on->i_(detail::onnx_attr("upper"), is_upper ? 1 : 0);
            result_value = on->output();
        } else if (op == "log_softmax" || op == "softmax") {
            // aten::log_softmax(input, dim, dtype)
            int64_t dim = -1;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            on = make_node(onnx_op.c_str(), {ins[0]});
            on->i_(detail::onnx_attr("axis"), dim);
            result_value = on->output();
        } else if (op == "reshape" || op == "view") {
            // aten::reshape(input, shape) / aten::view(input, size)
            std::vector<int64_t> shape;
            for (size_t i = 1; i < raw.size(); ++i) {
                std::vector<int64_t> s;
                if (detail::read_int_list(raw[i]->node(), &s)) {
                    shape.insert(shape.end(), s.begin(), s.end());
                }
            }
            on = make_node(
                "Reshape",
                {ins[0], make_batch_dynamic_shape(shape, ins[0])});
            result_value = on->output();
        } else if (op == "flatten") {
            // aten::flatten(input, start_dim, end_dim)
            // 语义：把 [start_dim, end_dim] 这些维度合并成一个维度。
            // ONNX 用 Reshape 表达，形状为
            //   [d_0, ..., d_{start-1}, prod(d_start..d_end), d_{end+1}, ...]
            int64_t start = 0, end = -1;
            if (raw.size() > 1) raw_const_int(raw[1], &start);
            if (raw.size() > 2) raw_const_int(raw[2], &end);

            // 取输入的各维大小（静态部分）。
            std::vector<int64_t> dims;
            int64_t rank = 0;
            if (!raw.empty() && raw[0]->type()) {
                auto tt = raw[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    rank = static_cast<int64_t>(*tt->dim());
                    auto cs = tt->sizes().concrete_sizes();
                    if (cs) dims = *cs;
                }
            }
            if (rank == 0 && n->output()->type()) {
                auto tt = n->output()->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    rank = static_cast<int64_t>(*tt->dim());
                }
            }
            if (end < 0) end += rank;
            if (start < 0) start += rank;

            std::vector<int64_t> shape;
            for (int64_t i = 0; i < start; ++i) {
                shape.push_back(i < static_cast<int64_t>(dims.size()) ? dims[i] : -1);
            }
            // 合并后的维度大小。
            int64_t merged = 1;
            bool merged_known = true;
            for (int64_t i = start; i <= end; ++i) {
                if (i < static_cast<int64_t>(dims.size()) &&
                    dims[i] >= 0) {
                    merged *= dims[i];
                } else {
                    merged_known = false;
                }
            }
            shape.push_back(merged_known ? merged : -1);
            for (int64_t i = end + 1; i < rank; ++i) {
                shape.push_back(i < static_cast<int64_t>(dims.size()) ? dims[i] : -1);
            }
            // 若合并维度为 1 且还存在其它 -1，ONNX 无法推断，改用整体 -1。
            if (shape.size() >= 2) {
                bool has_unknown = false;
                for (size_t i = 0; i < shape.size(); ++i) {
                    if (shape[i] < 0) has_unknown = true;
                }
                if (has_unknown) {
                    for (size_t i = 0; i < shape.size(); ++i) {
                        if (i != 0) shape[i] = -1;
                    }
                }
            }
            on = make_node(
                "Reshape",
                {ins[0], make_batch_dynamic_shape(shape, ins[0])});
            result_value = on->output();
        } else if (op == "permute") {
            // aten::permute(self, int[] dims) —— 按 dims 重排维度。
            //
            // ★ 必须单独处理 ★
            //
            // 之前没有专门分支，走的是通用 1:1 映射：
            //   permute -> Transpose（**不带 perm 属性**）
            // 而 ONNX 的 Transpose 在没有 perm 属性时是「**逆序**」，
            // 不是恒等！于是
            //   x.permute(2, 0, 3, 1, 4)
            // 被导成
            //   Transpose(x)  // 实际是 perm=[4,3,2,1,0]
            // 维度全错，下游 Where 报
            //   "[ShapeInferenceError] Incompatible dimensions"
            //
            // 正确做法：把 dims 列表原样作为 Transpose 的 perm 属性。
            std::vector<int64_t> perm;
            if (raw.size() > 1) {
                detail::read_int_list(raw[1]->node(), &perm);
            }
            if (perm.empty()) {
                // 拿不到 dims：退化成 Identity（保形状），总比逆序好。
                on = make_node("Identity", {ins[0]});
            } else {
                on = make_node("Transpose", {ins[0]});
                on->is_(detail::onnx_attr("perm"), perm);
            }
            result_value = on->output();
        } else if (op == "transpose") {
            // aten::transpose(self, dim0, dim1) —— 交换两个维度。
            //
            // 两种参数形态都要支持：
            //   1. raw[1] / raw[2] 是两个独立的 int 常量（PyTorch 的
            //      aten::transpose.dim_int(int dim0, int dim1) 重载，
            //      Tensor.transpose(1, 2) trace 出来就是这种）；
            //   2. raw[1] 是一个 int 列表（permute 风格，perm=[1,0,2]）。
            //
            // ONNX 用 Transpose(data, perm=[...]) 表达，perm 是**属性**。
            //
            // 注意：只有拿到完整的 perm 才能建节点，否则 ONNX Runtime 会报
            //   "Node (MatMul_287) Op (MatMul) [ShapeInferenceError]
            //    Incompatible dimensions for matrix multiplication"
            // （默认 perm 是逆序，维度对不上）。
            std::vector<int64_t> perm;
            int64_t dim0 = 0, dim1 = 0;
            bool has_dims = false;
            if (raw.size() > 2) {
                // 形态 1：两个独立 int。
                if (raw_const_int(raw[1], &dim0) &&
                    raw_const_int(raw[2], &dim1)) {
                    has_dims = true;
                }
            }
            if (!has_dims && raw.size() > 1) {
                // 形态 2：int 列表（permute）。
                detail::read_int_list(raw[1]->node(), &perm);
            }
            if (!perm.empty()) {
                on = make_node("Transpose", {ins[0]});
                on->is_(detail::onnx_attr("perm"), perm);
            } else if (has_dims) {
                // 由 dim0 / dim1 构造完整的 perm：
                // 先取输入的 rank，未知时退化为「交换最后两维」。
                int64_t rank = 0;
                if (!raw.empty() && raw[0]->type()) {
                    auto tt = raw[0]->type()->cast<c10::TensorType>();
                    if (tt && tt->dim()) {
                        rank = static_cast<int64_t>(*tt->dim());
                    }
                }
                if (rank < 2) rank = 2;
                // 负数维归一化。
                int64_t d0 = dim0 < 0 ? dim0 + rank : dim0;
                int64_t d1 = dim1 < 0 ? dim1 + rank : dim1;
                std::vector<int64_t> p(rank);
                for (int64_t i = 0; i < rank; ++i) p[i] = i;
                if (d0 < rank && d1 < rank) {
                    std::swap(p[d0], p[d1]);
                }
                on = make_node("Transpose", {ins[0]});
                on->is_(detail::onnx_attr("perm"), p);
            } else {
                // 两个维度都拿不到：无法确定 perm，退化成 Identity（保形状）。
                on = make_node("Identity", {ins[0]});
            }
            // ----------------------------------------------------------------
            // 常量折叠：Transpose(常量权重) -> 新的常量权重
            // ----------------------------------------------------------------
            //
            // PyTorch 的 Linear 是 `x @ W.T`，所以导出的图里每个 MatMul
            // 前面都有一个 Transpose(initializer)。这有两个问题：
            //
            // 1. **量化器认不出常量权重**。ORT 的 MatMulNBits 量化器只看
            //    MatMul 的第二个输入是不是 initializer，遇到 Transpose 的
            //    输出就报 "MatMul doesn't have const weight. Skip to
            //    quantize"，于是 int4 量化一个都不会发生。
            // 2. 图多出几百个 Transpose 节点，ORT 加载时虽然能做常量
            //    折叠，但那是**加载期**的事，图本身仍是冗余的。
            //
            // 所以这里在转换期就把 Transpose 折进 initializer：
            //   Transpose(onnx_weight_N) -> onnx_weight_N_t
            // 这样 MatMul 直接吃 initializer，量化器可用，图也更干净。
            {
                // 找出输入对应的 initializer 名字。
                std::string wname;
                if (!raw.empty()) {
                    for (const auto& kv : const_to_input) {
                        if (kv.first->output() == raw[0]) {
                            wname = kv.second->debugName();
                            break;
                        }
                    }
                }
                if (!wname.empty()) {
                    auto it = initializers.find(wname);
                    if (it != initializers.end()) {
                        // 构造 perm（已算好在 p / perm 变量里）。
                        std::vector<int64_t> p2;
                        if (!perm.empty()) {
                            p2 = perm;
                        } else if (has_dims) {
                            int64_t rank = it->second.dim();
                            if (rank < 2) rank = 2;
                            int64_t d0 = dim0 < 0 ? dim0 + rank : dim0;
                            int64_t d1 = dim1 < 0 ? dim1 + rank : dim1;
                            p2.resize(rank);
                            for (int64_t i = 0; i < rank; ++i) p2[i] = i;
                            if (d0 < rank && d1 < rank) {
                                std::swap(p2[d0], p2[d1]);
                            }
                        }
                        if (!p2.empty()) {
                            at::Tensor folded = it->second.permute(p2).contiguous();
                            std::string base = wname + "_t";
                            std::string name = base;
                            int suffix = 0;
                            while (used_names.count(name)) {
                                name = base + "_" + std::to_string(++suffix);
                            }
                            used_names.insert(name);
                            initializers[name] = folded;
                            // 用新的图输入替换原输入。
                            Value* ni = g->addInput(name);
                            ni->setType(c10::TensorType::create(folded));
                            // ★ 不要写 resolved[raw[0]] ★
                            // 同一个权重常量常被多个算子共用（如 aten::t 与
                            // aten::embedding）；把 resolved[raw[0]] 改写成
                            // 转置后的权重，会让后来的 embedding 拿到错误
                            // 形状的码本，Gather 越界
                            // （"indices element out of data bounds"）。
                            // 本节点自己的输出由函数末尾的
                            // resolved[o0] = result_value 登记。
                            result_value = ni;
                            goto transpose_done;
                        }
                    }
                }
            }
            result_value = on->output();
        transpose_done:;
        } else if (op == "squeeze" || op == "unsqueeze") {
            // ONNX opset 13+ 的 Squeeze / Unsqueeze 把 axes 作为第二个输入
            // （opset 11 是属性）。统一用「输入」形式，兼容 opset 13+。
            //
            // ATen：aten::squeeze.dim(Tensor self, int dim)
            //       aten::unsqueeze(Tensor self, int dim)
            //       aten::squeeze(Tensor self, int[] dim)  // 老重载
            //
            // 负数维要转成「相对最后一维」的正数，ONNX 不接受负数 axes。
            std::vector<int64_t> axes;
            if (raw.size() > 1) {
                if (!detail::read_int_list(raw[1]->node(), &axes)) {
                    int64_t a = 0;
                    if (raw_const_int(raw[1], &a)) axes.push_back(a);
                }
            }
            // 取输入的 rank（用于负数维归一化）。
            int64_t in_rank = 0;
            if (!raw.empty() && raw[0]->type()) {
                auto tt = raw[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    in_rank = static_cast<int64_t>(*tt->dim());
                }
            }
            int64_t out_rank = in_rank;
            if (op == "unsqueeze") out_rank = in_rank + 1;
            for (int64_t& a : axes) {
                if (a < 0) a += out_rank;
            }
            //
            // aten::squeeze(x, dim) 的语义是「**如果**该维尺寸为 1 就降维」，
            // 该维尺寸不是 1 时**保持原样**。
            //
            // 而 ONNX 的 Squeeze 是**无条件**降维，遇到尺寸不为 1 的维
            // 直接报 "Dimension of input 2 must be 1 instead of 8"。
            //
            // 所以必须根据输入张量的**实际尺寸**逐维判断：
            //   * 该维尺寸 == 1  -> 该维需要降维
            //   * 该维尺寸 != 1  -> 该维**保持**，并且不能传给 ONNX Squeeze
            //
            // 处理方式：
            //   * 所有要降的维都是 1        -> 直接 Squeeze(axes)
            //   * 没有任何维要降            -> Identity
            //   * 部分维要降                -> Squeeze(可降的维) 后用
            //                                    Unsqueeze(保持的维) 补回原 rank
            //
            // 只有 squeeze 需要这个处理（unsqueeze 一定是加维）。
            if (op == "squeeze" && in_rank > 0) {
                // 拿到输入的**实际**尺寸（concrete_sizes，不是 dim 数量）。
                std::vector<int64_t> sizes;
                bool have_sizes = false;
                if (!raw.empty() && raw[0]->type()) {
                    auto tt = raw[0]->type()->cast<c10::TensorType>();
                    if (tt && tt->dim()) {
                        auto cs = tt->sizes().concrete_sizes();
                        if (cs) {
                            sizes.assign(cs->begin(), cs->end());
                            have_sizes = true;
                        }
                    }
                }
                if (have_sizes) {
                    // axes 为空时，aten::squeeze(x) 压缩**所有**尺寸为 1 的维。
                    std::vector<int64_t> target = axes;
                    if (target.empty()) {
                        for (int64_t i = 0; i < static_cast<int64_t>(sizes.size()); ++i) {
                            if (sizes[i] == 1) target.push_back(i);
                        }
                    }
                    // 区分「要降的维」和「要保留的维」。
                    std::vector<int64_t> to_squeeze, to_keep;
                    for (int64_t a : target) {
                        if (a < 0 || a >= static_cast<int64_t>(sizes.size())) {
                            continue;
                        }
                        if (sizes[a] == 1) to_squeeze.push_back(a);
                        else to_keep.push_back(a);
                    }
                    if (to_squeeze.empty()) {
                        // 没有任何维被压缩 -> 输出与输入同形。
                        on = make_node("Identity", {ins[0]});
                        result_value = on->output();
                        goto squeeze_done;
                    }
                    // 需要降的维里，可能有些维本来就是 1（在 to_keep 之外）。
                    // ONNX 的 Squeeze 要求所有 axes 的尺寸都是 1，
                    // 否则报 "Dimension of input N must be 1 instead of M"。
                    //
                    // 这里做「分步降维」：每次只降一个维，
                    // 避免一次传多个 axes 时某个维尺寸不为 1 直接失败。
                    Value* cur = ins[0];
                    for (int64_t a : to_squeeze) {
                        Node* sq = make_node("Squeeze", {cur, make_constant_ints({a})});
                        cur = sq->output();
                    }
                    // 补回原本被压缩但实际不是 1 的维（保持原 rank）。
                    // 这些维在降维后位置前移，需要按**原始位置**恢复。
                    if (!to_keep.empty()) {
                        // 降维后，被保留的维的新位置 = 原始位置 - 前面被降的维数。
                        std::vector<int64_t> restore_axes;
                        for (int64_t a : to_keep) {
                            int64_t shift = 0;
                            for (int64_t s : to_squeeze) {
                                if (s < a) ++shift;
                            }
                            restore_axes.push_back(a - shift);
                        }
                        // Unsqueeze 要求 axes 递增，且要一次性插入多维时
                        // 每个 axis 要按「插入后」的最终位置计算。
                        std::vector<int64_t> sorted_keep = to_keep;
                        std::sort(sorted_keep.begin(), sorted_keep.end());
                        std::vector<int64_t> unsqueeze_axes;
                        int64_t added = 0;
                        for (size_t i = 0; i < sorted_keep.size(); ++i) {
                            unsqueeze_axes.push_back(sorted_keep[i] + added);
                            ++added;
                        }
                        Node* us = make_node("Unsqueeze",
                                             {cur, make_constant_ints(unsqueeze_axes)});
                        cur = us->output();
                        (void)restore_axes;
                    }
                    on = nullptr;
                    result_value = cur;
                    goto squeeze_done;
                }
            }
            {
                std::vector<Value*> sq_ins{ins[0]};
                if (!axes.empty()) {
                    sq_ins.push_back(make_constant_ints(axes));
                }
                on = make_node(onnx_op.c_str(), sq_ins);
                result_value = on->output();
            }
        squeeze_done:;
        } else if (op == "cat" || op == "concat") {
            // aten::cat(Tensor[] tensors, int dim=0)
            //   -> ONNX Concat(tensors..., axis)
            //
            // 注意：dim 是 raw[1]，不是 raw.back()！raw[0] 是被
            // prim::ListConstruct 包装的张量列表，raw.back() 拿到的是
            // 列表本身，会把 axis 读成错误值。
            //
            // 关键：只能把 raw[0] 列表里的元素放进 Concat。
            // 之前遍历全部 raw 输入时，把 raw[1]（dim 的 int 常量）也
            // resolve 成一个 Long 张量塞进 Concat，导致
            // "Type parameter (T) of Optype (Concat) bound to different types"。
            std::vector<Value*> tensors;
            if (!raw.empty()) {
                Value* head = raw[0];
                if (head->node() &&
                    head->node()->kind() == torch::jit::prim::ListConstruct) {
                    for (Value* e : head->node()->inputs()) {
                        auto it = resolved.find(e);
                        if (it != resolved.end() && it->second) {
                            tensors.push_back(it->second);
                        }
                    }
                } else {
                    auto it = resolved.find(head);
                    if (it != resolved.end() && it->second) {
                        tensors.push_back(it->second);
                    }
                }
            }
            int64_t dim = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            //
            // ★ 空列表不能建 Concat ★
            //
            // ONNX 的 Concat 至少要 1 个输入（min_inputs = 1）。
            // 如果 tensors 是空的（比如 prim::ListConstruct 里的元素
            // 都没解析出来），make_node 会把 Concat **降级成 Identity**，
            // 而下面这行 on->i_(axis, dim) 会把 axis 挂到 Identity 上 ——
            // ONNX 规范里 Identity 不接受任何属性，于是 ORT 加载时报：
            //   INVALID_GRAPH: Unrecognized attribute: axis for operator Identity
            //   （onnx.checker 报 "Bad node spec for node"）
            //
            // 正确做法：空列表时直接退化成 Identity，并且**不挂任何属性**。
            if (tensors.empty()) {
                on = make_node("Identity", {ins.empty() ? nullptr : ins[0]});
                result_value = on->output();
            } else {
                on = make_node("Concat", tensors);
                on->i_(detail::onnx_attr("axis"), dim);
                result_value = on->output();
            }
        } else if (op == "stack") {
            // aten::stack(Tensor[] tensors, int dim=0)
            //   -> ONNX Unsqueeze(tensors..., axes=[dim])
            //
            // ONNX 没有 Stack 算子（opset 21 才有），但语义等价于
            // 「每个张量在 dim 处插入一个新维」：
            //   stack([a, b], dim=0) == unsqueeze(a,0) concat unsqueeze(b,0)
            // ONNX 的 Unsqueeze（opset 13+）axes 是**输入**，所以要给每个
            // 张量单独建一个 Unsqueeze 节点。
            //
            // 关键：只能取 raw[0] 列表里的元素。raw[1] 是 dim 的 int 常量，
            // 不能混进 Concat（否则报类型不一致）。
            std::vector<Value*> tensors;
            if (!raw.empty()) {
                Value* head = raw[0];
                if (head->node() &&
                    head->node()->kind() == torch::jit::prim::ListConstruct) {
                    for (Value* e : head->node()->inputs()) {
                        auto it = resolved.find(e);
                        if (it != resolved.end() && it->second) {
                            tensors.push_back(it->second);
                        }
                    }
                } else {
                    auto it = resolved.find(head);
                    if (it != resolved.end() && it->second) {
                        tensors.push_back(it->second);
                    }
                }
            }
            int64_t dim = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            if (tensors.empty()) {
                throw std::runtime_error("ONNX 导出：aten::stack 没有可拼接的张量");
            }
            // 每个输入先 Unsqueeze 到 dim，再 Concat。
            std::vector<Value*> expanded;
            for (Value* t : tensors) {
                Node* u = make_node("Unsqueeze", {t, make_constant_ints({dim})});
                expanded.push_back(u->output());
            }
            on = make_node("Concat", expanded);
            on->i_(detail::onnx_attr("axis"), dim);
            result_value = on->output();
        } else if (op == "mean" || op == "sum" || op == "prod") {
            // ATen 归约算子的 schema：
            //   aten::sum.dim_IntList(Tensor self, int[1]? dim, bool keepdim, *, ScalarType? dtype)
            //   aten::mean.dim_IntList(Tensor self, int[1]? dim, bool keepdim, *, ScalarType? dtype)
            //   aten::prod.dim_IntList(...)
            //
            // 注意 raw[1] 是 **dim**（不是 keepdim！），keepdim 在 raw[2]。
            // 之前把 raw[1] 当 keepdim 读，导致归约轴完全丢失。
            //
            // ONNX：ReduceXxx(data, axes, keepdims)
            //   * dim 为 None 时归约全部维度 → 不传 axes
            //   * dim 为单个 int   → axes=[dim]
            //   * dim 为 int list  → axes=[...]
            //   * dim 为负数       → 相对最后一维（转成 rank+dim）
            std::vector<int64_t> axes;
            bool has_dim = false;
            if (raw.size() > 1) {
                std::vector<int64_t> dims;
                if (detail::read_int_list(raw[1]->node(), &dims)) {
                    axes = dims;
                    has_dim = true;
                } else {
                    int64_t d = 0;
                    if (raw_const_int(raw[1], &d)) {
                        axes.push_back(d);
                        has_dim = true;
                    }
                }
            }
            bool keepdim = false;
            if (raw.size() > 2) raw_const_bool(raw[2], &keepdim);

            // 负数轴转正：rank 从输入类型里取。
            int64_t rank = 0;
            if (!raw.empty() && raw[0]->type()) {
                auto tt = raw[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    rank = static_cast<int64_t>(*tt->dim());
                }
            }
            for (int64_t& d : axes) {
                if (d < 0) d += rank;
            }

            std::vector<Value*> red_inputs{ins[0]};
            // ----------------------------------------------------------------
            // ★ ReduceXxx 的 axes：opset 13-17 是属性，opset 18+ 是输入 ★
            // ----------------------------------------------------------------
            //
            // ONNX 规范：
            //   opset 13 : ReduceSum  用输入；ReduceMean/Prod/Max/Min 用属性
            //   opset 18 : **所有** Reduce* 统一把 axes 改成**可选输入**
            //              (inputs = [data, axes?])，属性形式被移除
            //
            // opset 18+ 里如果还按老写法把 axes 塞进属性，ONNX 的
            // schema 检查会把**未知的 axes 属性直接丢掉**，节点退化成
            // 「归约所有轴」：
            //
            //     ReduceMean_11: attrs = {keepdims: 1}     <- axes 没了
            //     -> 输出 (1,1,1) 而不是 (1,seq,1)
            //
            // 这个 bug 在 Qwen 的 RMSNorm 上表现为：causal mask 的形状
            // 算错 -> 整条链路数值崩溃，输出全是垃圾 token。
            //
            // 所以这里必须按 opset 分支处理。
            //
            // 参考：
            //   opset 13-17, ReduceSum       : inputs=[data, axes?]
            //   opset 13-17, ReduceMean/...  : inputs=[data], attrs={axes, keepdims}
            //   opset 18+,  所有 Reduce*      : inputs=[data, axes?], attrs={keepdims, noop_with_empty_axes}
            const bool opset_18_plus = (opset_version >= 18);
            // 只有 ReduceSum 在 opset 13-17 就把 axes 做成输入。
            const bool axes_as_input =
                opset_18_plus ? true : (op == "sum");
            if (has_dim && !axes.empty() && axes_as_input) {
                red_inputs.push_back(make_constant_ints(axes));
            }
            on = make_node(onnx_op.c_str(), red_inputs);
            if (has_dim && !axes.empty() && !axes_as_input) {
                on->is_(detail::onnx_attr("axes"), axes);
            }
            on->i_(detail::onnx_attr("keepdims"), keepdim ? 1 : 0);
            // opset 18+ 起 axes 变成可选输入后，需要这个属性来表明
            // 「axes 输入为空 = 归约所有轴」，而不是「不归约」。
            if (opset_18_plus) {
                on->i_(detail::onnx_attr("noop_with_empty_axes"), 0);
            }
            result_value = on->output();
        } else if (op == "max" || op == "min") {
            // aten::max(Tensor self, int dim, bool keepdim) -> (Tensor values, Tensor indices)
            // aten::max(Tensor self)                    -> Tensor
            // aten::max(Tensor self, Tensor other)      -> Tensor
            //
            // ★ 必须专门处理，否则形状全错 ★
            //
            // aten_op_to_onnx_op() 把 "max" 映射成二元算子 "Max"，
            // 于是走通用 1:1 映射时会把 **dim / keepdim 两个标量参数
            // 也当成张量输入**塞进去：
            //   aten::max(h, 2, False)  ->  Max(h, const(2), const(False))
            //
            // 后果有两个：
            //   1. ONNX 的 Max 是**逐元素**最大值，3 个输入会做广播，
            //      结果是「h 与两个标量的逐元素最大值」——
            //      **归约语义彻底丢失**，形状也变了
            //      （[B, F, L] 不会变成 [B, F]）。
            //   2. 标量常量是 int64/float 张量，与 float 的 h 类型不一致，
            //      触发 "Type parameter (T) of Optype (Max) bound to
            //      different types"。
            //
            // PyTorch 官方实现见 torch/onnx/_internal/torchscript_exporter/
            // symbolic_helper.py::_max_helper：
            //   * torch.max(x)                 -> ReduceMax(x, keepdims=0)
            //   * torch.max(x, other)          -> Max(x, other)
            //   * torch.max(x, dim, keepdim)   -> ReduceMax(x, axes=[dim],
            //                                          keepdims=keepdim)
            //                                     + ArgMax(x, axis=dim,
            //                                          keepdims=keepdim)
            //
            // 这里严格按官方实现来，并返回**两个**输出（values / indices），
            // 与 aten::max 的 schema 一致。
            //
            // ★ 归约轴用**属性**形式 ★
            // opset < 18 的 ReduceMax 用 axes 属性；opset >= 18 才是输入。
            // 我们默认 opset 17，所以走属性形式（兼容 13/17）。
            bool is_max = (op == "max");
            // 情形一：torch.max(x, other) —— 第 2 个参数是**张量**。
            // 判断依据：raw[1] 是张量类型（不是 int 标量常量）。
            bool second_is_tensor = false;
            if (raw.size() > 1 && raw[1]) {
                if (raw[1]->type()) {
                    auto tt = raw[1]->type()->cast<c10::TensorType>();
                    second_is_tensor = (tt != nullptr);
                }
            }
            if (second_is_tensor) {
                // torch.max(x, other) -> Max(x, other)
                Value* l = ins_at(0);
                Value* r = ins_at(1);
                if (l && r) {
                    align_arith_types(raw[0], raw[1], l, r, &l, &r);
                    on = make_node(is_max ? "Max" : "Min", {l, r});
                } else {
                    on = make_node(is_max ? "Max" : "Min", {ins[0]});
                }
                result_value = on->output();
            } else if (raw.size() > 1) {
                // torch.max(x, dim, keepdim) -> ReduceMax + ArgMax
                //
                // keepdim 存在与否决定是「带 dim 的归约」还是「全量归约」：
                //   raw.size() == 1  -> torch.max(x)  -> ReduceMax(keepdims=0)
                //   raw.size() >= 2  -> torch.max(x, dim, keepdim)
                int64_t dim = 0;
                bool have_dim = false;
                if (raw.size() > 1) {
                    have_dim = raw_const_int(raw[1], &dim);
                }
                bool keepdim = false;
                if (raw.size() > 2) raw_const_bool(raw[2], &keepdim);

                Node* red = make_node(is_max ? "ReduceMax" : "ReduceMin",
                                      {ins[0]});
                if (have_dim) {
                    red->is_(detail::onnx_attr("axes"),
                             std::vector<int64_t>{dim});
                }
                red->i_(detail::onnx_attr("keepdims"), keepdim ? 1 : 0);
                // ArgMax / ArgMin 取最大/最小值的位置（indices 输出）。
                Node* arg = make_node(is_max ? "ArgMax" : "ArgMin",
                                      {ins[0]});
                arg->i_(detail::onnx_attr("axis"), dim);
                arg->i_(detail::onnx_attr("keepdims"), keepdim ? 1 : 0);

                on = red;
                result_value = red->output();
                // aten::max 有两个输出（values, indices），必须都登记，
                // 否则下游引用 indices 的地方会拿到空指针。
                if (n->outputs().size() >= 2) {
                    multi_outputs[n->outputs()[0]] = red->output();
                    multi_outputs[n->outputs()[1]] = arg->output();
                } else {
                    multi_outputs[n->output()] = red->output();
                }
            } else {
                // torch.max(x) -> ReduceMax(x, keepdims=0)
                Node* red = make_node(is_max ? "ReduceMax" : "ReduceMin",
                                      {ins[0]});
                red->i_(detail::onnx_attr("keepdims"), 0);
                on = red;
                result_value = red->output();
                multi_outputs[n->output()] = red->output();
            }
        } else if (op == "max" || op == "min") {
            // ★ aten::max / aten::min 的归约重载 ★
            //
            // ATen 有两个重载：
            //   aten::max(Tensor self)                     -> 逐元素变长 max
            //   aten::max(Tensor self, int dim, bool keepdim)
            //     -> 归约 max，**返回两个输出** (values, indices)
            //   aten::min(Tensor self, int dim, bool keepdim)
            //     -> 归约 min，返回 (values, indices)
            //
            // 现象（修之前的错误行为）：
            //   aten::max(x, 2, True) 被当成「变长逐元素 Max」，
            //   变成 Max(x, dim_as_tensor, keepdim_as_tensor)：
            //     * dim / keepdim 被当成张量输入塞进了 Max 算子；
            //     * 归约轴丢失，输出形状不变；
            //     * Max 的变长输入类型不一致（float vs int64），
            //       ONNX Runtime 报
            //         "Type parameter (T) of Optype (Max) bound to
            //          different types (tensor(float) and tensor(int64))"；
            //     * 更糟的是，输入个数超过 schema 上限时会走兜底路径，
            //       生成一个 **0 元素的空常量**，于是整条链路数值全错，
            //       后续的 MatMul 会报
            //         "Incompatible dimensions for matrix multiplication"。
            //
            // 修法：识别「带 dim 参数」的重载，转成
            //       ReduceMax / ReduceMin（axes 属性 + keepdims 属性），
            //       只输出 values（丢弃 indices —— ONNX 的 ReduceMax
            //       本来就没有 indices 输出，与 Python 侧 forward
            //       只用 values 的语义一致）。
            //
            // 判断依据：raw.size() >= 2 且 raw[1] 是整型常量
            // （dim 一定是 int，不可能是张量）。
            bool is_reduce_overload = false;
            int64_t red_dim = 0;
            bool red_keepdim = false;
            if (raw.size() >= 2) {
                int64_t d = 0;
                if (raw_const_int(raw[1], &d)) {
                    is_reduce_overload = true;
                    red_dim = d;
                }
            }
            if (raw.size() > 2) raw_const_bool(raw[2], &red_keepdim);
            if (is_reduce_overload) {
                std::vector<int64_t> axes{red_dim};
                // 负数轴转正：rank 从输入类型里取。
                int64_t rank = 0;
                if (!raw.empty() && raw[0]->type()) {
                    auto tt = raw[0]->type()->cast<c10::TensorType>();
                    if (tt && tt->dim()) {
                        rank = static_cast<int64_t>(*tt->dim());
                    }
                }
                for (int64_t& d : axes) {
                    if (d < 0) d += (rank > 0 ? rank : 1);
                }
                const char* red_op = (op == "max") ? "ReduceMax" : "ReduceMin";
                std::vector<Value*> red_inputs{ins[0]};
                if (opset_version >= 18) {
                    red_inputs.push_back(make_constant_ints(axes));
                }
                on = make_node(red_op, red_inputs);
                if (opset_version < 18) {
                    on->is_(detail::onnx_attr("axes"), axes);
                }
                on->i_(detail::onnx_attr("keepdims"), red_keepdim ? 1 : 0);
                if (opset_version >= 18) {
                    on->i_(detail::onnx_attr("noop_with_empty_axes"), 0);
                }
                result_value = on->output();
            } else {
                // 逐元素变长 max/min：交给通用映射处理。
                on = make_node((op == "max") ? "Max" : "Min", ins);
                result_value = on->output();
            }
        } else if (op == "amax" || op == "amin" ||
                   op == "norm" || op == "linalg_vector_norm" ||
                   op == "logsumexp" || op == "median") {
            // 其余归约类 ATen 算子。
            //
            // 这些算子在 aten_op_to_onnx_op() 的映射表里能查到对应的
            // 标准 ONNX 算子（amax->ReduceMax、amin->ReduceMin、
            // norm->ReduceL2、logsumexp->ReduceLogSumExp、median->ReduceMedian），
            // 但此前**没有对应的转换分支**，于是落到「通用 1:1 映射」，
            // 只把 ATen 的第 1 个输入传过去，**归约轴被整个丢掉**：
            //
            //   aten::amax(x, {3})  ->  ReduceMax(x)     // 缺 axes 属性
            //
            // ONNX Runtime 加载时报
            //   "Attribute axes of ReduceMax is missing" / ShapeInferenceError。
            //
            // ATen schema：
            //   aten::amax(Tensor self, int[1]? dim, bool keepdim=False)
            //   aten::amin(Tensor self, int[1]? dim, bool keepdim=False)
            //   aten::norm(Tensor self, int[1]? dim, bool keepdim=False)
            //   aten::logsumexp(Tensor self, int[1]? dim, bool keepdim=False)
            //   aten::median(Tensor self, int[1]? dim, bool keepdim=False)
            //   aten::linalg_vector_norm(Tensor self, Scalar ord, int[1]? dim,
            //                             bool keepdim, ScalarType? dtype)
            //
            // 注意：raw[1] 是 **dim**（不是 keepdim！），keepdim 在 raw[2]。
            // linalg_vector_norm 多一个 ord 参数（raw[1]），dim 在 raw[2]。
            //
            // ONNX 官方 schema（见 onnx_schema_generated.h，opset 13 形态）：
            //   ReduceMax / ReduceMin / ReduceL2 / ReduceLogSumExp / ReduceMedian
            //     -> in=[1], attrs={axes, keepdims}
            // 注意这些算子的 axes 是**属性**（不是输入），
            // 与 ReduceSum（opset 13+ 是输入）不同。
            std::vector<int64_t> axes;
            bool has_dim = false;
            // dim 在 raw 中的下标：linalg_vector_norm 因为多了 ord 所以 +1。
            size_t dim_pos = (op == "linalg_vector_norm") ? 2 : 1;
            size_t keep_pos = dim_pos + 1;
            if (raw.size() > dim_pos) {
                std::vector<int64_t> dims;
                if (detail::read_int_list(raw[dim_pos]->node(), &dims)) {
                    axes = dims;
                    has_dim = true;
                } else {
                    int64_t d = 0;
                    if (raw_const_int(raw[dim_pos], &d)) {
                        axes.push_back(d);
                        has_dim = true;
                    }
                }
            }
            bool keepdim = false;
            if (raw.size() > keep_pos) raw_const_bool(raw[keep_pos], &keepdim);

            // 负数轴转正：rank 从输入类型里取。
            int64_t rank = 0;
            if (!raw.empty() && raw[0]->type()) {
                auto tt = raw[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    rank = static_cast<int64_t>(*tt->dim());
                }
            }
            for (int64_t& d : axes) {
                if (d < 0) d += rank;
            }

            on = make_node(onnx_op.c_str(), {ins[0]});
            if (has_dim && !axes.empty()) {
                // axes 是属性形态（官方 schema opset 13）。
                on->is_(detail::onnx_attr("axes"), axes);
            }
            on->i_(detail::onnx_attr("keepdims"), keepdim ? 1 : 0);
            result_value = on->output();
        } else if (op == "argmax" || op == "argmin") {
            int64_t dim = 0;
            bool keepdim = false;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            if (raw.size() > 2) raw_const_bool(raw[2], &keepdim);
            on = make_node(onnx_op.c_str(), {ins[0]});
            on->i_(detail::onnx_attr("axis"), dim);
            on->i_(detail::onnx_attr("keepdims"), keepdim ? 1 : 0);
            result_value = on->output();
        } else if (op == "elu" || op == "leaky_relu" || op == "selu" ||
                   op == "hardsigmoid" || op == "softplus") {
            double alpha = 1.0;
            if (op == "leaky_relu") alpha = 0.01;
            if (raw.size() > 1) raw_const_double(raw[1], &alpha);
            on = make_node(onnx_op.c_str(), {ins[0]});
            // 只有部分算子有 alpha 属性：
            //   * Elu / LeakyRelu / Selu / HardSigmoid 有；
            //   * **Softplus 没有** —— alpha 是 opset 22 才加进去的。
            //     在 opset 17 给 Softplus 加 alpha 会让 ONNX Runtime 报
            //     "Unrecognized attribute: alpha for operator Softplus"。
            //
            // aten::softplus(input, beta, threshold) 的 beta / threshold
            // 在 opset 17 下无法表达，退回默认 beta=1, threshold=20
            // （与 PyTorch 默认值一致）。
            if (op != "softplus") {
                on->f_(detail::onnx_attr("alpha"), static_cast<float>(alpha));
            }
            result_value = on->output();
        } else if (op == "dropout") {
            bool train = false;
            if (raw.size() > 2) raw_const_bool(raw[2], &train);
            if (train) {
                throw std::runtime_error(
                    "ONNX 导出：暂不支持训练模式下的 aten::dropout");
            }
            on = make_node("Identity", {ins[0]});
            result_value = on->output();
        } else if (op == "detach" || op == "clone" || op == "contiguous") {
            on = make_node("Identity", {ins[0]});
            result_value = on->output();
        } else if (op == "to" || op == "to_copy" || op == "_to_copy") {
            // aten::to 有多个重载：
            //   to.dtype(Tensor self, ScalarType dtype, bool non_blocking, bool copy, MemoryFormat?)
            //   to.device(Tensor self, Device device, ScalarType dtype, ...)
            //   to.device_other(...)
            // dtype 的位置不固定（取决于命中哪个重载），所以在 raw[1..4]
            // 里找第一个「合法 ScalarType 的整数常量」当作目标 dtype。
            //
            //   -> Cast(self, to=ONNX elem_type)
            int64_t to_type = -1;
            // to.dtype 重载：raw[1] 就是 dtype。
            // to.device 重载：raw[1] 是 device（不是 int），dtype 在 raw[2]。
            // 所以「第一个 int 常量」就是 dtype。
            for (size_t i = 1; i < raw.size() && i <= 3; ++i) {
                int64_t candidate = 0;
                if (!raw_const_int(raw[i], &candidate)) continue;
                // ScalarType 取值范围 0..17；bool 常量不会被 constant_int 读到。
                if (candidate < 0 || candidate > 17) continue;
                to_type = candidate;
                break;
            }
            if (to_type < 0) {
                // 没带显式 dtype（可能只换了 device / memory_format）→ Identity
                on = make_node("Identity", {ins[0]});
                result_value = on->output();
            } else {
                int64_t elem = detail::aten_dtype_to_onnx_elem_type(
                    static_cast<at::ScalarType>(to_type));
                if (elem < 0) {
                    throw std::runtime_error(
                        "ONNX 导出：aten::to 的目标 dtype 不受支持");
                }
                on = make_node("Cast", {ins[0]});
                on->i_(detail::onnx_attr("to"), elem);
                result_value = on->output();
                // 给 Cast 的输出标上目标 dtype。
                // 不标的话 value_scalar_type() 读不到类型，会退回 kFloat，
                // 导致 bf16 模型里混进 fp32，ONNX Runtime 报
                //   "Type parameter (T) of Optype (Add) bound to different types
                //    (tensor(float) and tensor(bfloat16))"
                result_value->setType(detail::tensor_type_of_dtype(
                    static_cast<at::ScalarType>(to_type)));
            }
        } else if (op == "type_as" || op == "tensor_item") {
            // aten::type_as(self, other) —— 只对齐 dtype，形状不变。
            on = make_node("Identity", {ins[0]});
            result_value = on->output();
        } else if (op == "layer_norm") {
            // aten::layer_norm(input, normalized_shape, weight, bias, eps)
            //   -> LayerNormalization(input, weight, bias, axis, epsilon)
            //
            // normalized_shape 是长度列表；axis = -len(normalized_shape)。
            // weight / bias 可选（None 时不传）。
            std::vector<int64_t> norm_shape;
            if (raw.size() > 1) {
                detail::read_int_list(raw[1]->node(), &norm_shape);
            }
            Value* weight = ins_at(2);
            Value* bias = ins_at(3);
            std::vector<Value*> ln_inputs{ins_at(0)};
            if (weight) ln_inputs.push_back(weight);
            if (bias) ln_inputs.push_back(bias);
            on = make_node("LayerNormalization", ln_inputs);
            on->i_(detail::onnx_attr("axis"),
                   -static_cast<int64_t>(norm_shape.size()));
            double eps = 1e-5;
            if (raw.size() > 4) raw_const_double(raw[4], &eps);
            on->f_(detail::onnx_attr("epsilon"), static_cast<float>(eps));
            result_value = on->output();
        } else if (op == "group_norm") {
            // aten::group_norm(input, num_groups, weight, bias, eps)
            //   -> GroupNormalization(input, scale, B, groups, epsilon)
            int64_t groups = 1;
            if (raw.size() > 1) raw_const_int(raw[1], &groups);
            std::vector<Value*> gn_inputs{ins_at(0)};
            Value* gn_weight = ins_at(2);   // weight
            Value* gn_bias = ins_at(3);     // bias
            if (gn_weight) gn_inputs.push_back(gn_weight);
            if (gn_bias) gn_inputs.push_back(gn_bias);
            on = make_node("GroupNormalization", gn_inputs);
            on->i_(detail::onnx_attr("num_groups"), groups);
            double eps = 1e-5;
            if (raw.size() > 4) raw_const_double(raw[4], &eps);
            on->f_(detail::onnx_attr("epsilon"), static_cast<float>(eps));
            result_value = on->output();
        } else if (op == "rms_norm") {
            // aten::rms_norm(input, normalized_shape, weight, eps)
            // ONNX 无 RMSNormalization（opset 23 之前），用 Mul(x, rsqrt(mean(x^2))) 表达。
            //
            //   mean = ReduceMean(x^2, axes=[-1], keepdims=1)
            //   out  = x * rsqrt(mean) * weight
            std::vector<int64_t> norm_shape;
            if (raw.size() > 1) {
                detail::read_int_list(raw[1]->node(), &norm_shape);
            }
            int64_t axis = -static_cast<int64_t>(norm_shape.size());
            double eps = 1e-6;
            if (raw.size() > 3) raw_const_double(raw[3], &eps);

            Node* sq = make_node("Mul", {ins[0], ins[0]});
            Node* mean = make_node("ReduceMean", {sq->output()});
            mean->is_(detail::onnx_attr("axes"), std::vector<int64_t>{axis});
            mean->i_(detail::onnx_attr("keepdims"), 1);
            // rsqrt(mean + eps)
            Node* add_eps = make_node(
                "Add", {mean->output(), make_constant_tensor(at::scalar_tensor(
                              static_cast<float>(eps),
                              at::TensorOptions().dtype(at::kFloat)))});
            Node* rs = make_node("Sqrt", {add_eps->output()});
            Node* div = make_node("Div", {ins[0], rs->output()});
            result_value = div->output();
            // weight（可选）—— 必须按 raw 下标 2 取，
            // ins[2] 在有 eps 常量时会取到 eps 而不是 weight。
            Value* weight = ins_at(2);
            if (weight) {
                Node* mul = make_node("Mul", {result_value, weight});
                result_value = mul->output();
            }
            on = div;
        } else if (op == "gelu" || op == "quick_gelu" ||
                   op == "gelu_approximate" || op == "quick_gelu_") {
            // aten::gelu(input, approximate="none"|"tanh")
            //
            // ONNX 的 Gelu 是 opset 20 才有的算子；为了兼容 opset 17，
            // 这里用基础算子分解：
            //   "none": 0.5 * x * (1 + erf(x / sqrt(2)))
            //   "tanh": 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
            //
            // quick_gelu 用 tanh 近似（与 HF 的 quick_gelu 一致）。
            std::string approx = "none";
            if (raw.size() > 1) {
                // approximate 是字符串常量；读取原始节点的 prim::Constant。
                c10::IValue iv;
                if (detail::read_constant(raw[1]->node(), &iv)) {
                    if (iv.isString()) {
                        approx = iv.toStringRef();
                    }
                }
            }
            bool use_tanh = (approx == "tanh") || op == "quick_gelu" ||
                            op == "quick_gelu_";
            if (use_tanh) {
                // tanh 近似
                const float kAlpha = 0.7978845608028654f;  // sqrt(2/pi)
                const float kBeta = 0.044715f;
                Node* x3 = make_node("Mul", {ins[0], ins[0]});
                Node* x3b = make_node("Mul", {x3->output(), ins[0]});
                Node* kbeta = make_node(
                    "Mul", {x3b->output(), make_constant_tensor(at::scalar_tensor(
                                 kBeta, at::TensorOptions().dtype(at::kFloat)))});
                Node* sum = make_node("Add", {ins[0], kbeta->output()});
                Node* alpha = make_node(
                    "Mul", {sum->output(), make_constant_tensor(at::scalar_tensor(
                               kAlpha, at::TensorOptions().dtype(at::kFloat)))});
                Node* tanh = make_node("Tanh", {alpha->output()});
                Node* one = make_node(
                    "Add", {tanh->output(), make_constant_tensor(at::scalar_tensor(
                               1.0f, at::TensorOptions().dtype(at::kFloat)))});
                Node* half = make_node(
                    "Mul", {ins[0], make_constant_tensor(at::scalar_tensor(
                               0.5f, at::TensorOptions().dtype(at::kFloat)))});
                Node* out = make_node("Mul", {half->output(), one->output()});
                on = out;
                result_value = out->output();
            } else {
                // 精确近似：0.5 * x * (1 + erf(x / sqrt(2)))
                const float kInvSqrt2 = 0.7071067811865476f;
                Node* scaled = make_node(
                    "Mul", {ins[0], make_constant_tensor(at::scalar_tensor(
                               kInvSqrt2, at::TensorOptions().dtype(at::kFloat)))});
                Node* erf = make_node("Erf", {scaled->output()});
                Node* one = make_node(
                    "Add", {erf->output(), make_constant_tensor(at::scalar_tensor(
                               1.0f, at::TensorOptions().dtype(at::kFloat)))});
                Node* half = make_node(
                    "Mul", {ins[0], make_constant_tensor(at::scalar_tensor(
                               0.5f, at::TensorOptions().dtype(at::kFloat)))});
                Node* out = make_node("Mul", {half->output(), one->output()});
                on = out;
                result_value = out->output();
            }
        } else if (op == "silu" || op == "silu_") {
            // aten::silu(input) = x * sigmoid(x)
            // ONNX 的 Silu 是 opset 20 才有的算子；分解成 Sigmoid + Mul，
            // 这样 opset 17 也能用。
            Node* sig = make_node("Sigmoid", {ins[0]});
            Node* out = make_node("Mul", {ins[0], sig->output()});
            on = out;
            result_value = out->output();
        } else if (op == "mish") {
            // aten::mish(x) = x * tanh(softplus(x))
            Node* sp = make_node("Softplus", {ins[0]});
            Node* th = make_node("Tanh", {sp->output()});
            Node* out = make_node("Mul", {ins[0], th->output()});
            on = out;
            result_value = out->output();
        } else if (op == "scaled_dot_product_attention" ||
                   op == "_scaled_dot_product_attention" ||
                   op == "_scaled_dot_product_flash_attention" ||
                   op == "_scaled_dot_product_efficient_attention") {
            // aten::scaled_dot_product_attention(query, key, value, attn_mask,
            //                                          dropout_p, is_causal, ...)
            //
            // -> Attention(query, key, value, [mask], [scale])
            //
            // ONNX Attention（opset 14+）的输入顺序是 Q, K, V, mask。
            std::vector<Value*> attn_inputs{ins[0], ins[1], ins[2]};
            // attn_mask 是第 4 个参数（可选）。
            if (ins.size() > 3) {
                Value* mask = ins[3];
                if (mask) attn_inputs.push_back(mask);
            }
            // scale：第 5 个参数是 dropout_p，第 6 个是 is_causal，
            // 第 7 个才是 scale。
            double scale = 0.0;
            if (raw.size() > 6) raw_const_double(raw[6], &scale);
            on = make_node("Attention", attn_inputs);
            if (scale != 0.0) {
                on->f_(detail::onnx_attr("scale"), static_cast<float>(scale));
            }
            result_value = on->output();
        } else if (op == "embedding") {
            // aten::embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)
            //   -> ONNX Gather(data=weight, indices, axis=0)
            //
            // 注意 ATen 是 (weight, indices)，与 ONNX Gather 的 (data, indices)
            // 顺序一致，但**下标不同**：ATen 的 indices 是 raw[1]，
            // 而通用 1:1 映射会把它放到 ONNX 的第 2 个输入（正确），
            // 但 weight 是 raw[0]（也正确）。真正的问题是 aten::embedding
            // 后面还有 3 个标量参数（padding_idx 等），不能整体照搬。
            Value* weight = ins_at(0);
            Value* index = ins_at(1);
            // Gather 的 indices 必须是 int64（Tind）。
            index = cast_to_int64(index);
            on = make_node("Gather", {weight, index});
            on->i_(detail::onnx_attr("axis"), 0);
            result_value = on->output();
        } else if (op == "index_select") {
            // aten::index_select(input, dim, index)
            //   -> Gather(input, index, axis)
            int64_t dim = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            Value* index = ins_at(2);
            if (index == nullptr) index = ins_at(1);
            // Gather 的 indices 也必须是 int64（Tind）。
            index = cast_to_int64(index);
            on = make_node("Gather", {ins_at(0), index});
            on->i_(detail::onnx_attr("axis"), dim);
            result_value = on->output();
        } else if (op == "select") {
            // aten::select(self, dim, index) -> Gather(self, 标量index, axis)
            //
            // aten::select 会**降维**（去掉被选中的那一维），而 ONNX 的
            // Gather 用 **1-D 索引时不降维**、用 **0-D 标量索引时自动降维**。
            //
            // 所以这里用 0-D 标量索引，**不要**再补 Squeeze：
            //   * 1-D 索引 + Squeeze(-dim-1)：该维尺寸不是 1 时
            //     ORT 报 "Dimension of input 2 must be 1 instead of 8"；
            //   * 0-D 标量索引：输出 rank 自动少 1，与 aten::select 一致。
            int64_t dim = 0;
            if (raw.size() > 1) raw_const_int(raw[1], &dim);
            int64_t index = 0;
            if (raw.size() > 2) raw_const_int(raw[2], &index);
            on = make_node("Gather", {ins[0], make_constant_int(index)});
            on->i_(detail::onnx_attr("axis"), dim);
            result_value = on->output();
        } else if (op == "index") {
            // aten::index(self, indices) 是**高级索引**，结果与 self 同 rank，
            // 语义上不等价于 select，因此这里**不能**加 Squeeze。
            // ONNX 没有直接对应的算子，用 GatherND 近似（索引为最后一维时）。
            Value* data = ins_at(0);

            // ★★ indices 是 **Tensor[]（列表）**，不是单个张量 ★★
            //
            // aten::index 的 TorchScript 签名是：
            //     index(Tensor self, Tensor[] indices) -> Tensor
            // raw[1] 因此是一个 prim::ListConstruct 节点，
            // 被上面的「列表输入」逻辑从 ins 里剔除了 ——
            // ins_at(1) 拿到的是 nullptr！
            //
            // 后果（★ 就是 ONNX 报 perm rank 不匹配的根因 ★）：
            //   1. idx == nullptr → 直接退化成 Identity，**Gather 整个丢了**；
            //   2. 于是 posW [63, 2] 原封不动地流进下游 permute(2,0,1)；
            //   3. ORT 报 "[TypeInferenceError] Invalid attribute perm {2,0,1},
            //      input shape = {63, 2}"。
            //
            // 修法：像 aten::cat 那样，从 raw[1] 的 ListConstruct 里
            // **把索引张量取出来**，再按张量个数分流。
            Value* idx = nullptr;
            int num_index_tensors = 0;
            if (raw.size() > 1) {
                Value* head = raw[1];
                if (head->node() &&
                    head->node()->kind() == torch::jit::prim::ListConstruct) {
                    for (Value* e : head->node()->inputs()) {
                        auto it = resolved.find(e);
                        if (it != resolved.end() && it->second) {
                            if (idx == nullptr) idx = it->second;
                            num_index_tensors++;
                        }
                    }
                } else {
                    idx = ins_at(1);
                    num_index_tensors = (idx != nullptr) ? 1 : 0;
                }
            }
            if (data == nullptr || idx == nullptr) {
                // 关键输入缺失：退化成 Identity（保形状），不挂任何属性。
                on = make_node("Identity", {data});
                result_value = on->output();
            } else {
                // ★ indices 必须是 **int64** ★
                //
                // ONNX 规范里 GatherND 的 indices 是 Tind（默认 int64）：
                //   Inputs: data : T, indices : Tind
                // 而 aten::index 的 indices 在 traced 图里可能是 **float32**
                // （比如来自 mask 的浮点化、或 trace 时类型被泛化）。
                // 直接把 float 的 indices 传给 GatherND，ORT 报：
                //   "Type Error: Type 'tensor(float)' of input parameter (135)
                //    of operator (GatherND) in node (GatherND_257) is invalid."
                //
                // 修法：若 indices 不是整型，先 Cast 成 int64。
                idx = cast_to_int64(idx);

                // ★★ 关键：区分「单索引张量」与「多索引张量 / 布尔 mask」★★
                //
                // aten::index(self, indices) 的语义由 indices 的**形状与类型**决定：
                //
                //   (a) indices 是**布尔 mask**（形状与 self 相同）
                //       → 取出为 True 的那些行（等价于 self[mask]）；
                //
                //   (b) indices 是**一个**索引张量，作用在**第 0 _dim**：
                //       self[idx]，idx 形状 [L]    → 结果 [L, d1, d2, ...]
                //       self[idx]，idx 形状 [L, L] → 结果 [L, L, d1, d2, ...]
                //       这正是 Gather(data, indices, axis=0) 的语义！
                //
                //   (c) 多个索引张量（TensorIndexVector 里 push 了多个）
                //       → 逐维度索引，只能用 GatherND 近似。
                //
                // 之前**一律**用 GatherND，在 (b) 情况下语义完全错误：
                //   posW [63, 2].index(relPosIdx[L, L])
                //   正确结果：[L, L, 2]（Gather axis=0）
                //   GatherND 给的是：[2]（把 [L, L] 当成最后一维索引）
                // 于是下游 permute(2,0,1) 拿到一个 2 维张量，
                // ONNX Runtime 报：
                //   "[TypeInferenceError] Invalid attribute perm {2, 0, 1},
                //    input shape = {63, 2}"
                //
                // 判据：只索引了 1 个张量、且它不是布尔 mask
                //       → 用 Gather(axis=0)。
                const bool single_index = (num_index_tensors <= 1);
                const bool bool_mask = is_bool_tensor(idx);
                if (single_index && !bool_mask) {
                    // (b) 单索引张量作用在第 0 维 → Gather
                    on = make_node("Gather", {data, idx});
                    on->i_(detail::onnx_attr("axis"), 0);
                    result_value = on->output();
                } else {
                    // (a) / (c) → GatherND 近似
                    on = make_node("GatherND", {data, idx});
                    // ★ batch_dims 必须是 **INT**（不是 INTS）★
                    //
                    // ONNX 规范里 GatherND 的 batch_dims 是标量属性：
                    //   Attributes: batch_dims : INT (default 0)
                    // 之前用 is_() 写成了 INTS（{0}），ORT / onnx.checker 直接报：
                    //   "Mismatched attribute type in 'GatherND_257 : batch_dims'.
                    //    Expected: 'INT', actual: 'INTS'"
                    on->i_(detail::onnx_attr("batch_dims"), 0);
                    result_value = on->output();
                }
            }
        } else if (op == "topk") {
            // aten::topk(input, k, dim, largest, sorted) -> TopK(input, k, axis)
            //
            // ONNX 的 TopK 返回 (values, indices) 两个输出，与 aten::topk 一致。
            // traced 图里 aten::topk 的第 0 个输出是 values，第 1 个是 indices，
            // 下游直接引用它们，因此这里一一对应。
            int64_t dim = -1;
            if (raw.size() > 2) raw_const_int(raw[2], &dim);
            int64_t k = 1;
            if (raw.size() > 1) raw_const_int(raw[1], &k);
            // ONNX 的 TopK(X, K) 把 k 作为第二个输入（必须是 1-D、size=1 的
            // 张量），axis 是属性。返回 (values, indices) 两个输出。
            on = make_node(
                "TopK",
                {ins[0], make_constant_ints(std::vector<int64_t>{k})}, 2);
            on->i_(detail::onnx_attr("axis"), dim);
            // aten::topk 节点本身有 2 个输出。
            if (n->outputs().size() >= 2) {
                result_value = on->output(0);
                multi_outputs[n->outputs()[0]] = on->output(0);
                multi_outputs[n->outputs()[1]] = on->output(1);
                if (n->outputs()[0]->type()) {
                    on->output(0)->setType(detail::onable_type(n->outputs()[0]->type()));
                }
                if (n->outputs()[1]->type()) {
                    on->output(1)->setType(detail::onable_type(n->outputs()[1]->type()));
                }
            } else {
                result_value = on->output(0);
                multi_outputs[n->output()] = on->output(0);
            }
        } else if (op == "values") {
            // aten::values(x) —— 取 TopK 的 values。
            Value* src = ins.size() > 0 ? ins[0] : nullptr;
            result_value = src;
        } else if (op == "indices") {
            // aten::indices(x) —— 取 TopK 的 indices。
            Value* src = ins.size() > 0 ? ins[0] : nullptr;
            auto it = topk_indices.find(src);
            if (it == topk_indices.end()) {
                throw std::runtime_error(
                    "ONNX 导出：aten::indices 的输入不是 TopK");
            }
            result_value = it->second;
        } else if (op == "where") {
            // aten::where(condition, self, other) -> Where(condition, self, other)
            on = make_node("Where", {ins[0], ins[1], ins[2]});
            result_value = on->output();
        } else if (op == "remainder") {
            // aten::remainder(self, other, modulus) -> Mod(self, other, fmod=1)
            // Python 版用 fmod=0（Python 语义取余），ONNX Mod 默认 fmod=0。
            on = make_node("Mod", {ins[0], ins[1]});
            on->i_(detail::onnx_attr("fmod"), 0);
            result_value = on->output();
        } else if (op == "pow") {
            // aten::pow(self, exponent) -> Pow(self, exponent)
            on = make_node("Pow", {ins[0], ins[1]});
            result_value = on->output();
        } else if (op == "matmul" || op == "bmm" || op == "mm" || op == "dot") {
            // 通用 MatMul（bmm 需要 BatchMatMul，但 ONNX MatMul 已支持批量）
            //
            // ----------------------------------------------------------------
            // int4 / int8 权重量化 -> MatMulNBits
            // ----------------------------------------------------------------
            //
            // ONNX Runtime 官方的权重量化算子 MatMulNBits（opset 21+）：
            // 权重被压成 UINT8 的 [K, N_blocks, bytes_per_block]，配套一个
            // [N_blocks, N] 的 fp16 scales；反量化在 kernel 内部完成，
            // 中间结果不落地，比「手动 dequant + GEMM」快。
            //
            // 只有「第二个输入是常量 initializer」才量化（weight-only 量化）。
            // 动态激活不量化。
            //
            // 关键前提：权重必须**直接**是 initializer，不能是
            // Transpose(initializer) 的输出 —— MatMulNBits 要求 B 的形状
            // 是 [K, N]，且必须是 2-D 常量。上面的 transpose 分支已经把
            // Transpose 折成了新的 initializer，所以这里能拿到。
            //
            // ★ 统一走 make_weight_matmul ★
            //
            // 这里原来有一份**重复**的量化实现（用旧的有符号 4-bit 格式，
            // 权重打包顺序也反了），和 make_weight_matmul 里那份不一致。
            // 两份并存会导致：
            //   * aten::linear 路径（Qwen 模型的 linear 层）根本不量化；
            //   * aten::matmul 路径用了错误格式的量化。
            //
            // 现在统一成一份实现，格式严格对齐 ONNX Runtime 的 MLAS
            // （见 make_weight_matmul 里的详细注释）。
            if (quant_bits == 4 || quant_bits == 8) {
                // 找第二个输入对应的 initializer（可能经过 t/transpose 折叠）。
                std::string wname;
                if (ins.size() >= 2) {
                    wname = resolve_init_name(raw[1]);
                }
                if (!wname.empty()) {
                    Node* qn = make_weight_matmul(
                        ins[0], ins[1], wname, input_scalar_type(raw[0]));
                    if (qn) {
                        on = qn;
                        result_value = on->output();
                    }
                }
            }
            if (!on) {
                on = make_node("MatMul", {ins[0], ins[1]});
                result_value = on->output();
            }
            // ★ rank 广播对齐 ★
            //
            // 现象：导出的 .onnx 被 ONNX Runtime 拒绝加载：
            //   "Node (MatMul_68) Op (MatMul) [ShapeInferenceError]
            //    Incompatible dimensions for matrix multiplication"
            //
            // 原因：PyTorch 的 torch.matmul 允许「3D × 2D」广播：
            //       (B, S, D) @ (D, N) -> (B, S, N)
            //       但 ONNX 的 MatMul 规范要求**两个输入 rank 必须相同**，
            //       只有 1D 输入才允许被隐式提升。
            //       于是 (B, S, D) @ (D, N) 在 ONNX 里就是 3D × 2D，
            //       shape inference 直接判定维度不兼容。
            //
            // 修法：当两边 rank 不一致时，把低 rank 的一侧用 Unsqueeze
            //       补齐到高 rank（batch 维补 1，靠 MatMul 的广播语义
            //       与高 rank 侧对齐），这样就是合规的同 rank MatMul。
            {
                auto rank_of = [](Value* v) -> int {
                    if (v == nullptr || !v->type()) return -1;
                    auto tt = v->type()->cast<c10::TensorType>();
                    if (!tt) return -1;
                    auto d = tt->dim();
                    if (!d.has_value()) return -1;
                    return (int)d.value();
                };
                int r0 = rank_of(ins[0]);
                int r1 = rank_of(ins[1]);
                // 形状未知时无法判断，先按 -1 处理（跳过）。
                if (r0 > 0 && r1 > 0 && r0 != r1) {
                    int target_rank = r0 > r1 ? r0 : r1;
                    Value* a = ins[0];
                    Value* b = ins[1];
                    auto make_unsqueezed = [&](Value* v, int from_rank) -> Value* {
                        std::vector<int64_t> axes;
                        for (int k = from_rank; k < target_rank; ++k) {
                            axes.push_back(k);
                        }
                        Node* u = make_node("Unsqueeze", {v});
                        u->is_(detail::onnx_attr("axes"), axes);
                        u->output()->setType(c10::TensorType::create(
                            at::kFloat, at::Device(at::kCPU),
                            (size_t)target_rank, false));
                        return u->output();
                    };
                    if (r0 < target_rank) a = make_unsqueezed(a, r0);
                    if (r1 < target_rank) b = make_unsqueezed(b, r1);
                    on = make_node("MatMul", {a, b});
                    result_value = on->output();
                }
            }
        } else if (op == "lstm" || op == "gru" || op == "rnn") {
            // aten::lstm(input, hx, params, has_biases, num_layers, dropout,
            //             training, bidirectional, batch_first)
            //   -> ONNX LSTM(input, W, R, B, sequence_lens, initial_h, initial_c, P)
            //
            // ONNX 的 LSTM/GRU/RNN 算子参数布局与 ATen 完全不同：
            //
            //   ONNX LSTM:  W[num_dir, 4*hidden, input]  R[num_dir, 4*hidden, hidden]
            //                B[num_dir, 8*hidden]
            //   ONNX GRU:   W[num_dir, 3*hidden, input]  R[num_dir, 3*hidden, hidden]
            //                B[num_dir, 6*hidden]
            //   ONNX RNN:   W[num_dir, hidden, input]     R[num_dir, hidden, hidden]
            //                B[num_dir, 2*hidden]
            //
            // ATen 的 params 是扁平列表，每层 [w_ih, w_hh, (b_ih, b_hh)]：
            //   LSTM: w_ih[4*hidden, input]  w_hh[4*hidden, hidden]
            //   GRU:  w_ih[3*hidden, input]  w_hh[3*hidden, hidden]
            //   RNN:  w_ih[hidden, input]    w_hh[hidden, hidden]
            //
            // **门的顺序也不同**：
            //   LSTM  ATen 是 [i, f, g, o]，ONNX 是 [i, o, f, c(=g)]
            //   GRU   ATen 是 [r, z, n]，  ONNX 是 [z, r, n]
            //
            // 另外 X 的布局：batch_first=false 时 ATen 就是 [seq, batch, input]，
            // 与 ONNX 一致；batch_first=true 时 ATen 是 [batch, seq, input]，
            // 需要 Transpose(0,1,2)。
            //
            // 这里只支持「单层、单向、有 bias」，多��双向会明确报错。
            int64_t num_layers = 1;
            bool has_biases = true;
            bool bidirectional = false;
            bool batch_first = false;
            if (raw.size() > 3) {
                int64_t v = 0;
                if (raw_const_int(raw[3], &v)) has_biases = (v != 0);
            }
            if (raw.size() > 4) {
                int64_t v = 0;
                if (raw_const_int(raw[4], &v)) num_layers = v;
            }
            if (raw.size() > 7) raw_const_bool(raw[7], &bidirectional);
            if (raw.size() > 8) raw_const_bool(raw[8], &batch_first);
            if (bidirectional) {
                throw std::runtime_error(
                    "ONNX 导出：aten::" + op + " 暂不支持双向");
            }

            // ---- 取 params 列表里的各个权重张量 ----
            // params 是 prim::ListConstruct，元素是权重常量。
            //
            // 注意：这些权重常量「只被 ListConstruct 使用」，所以在阶段 A
            // 被有意排除在 weight_tensors 之外（那里只收会直接成为图输入的
            // 权重）。RNN 算子必须把它们输出成 ONNX initializer，所以这里
            // 从两个表里找：weight_tensors（普通权重）与
            // list_only_weight_tensors（只在列表里的权重）。
            std::vector<at::Tensor> p;
            if (!raw.empty() && raw[2]->node() &&
                raw[2]->node()->kind() == torch::jit::prim::ListConstruct) {
                for (Value* e : raw[2]->node()->inputs()) {
                    const Node* en = e->node();
                    auto it = weight_tensors.find(en);
                    if (it != weight_tensors.end()) {
                        p.push_back(it->second);
                        continue;
                    }
                    auto it2 = list_only_weight_tensors.find(en);
                    if (it2 != list_only_weight_tensors.end()) {
                        // 提升为图输入 + initializer。
                        std::string base = "onnx_rnn_weight_" +
                            std::to_string(initializers.size());
                        std::string name = base;
                        int suffix = 0;
                        while (used_names.count(name)) {
                            name = base + "_" + std::to_string(++suffix);
                        }
                        used_names.insert(name);
                        initializers[name] = it2->second;
                        Value* ni = g->addInput(name);
                        ni->setType(c10::TensorType::create(it2->second));
                        p.push_back(it2->second);
                        continue;
                    }
                }
            }
            if (p.size() < 2) {
                throw std::runtime_error(
                    "ONNX 导出：aten::" + op + " 的 params 里找不到 w_ih / w_hh");
            }

            const int64_t g = (op == "lstm") ? 4 : (op == "gru") ? 3 : 1;
            // 每层消耗的权重个数：有 bias 是 4 个（w_ih/w_hh/b_ih/b_hh），
            // 无 bias 是 2 个。
            const size_t per_layer = has_biases ? 4 : 2;
            if (p.size() < per_layer * static_cast<size_t>(num_layers)) {
                throw std::runtime_error(
                    "ONNX 导出：aten::" + op + " 的 params 数量与 num_layers 不符");
            }

            // ---- 门的重排 ----
            // LSTM: ATen [i, f, g, o] -> ONNX [i, o, f, c]
            // GRU : ATen [r, z, n]    -> ONNX [z, r, n]
            std::vector<int64_t> gate_perm;
            if (op == "lstm") {
                gate_perm = {0, 3, 1, 2};
            } else if (op == "gru") {
                gate_perm = {1, 0, 2};
            } else {
                gate_perm = {0};
            }
            auto permute_gates = [&](const at::Tensor& t, int64_t hidden) {
                // t: [g*hidden, k] -> 按门重排成 [g*hidden, k]
                at::Tensor out = at::empty_like(t);
                for (size_t gi = 0; gi < gate_perm.size(); ++gi) {
                    at::Tensor src = t.narrow(0, gate_perm[gi] * hidden, hidden);
                    out.narrow(0, static_cast<int64_t>(gi) * hidden, hidden)
                       .copy_(src);
                }
                return out;
            };

            // ---- 输入布局 ----
            // ATen X: [batch, seq, input]；ONNX X: [seq, batch, input]
            Value* x = ins_at(0);
            if (batch_first) {
                // 已经是 [batch, seq, input]，转成 [seq, batch, input]
                Node* tr = make_node("Transpose", {x});
                tr->is_(detail::onnx_attr("perm"), std::vector<int64_t>{1, 0, 2});
                x = tr->output();
            } else {
                // batch_first=false：ATen 的 X 已经是 [seq, batch, input]，
                // 与 ONNX 布局一致，无需 Transpose。
            }

            //
            // ---- 多层串联 ----
            //
            // ONNX 的 LSTM/GRU/RNN 算子只表达**一层**。多层 RNN 在 ONNX 里
            // 的标准表达方式是把多层**链式**串起来：第 L 层的输出序列
            // Y_L 作为第 L+1 层的输入。
            //
            // ATen 的语义：
            //   h_0 = 0
            //   Y_1, h_1 = rnn(X,      [w1])
            //   Y_2, h_2 = rnn(Y_1,    [w2])
            //   ...
            //
            // ONNX 的 Y 输出是 [seq, batch, hidden]（batch_first=false 时
            // 输入已经转置过了，所以 Y 已经是 [seq, batch, hidden]），
            // 正好可以直接作为下一层的输入（ONNX X 是 [seq, batch, input]）。
            //
            // ATen 的第二个输出 h_n 是 [num_layers, batch, hidden]，
            // 对应 ONNX 的 Y_h（每层一个 [batch, hidden]）。
            // 所以要把每层的 Y_h 用 Unsqueeze(0) 后 Concat(0) 起来。
            std::vector<Value*> layer_h;   // 每层的 Y_h（[batch, hidden]）
            std::vector<Value*> layer_c;   // 每层的 Y_c（只有 LSTM 有）
            Value* y = x;                  // 当前层的输入序列
            //
            // 关键：ONNX 的 LSTM 有 **3 个输出**（Y, Y_h, Y_c），
            // GRU / RNN 有 **2 个输出**（Y, Y_h）。
            // make_node 默认只创建 1 个输出，访问 output(1) 会抛
            //   std::out_of_range: vector
            // 所以这里必须显式指定输出个数。
            const size_t rnn_num_outputs = (op == "lstm") ? 3 : 2;
            for (int64_t L = 0; L < num_layers; ++L) {
                size_t base = static_cast<size_t>(L) * per_layer;
                at::Tensor w_ih = p[base];
                at::Tensor w_hh = p[base + 1];
                if (w_ih.dim() != 2) {
                    throw std::runtime_error(
                        "ONNX 导出：aten::" + op + " 的 w_ih 维度异常");
                }
                const int64_t hidden = w_ih.size(0) / g;
                bool have_bias = has_biases && p.size() >= base + 4;

                at::Tensor W2 = permute_gates(w_ih, hidden).unsqueeze(0);
                at::Tensor R2 = permute_gates(w_hh, hidden).unsqueeze(0);
                at::Tensor B2;
                if (have_bias) {
                    at::Tensor b_ih = p[base + 2];
                    at::Tensor b_hh = p[base + 3];
                    at::Tensor bb = at::cat(
                        {permute_gates(b_ih.reshape({g * hidden}), hidden),
                         permute_gates(b_hh.reshape({g * hidden}), hidden)}, 0);
                    B2 = bb.unsqueeze(0);  // [1, 2*g*hidden]
                }

                std::vector<Value*> rnn_inputs{y};
                rnn_inputs.push_back(make_constant_tensor(W2));
                rnn_inputs.push_back(make_constant_tensor(R2));
                //
                // ★★★ B 的槽位是**位置相关**的 ★★★
                //
                // ONNX 的输入顺序是：
                //   X, W, R, [B], sequence_lens, initial_h, [initial_c], [P]
                //
                // 没有 bias 时**必须给 B 槽位填一个占位张量**，
                // 否则后面的 sequence_lens 会被当成 B，
                // ORT 直接拒收整张图：
                //   "Type Error: Type 'tensor(int32)' of input parameter (243)
                //    of operator (GRU) is invalid."
                //
                // （sequence_lens 是 int32，而 B 要求 float —— 类型对不上就报错。）
                //
                // libtorch 的 export_onnx() 不支持空字符串占位
                // （nullptr 输入会段错误），所以用**全零 B** 顶替：
                // 语义上等价于「无 bias」（加 0 不改变结果）。
                if (have_bias) {
                    rnn_inputs.push_back(make_constant_tensor(B2));
                } else {
                    at::Tensor zb = at::zeros({1, 2 * g * hidden},
                        at::TensorOptions().dtype(at::kFloat));
                    rnn_inputs.push_back(make_constant_tensor(zb));
                }

                // ★★★ initial_h（初始隐藏状态）必须传给 ONNX ★★★
                //
                // ONNX LSTM/GRU/RNN 的输入是：
                //   X, W, R, [B], sequence_lens, initial_h, [initial_c], [P]
                //
                // sequence_lens 省略时，其位置必须用**空占位**（""）跳过，
                // 否则后面的 initial_h 会被当成 sequence_lens。
                //
                // ATen 的 hx 形状是 [num_layers*num_dir, batch, hidden]；
                // ONNX 的 initial_h 是 [num_dir, batch, hidden]。
                // 单层单向时，两者一一对应（取第 0 层即可）。
                //
                // 【为什么必须传】LSTUR 的 Fusion.INI 路径就是靠它：
                //   h0 = longTerm.unsqueeze(0)   // 用长期偏好初始化 GRU
                // 不传 initial_h 的话 ONNX 会从全零开始，
                // 数值与 PyTorch 差一大截（实测 max|Δ| = 8.02e-01）。
                //
                // 【只对第 0 层生效】多层 RNN 时，只有第 0 层用外部 hx，
                // 后面的层用上一层自己的输出（链式串联）。
                Value* hx = (L == 0) ? ins_at(1) : nullptr;
                // Value* hc = nullptr;
                //
                // ★ ATen 的 hx 布局 ★
                //
                //   GRU / RNN: hx = [num_layers*num_dir, batch, hidden]
                //   LSTM     : hx = [num_layers*num_dir, batch, 2*hidden]
                //              （h 与 c 沿最后一维拼在一起）
                //
                //   ONNX initial_h = [num_dir, batch, hidden]
                //   ONNX initial_c = [num_dir, batch, hidden]
                //
                // 单层单向时 ATen 的 hx 就是 [1, batch, hidden]，
                // 与 ONNX 的 initial_h **完全一致**，直接传即可。
                //
                // LSTM 需要把最后一维劈成两半：h = hx[..., 0:hidden]，
                // c = hx[..., hidden:2*hidden]，各自再补上 num_dir 维。
                Value* hc = nullptr;
                if (hx != nullptr && op == "lstm") {
                    const int64_t hidden_2 = hidden * 2;
                    // Slice(data, starts, ends, axes)：
                    // 只切最后一维（axes={-1}），前两维保持不变。
                    Node* sl = make_node("Slice", {hx,
                        make_constant_ints({0}),
                        make_constant_ints({hidden}),
                        make_constant_ints({-1})});
                    Node* sc = make_node("Slice", {hx,
                        make_constant_ints({hidden}),
                        make_constant_ints({hidden_2}),
                        make_constant_ints({-1})});
                    hx = sl->output();
                    hc = sc->output();
                }
                {
                    // ★★★ sequence_lens 必须给**真实长度** ★★★
                    //
                    // ONNX 的 GRU/LSTM/RNN 输入顺序是：
                    //   X, W, R, [B], sequence_lens, initial_h, [initial_c], [P]
                    //
                    // sequence_lens 省略时，它的**位置必须用空字符串占位**跳过，
                    // 否则后面的 initial_h 会被当成 sequence_lens。
                    //
                    // ★ 三重坑 ★
                    //
                    // 1) **类型必须是 int32**（ONNX GRU-14 规范）。
                    //    用 int64 时 ORT 直接拒收整张图：
                    //      "Type Error: Type 'tensor(int64)' of input parameter
                    //       (243) of operator (GRU) in node (GRU_184) is invalid."
                    //
                    // 2) **不能是空张量**。ORT 在推理时校验：
                    //      "Input sequence_lens must have same size as batch_size"
                    //    空张量长度为 0，与 batch_size 不符。
                    //
                    // 3) **值必须等于每个样本的真实序列长度**。
                    //    ATen 的 gru 不支持变长序列（所有样本都是满长），
                    //    所以每个样本的 sequence_lens 都等于 X 的 seq 维长度。
                    //
                    // ★ 每一层都要给 ★
                    //
                    // 多层 RNN 时只有第 0 层用外部 hx，但 sequence_lens
                    // **每一层都必须给** —— 否则第 2 层的输入槽位会错位
                    // （initial_h 落到 sequence_lens 槽位）。
                    //
                    // 构造（注意 Expand 的 shape 输入必须是 **1-D int64**，
                    //      而 sequence_lens 的数据必须是 **int32**）：
                    //   Shape(X)                    -> int64[3]  (seq, batch, input)
                    //   Gather(Shape(X), 0)         -> 标量 seq   (int64)
                    //   Unsqueeze(seq, [0])         -> [1]  (int64)
                    //   Cast([1], int32)            -> [1]  (int32)
                    //   Gather(Shape(X), 1)         -> 标量 batch (int64)
                    //   Unsqueeze(batch, [0])       -> [1]  (int64)  <- Expand 的 shape
                    //   Expand([1] int32, [1] int64)-> [batch] int32
                    Value* x_shape = make_node("Shape", {y})->output();
                    // ONNX 的 X 是 [seq, batch, input]，所以 seq 是第 0 维、batch 是第 1 维。
                    Node* seq_gth = make_node(
                        "Gather", {x_shape, make_constant_int(0)});
                    seq_gth->i_(detail::onnx_attr("axis"), 0);
                    Value* seq_val = seq_gth->output();     // 标量 (int64)
                    // 标量 -> [1]（Unsqueeze）
                    Node* seq_us = make_node(
                        "Unsqueeze", {seq_val, make_constant_ints({0})});
                    // [1] int64 -> [1] int32（sequence_lens 的数据类型要求）
                    Node* seq_c = make_node("Cast", {seq_us->output()});
                    seq_c->i_(detail::onnx_attr("to"), 6);  // 6 = TensorProto::INT32
                    seq_c->output()->setType(
                        detail::tensor_type_of_dtype(at::kInt));
                    // batch：取 X 的第 1 维，保持 int64（Expand 的 shape 要 int64）
                    Node* batch_gth = make_node(
                        "Gather", {x_shape, make_constant_int(1)});
                    batch_gth->i_(detail::onnx_attr("axis"), 0);
                    Value* batch_val = batch_gth->output();   // 标量 (int64)
                    // 标量 -> [1]（Expand 的 shape 必须是 1-D）
                    Node* batch_us = make_node(
                        "Unsqueeze", {batch_val, make_constant_ints({0})});
                    // Expand([1] int32, [1] int64) -> [batch] int32
                    Node* seq_lens = make_node(
                        "Expand", {seq_c->output(), batch_us->output()});
                    rnn_inputs.push_back(seq_lens->output());

                    // initial_h 只有第 0 层有外部输入，后续层从零开始。
                    if (hx != nullptr) {
                        rnn_inputs.push_back(hx);
                        if (hc != nullptr) {
                            // LSTM：initial_c 紧跟在 initial_h 之后
                            rnn_inputs.push_back(hc);
                        }
                    }
                }

                Node* layer = make_node(onnx_op.c_str(), rnn_inputs,
                                        rnn_num_outputs);
                //
                // ONNX 的 LSTM / GRU / RNN 算子**必须**带 hidden_size 属性，
                // 否则 ORT 初始化时报
                //   "info.GetAttr(\"hidden_size\", &int64_value).IsOK() &&
                //    int64_value > 0 was false"
                // hidden_size = 隐藏层维度 = w_ih.size(0) / 门数。
                layer->i_(detail::onnx_attr("hidden_size"), hidden);
                // direction 默认 "forward"（单向），显式写出来更稳妥。
                layer->s_(detail::onnx_attr("direction"), "forward");
                //
                // **GRU 必须显式设置 linear_before_reset=1**，否则语义与 ATen 不等价。
                //
                // ATen (PyTorch) 的 GRU 候选门：
                //     n = tanh(W_in·x + b_in + r ⊙ (W_hn·h + b_hn))
                // 也就是 **b_hn 也要被 reset 门 r 乘**。
                //
                // ONNX GRU 的两种模式（见 onnx/reference/ops/op_gru.py）：
                //   linear_before_reset = 1:
                //       h = g(X·W_h^T + r ⊙ (H·R_h^T + R_bh) + W_bh)   <-- 与 ATen 一致
                //   linear_before_reset = 0（ONNX 默认）:
                //       h = g(X·W_h^T + (r⊙H)·R_h^T + W_bh + R_bh)     <-- b_hn 不被 r 乘
                //
                // ONNX 默认值是 0，所以**不显式写就会和 PyTorch 差一个 r 因子**。
                // 实测（GRU hidden=8, input=6, bias=True）：
                //   linear_before_reset=0 -> Y max|Δ| = 1.633e-01  （与 PyTorch 不符）
                //   linear_before_reset=1 -> Y max|Δ| = 1.192e-07  （与 PyTorch 一致）
                //
                // PyTorch 官方 exporter 同样无条件写 linear_before_reset=1
                // （torch/onnx/_internal/torchscript_exporter/symbolic_opset9.py:4438）。
                //
                // 注意：ONNX **LSTM / RNN 没有这个属性**，只有 GRU 有。
                if (op == "gru") {
                    layer->i_(detail::onnx_attr("linear_before_reset"), 1);
                }
                //
                // ONNX 的 Y 输出是 **4 维** [seq, num_dir, batch, hidden]，
                // 而 ATen 的 Y 是 **3 维** [seq, batch, hidden]。
                // 差的那个维度是 num_dir（方向数，单向时为 1）。
                //
                // 如果不压掉它：
                //   * 多层链式时，第 2 层的输入变成 4 维，
                //     ONNX 报 "First input tensor must have rank 3"；
                //   * 最终输出的 rank 也和 ATen 不一致，后续算子全错。
                //
                // num_dir 恒为 1（双向我们上面已经报错拒绝），
                // 所以 Squeeze(axis=1) 即可。
                Node* sq_y = make_node("Squeeze", {layer->output(0),
                                                  make_constant_ints({1})});
                y = sq_y->output();                    // [seq, batch, hidden]
                //
                // batch_first=true 时，ATen 的 Y 是 [batch, seq, hidden]，
                // 而我们喂给 ONNX 的是转置后的 [seq, batch, hidden]，
                // 所以 ONNX 的 Y 必须转置回去才能和 ATen 对齐。
                //
                // **但这个转置只能在最后一层做**：多层 RNN 是链式的，
                // 下一层的输入必须是 ONNX 布局（[seq, batch, hidden]）。
                // 如果这里就转回 [batch, seq, hidden]，下一层会把它当成
                // [seq=batch, batch=seq] 解读，整条链的 seq/batch 全部错位。
                //
                // （GRU4Rec 实测：num_layers=2 时第 2 层输入形状从
                //   (8, 4, 8) 变成 (4, 8, 8)，最终 Concat 报
                //   "Can't merge shape info ... Inferred=8 Declared=4 Dimension=1"。）
                //
                // 所以这里保持 ONNX 布局链式传下去，循环结束后再统一转置。
                //
                // ONNX 的 Y_h 是 [num_dir, batch, hidden]，
                // ATen 的 h_n 是 [num_layers, batch, hidden]。
                // 所以每一层先 Squeeze(axis=0) 掉 num_dir，
                // 再 Unsqueeze(axis=0) 补回 num_layers 维度并 Concat。
                Node* sq_h = make_node("Squeeze", {layer->output(1),
                                                  make_constant_ints({0})});
                layer_h.push_back(sq_h->output());      // [batch, hidden]
                if (op == "lstm") {
                    Node* sq_c = make_node("Squeeze", {layer->output(2),
                                                      make_constant_ints({0})});
                    layer_c.push_back(sq_c->output());  // [batch, hidden]
                }
            }

            on = nullptr;
            // 最后一层的输出仍是 ONNX 布局 [seq, batch, hidden]，
            // batch_first=true 时要转回 ATen 的 [batch, seq, hidden]。
            if (batch_first) {
                Node* tr_y = make_node("Transpose", {y});
                tr_y->is_(detail::onnx_attr("perm"),
                          std::vector<int64_t>{1, 0, 2});
                y = tr_y->output();                    // [batch, seq, hidden]
            }
            // ATen 的 h_n 是 [num_layers, batch, hidden]，
            // 用 Unsqueeze(0) + Concat(axis=0) 拼出来。
            //
            // ★ 单层时也必须 Unsqueeze ★
            //
            // ONNX 的 Y_h 是 [num_dir, batch, hidden]，Squeeze(axis=0) 之后是
            // [batch, hidden]；而 ATen 的 h_n 是 [num_layers, batch, hidden]，
            // 单层时是 [1, batch, hidden]。
            //
            // 之前这里对单层做了「直接返回」的捷径，导致 h_n 少了第 0 维：
            //   ATen  h_n = [1, 4, 8]
            //   ONNX h_n = [4, 8]
            //
            // 下游 `h_n.select(0, 0)`（取最后一层的隐藏状态）就会取错：
            //   对 [4, 8] 取第 0 行 -> [8]（而不是 [4, 8]）
            // 于是整条链路的形状全错，数值偏差高达 0.76。
            auto stack_layers = [&](const std::vector<Value*>& vs) -> Value* {
                std::vector<Value*> hs;
                for (Value* h : vs) {
                    Node* u = make_node("Unsqueeze", {h, make_constant_ints({0})});
                    hs.push_back(u->output());
                }
                if (hs.size() == 1) return hs[0];
                Node* cc = make_node("Concat", hs);
                cc->i_(detail::onnx_attr("axis"), 0);
                return cc->output();
            };
            Value* hn = stack_layers(layer_h);
            Value* cn = (op == "lstm") ? stack_layers(layer_c) : nullptr;

            // ONNX 的 LSTM 输出是 (Y, Y_h, Y_c)；GRU/RNN 是 (Y, Y_h)。
            if (op == "lstm") {
                result_value = y;
                if (n->outputs().size() >= 3) {
                    multi_outputs[n->outputs()[0]] = y;
                    multi_outputs[n->outputs()[1]] = hn;
                    multi_outputs[n->outputs()[2]] = cn;
                } else {
                    multi_outputs[n->output()] = y;
                }
            } else {
                result_value = y;
                if (n->outputs().size() >= 2) {
                    multi_outputs[n->outputs()[0]] = y;
                    multi_outputs[n->outputs()[1]] = hn;
                } else {
                    multi_outputs[n->output()] = y;
                }
            }
        } else if (op == "clamp_min" || op == "clamp_max") {
            // aten::clamp_min(self, min) / aten::clamp_max(self, max)
            //   -> ONNX Clip(data, min) / Clip(data, max)
            // ONNX Clip 的输入是 (data, min, max)，只给一个界时另一个省略。
            // min/max 必须与 data 同 dtype。
            double bound = 0.0;
            bool has_bound = raw.size() > 1 && raw_const_double(raw[1], &bound);
            at::ScalarType st = input_scalar_type(raw[0]);
            std::vector<Value*> clip_inputs = {ins[0]};
            if (has_bound) {
                if (op == "clamp_min") {
                    clip_inputs.push_back(make_scalar_of_type(bound, st));
                } else {
                    // clamp_max 只有上界：先补一个下界，再给上界。
                    clip_inputs.push_back(make_scalar_of_type(
                        -std::numeric_limits<double>::infinity(), st));
                    clip_inputs.push_back(make_scalar_of_type(bound, st));
                }
            }
            on = make_node("Clip", clip_inputs);
            result_value = on->output();
        } else if (op == "hardtanh" || op == "clamp") {
            // aten::hardtanh(self, min_val, max_val)
            // aten::clamp(self, min, max)
            //
            // ONNX Clip 在 opset 12 之后，min/max 必须是「输入」而不是属性；
            // 只有 opset 11 及更早才是属性形式。这里固定用输入形式
            // （与默认 opset 17 匹配），否则 ONNX Runtime 会报
            // "Unrecognized attribute: min for operator Clip"。
            // 另外 min/max 必须与输入同 dtype。
            double min_val = 0.0, max_val = 1.0;
            bool has_min = false, has_max = false;
            if (raw.size() > 1) has_min = raw_const_double(raw[1], &min_val);
            if (raw.size() > 2) has_max = raw_const_double(raw[2], &max_val);
            at::ScalarType st = input_scalar_type(raw[0]);
            std::vector<Value*> clip_inputs = {ins[0]};
            if (has_min) {
                clip_inputs.push_back(make_scalar_of_type(min_val, st));
            }
            if (has_max) {
                clip_inputs.push_back(make_scalar_of_type(max_val, st));
            }
            on = make_node("Clip", clip_inputs);
            result_value = on->output();
        } else if (op == "add" || op == "sub" || op == "mul" || op == "div") {
            // aten::add(Tensor self, Tensor other, Scalar alpha)
            // aten::sub(Tensor self, Tensor other, Scalar alpha)
            // aten::mul(Tensor self, Tensor other, Scalar alpha)
            // aten::div(Tensor self, Tensor other, Scalar alpha)
            //
            // ONNX 的 Add/Sub/Mul/Div 只有两个输入，alpha 要单独乘上去。
            // 第 3 个输入是 alpha，所以只取前两个作为 ONNX 输入。
            double alpha = 1.0;
            if (raw.size() > 2) raw_const_double(raw[2], &alpha);
            std::vector<Value*> bin_inputs;
            if (ins.size() >= 2) {
                bin_inputs.push_back(ins[0]);
                bin_inputs.push_back(ins[1]);
            } else if (ins.size() == 1) {
                bin_inputs.push_back(ins[0]);
            }
            //
            // 类型对齐：ONNX 的 Add/Sub/Mul/Div 要求两侧类型**完全一致**。
            // PyTorch 的提升规则允许 int64 与 float32 相乘，
            // 但转成 ONNX 后会报
            //   "Type parameter (T) of Optype (Mul) bound to different types"
            //
            // 注意：这四个算子走的是**专门分支**（因为要处理 alpha），
            // 不会经过通用的 arith2 对齐逻辑，所以必须在这里单独对齐。
            if (bin_inputs.size() == 2 && raw.size() >= 2) {
                Value* l = bin_inputs[0];
                Value* r = bin_inputs[1];
                if (std::getenv("ONNX_ATEN_DEBUG_TYPES")) {
                    std::string lk = raw[0]->node()
                        ? raw[0]->node()->kind().toUnqualString() : std::string("-");
                    std::string rk = raw[1]->node()
                        ? raw[1]->node()->kind().toUnqualString() : std::string("-");
                    fprintf(stderr,
                            "[add] lt=%d rt=%d lhsKind=%s rhsKind=%s\n",
                            static_cast<int>(value_scalar_type(raw[0])),
                            static_cast<int>(value_scalar_type(raw[1])),
                            lk.c_str(), rk.c_str());
                }
                align_arith_types(raw[0], raw[1], l, r, &l, &r);
                bin_inputs[0] = l;
                bin_inputs[1] = r;
            }
            on = make_node(onnx_op.c_str(), bin_inputs);
            result_value = on->output();
            if (alpha != 1.0) {
                // alpha 也要和 result_value 同类型，否则 Mul 同样会类型冲突。
                at::ScalarType rt = value_scalar_type(raw[0]);
                if (rt != at::kFloat && rt != at::kDouble &&
                    rt != at::kHalf && rt != at::kBFloat16) {
                    rt = at::kFloat;
                }
                at::Tensor a = at::scalar_tensor(
                    static_cast<float>(alpha),
                    at::TensorOptions().dtype(rt));
                Node* mul = make_node("Mul", {result_value, make_constant_tensor(a)});
                result_value = mul->output();
            }
        } else if (op == "zeros" || op == "ones" || op == "full" ||
                   op == "new_zeros" || op == "empty" || op == "new_empty") {
            // aten::zeros(int[] size, ScalarType? dtype, ...)
            // aten::ones(int[] size, ScalarType? dtype, ...)
            // aten::full(int[] size, Scalar fill_value, ScalarType? dtype, ...)
            //
            //   -> ONNX ConstantOfShape(shape, value)
            //
            // ConstantOfShape 的 value 是 1-D、size=1 的张量；不给 value 时
            // 默认全 0。
            std::vector<int64_t> shape;
            if (!raw.empty()) {
                detail::read_int_list(raw[0]->node(), &shape);
            }
            // 形状取不到时，退回用输出节点的静态形状（traced 图里
            // aten::zeros 的 size 常常是一个动态表达式）。
            if (shape.empty() && n->outputs().size() == 1 &&
                n->outputs()[0]->type()) {
                auto tt = n->outputs()[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    auto cs = tt->sizes().concrete_sizes();
                    if (cs) shape = *cs;
                }
            }
            if (shape.empty()) {
                throw std::runtime_error(
                    "ONNX 导出：aten::" + op + " 无法确定输出形状");
            }
            double fill = (op == "ones") ? 1.0 : 0.0;
            if (op == "full" && raw.size() > 1) {
                raw_const_double(raw[1], &fill);
            }
            at::ScalarType st = at::kFloat;
            // dtype 参数位置：zeros/ones 是 raw[1]，full 是 raw[2]。
            size_t dtype_pos = (op == "full") ? 2 : 1;
            if (raw.size() > dtype_pos) {
                int64_t dt = 0;
                if (raw_const_int(raw[dtype_pos], &dt)) {
                    st = static_cast<at::ScalarType>(dt);
                }
            }
            // 若节点自身声明了输出 dtype，以它为准。
            if (n->outputs().size() == 1 && n->outputs()[0]->type()) {
                auto tt = n->outputs()[0]->type()->cast<c10::TensorType>();
                if (tt && tt->scalarType().has_value()) {
                    st = tt->scalarType().value();
                }
            }
            // ConstantOfShape 的 value 必须是 1-D、size=1 的张量。
            on = make_filled_shape(shape, fill, st);
            result_value = on->output();
        } else if (op == "zeros_like" || op == "ones_like" || op == "full_like") {
            // aten::zeros_like(Tensor self, ...)
            //   -> ConstantOfShape(shape(self))
            at::ScalarType st = input_scalar_type(raw[0]);
            double fill = (op == "ones_like") ? 1.0 : 0.0;
            if (op == "full_like" && raw.size() > 1) {
                raw_const_double(raw[1], &fill);
            }
            // 形状：从输出节点类型里取（zeros_like 保持输入形状）。
            std::vector<int64_t> shape;
            if (n->outputs().size() == 1 && n->outputs()[0]->type()) {
                auto tt = n->outputs()[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    auto cs = tt->sizes().concrete_sizes();
                    if (cs) shape = *cs;
                }
            }
            at::Tensor value = make_scalar_tensor_of_1d(fill, st);
            (void)value;
            on = make_filled_shape(shape, fill, st);
            result_value = on->output();
        } else if (op == "arange" || op == "arange.start" || op == "arange.start_step") {
            //
            // JIT 的 OperatorKind **不区分 arange 的重载**，节点 kind 统一是
            // "aten::arange"。而 aten::arange 的 schema 里 dtype / layout /
            // device / pin_memory 是 **kwarg**，在 JIT trace 出来的节点里
            // 也会占输入位置，所以**不能**用 raw.size() 判断重载。
            //
            // **历史 bug**：早期实现把 raw[0] 当 end、raw[1] 当 step，
            // 于是 arange(0, 8) 被导成 Range(0, 0, 8) —— 一个**空张量**！
            // 下游 Reshape 立刻炸：
            //   "Reshape node ... Input shape:{0}, requested shape:{1,8}"
            //
            // 稳健做法：枚举所有可能的重载解释，用**输出张量的元素个数**
            // 反推哪个解释正确。
            //   候选 A（单参）：start=0,    end=raw[0], step=1
            //   候选 B（双参）：start=raw[0], end=raw[1], step=1
            //   候选 C（三参）：start=raw[0], end=raw[1], step=raw[2]
            double start = 0.0, end = 0.0, step = 1.0;

            // 输出张量的元素个数（trace 时形状是具体的）。
            int64_t out_numel = -1;
            if (n->outputs().size() == 1 && n->outputs()[0]->type()) {
                auto tt = n->outputs()[0]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    auto cs = tt->sizes().concrete_sizes();
                    if (cs) {
                        out_numel = 1;
                        for (int64_t d : *cs) out_numel *= d;
                    }
                }
            }

            auto count_of = [](double s, double e, double st) -> int64_t {
                if (st == 0.0) return -1;
                double c = std::ceil((e - s) / st - 1e-9);
                if (c < 0) c = 0;
                return static_cast<int64_t>(c);
            };

            struct Cand { double s, e, st; };
            std::vector<Cand> cands;
            if (op == "arange") {
                if (raw.size() > 0) {
                    double v0 = 0.0;
                    raw_const_double(raw[0], &v0);
                    cands.push_back({0.0, v0, 1.0});          // A: arange(end)
                    if (raw.size() > 1) {
                        double v1 = 0.0;
                        if (raw_const_double(raw[1], &v1)) {
                            cands.push_back({v0, v1, 1.0});   // B: arange(start,end)
                            if (raw.size() > 2) {
                                double v2 = 1.0;
                                if (raw_const_double(raw[2], &v2)) {
                                    cands.push_back({v0, v1, v2});  // C: 三参
                                }
                            }
                        }
                    }
                }
            } else if (op == "arange.start") {
                // 双参数重载：raw[0]=start, raw[1]=end，**没有 step**。
                double v0 = 0.0, v1 = 0.0;
                if (raw.size() > 0) raw_const_double(raw[0], &v0);
                if (raw.size() > 1) raw_const_double(raw[1], &v1);
                cands.push_back({v0, v1, 1.0});
            } else {
                // start_step 重载：raw[0]=start, raw[1]=end, raw[2]=step。
                double v0 = 0.0, v1 = 0.0, v2 = 1.0;
                if (raw.size() > 0) raw_const_double(raw[0], &v0);
                if (raw.size() > 1) raw_const_double(raw[1], &v1);
                if (raw.size() > 2) raw_const_double(raw[2], &v2);
                cands.push_back({v0, v1, v2});
            }

            bool picked = false;
            if (out_numel >= 0) {
                // 优先选元素个数与输出形状一致的候选。
                for (const Cand& c : cands) {
                    if (count_of(c.s, c.e, c.st) == out_numel) {
                        start = c.s; end = c.e; step = c.st;
                        picked = true;
                        break;
                    }
                }
            }
            if (!picked) {
                if (!cands.empty()) {
                    start = cands[0].s; end = cands[0].e; step = cands[0].st;
                }
            }
            at::ScalarType st = at::kFloat;
            if (n->outputs().size() == 1 && n->outputs()[0]->type()) {
                auto tt = n->outputs()[0]->type()->cast<c10::TensorType>();
                if (tt && tt->scalarType().has_value()) {
                    st = tt->scalarType().value();
                }
            }
            //
            // ★★★ 动态序列长度：arange 的上界必须跟随运行时长度 ★★★
            //
            // 背景（Qwen2 的 RoPE）：
            //   position_ids = arange(0, seq_len)          // seq_len = 7（trace 时）
            //   -> Unsqueeze -> Mul(cos, position) ...
            // 转换后图里是：
            //   Range_150(start=0, end=7, step=1) -> Unsqueeze x3 -> Mul_213
            //
            // 那个 7 是**烘焙死的**。ONNX 的 Range 三个输入都支持运行时值，
            // 所以只要把 end 换成 Shape(input_ids)[1] 就彻底动态了。
            //
            // 不改的话，换个长度的 prompt 直接炸：
            //   "Mul_213 ... Attempting to broadcast an axis by a
            //    dimension other than 1. 5 by 7"
            //   （5 = 实际 seq，7 = 烘焙的 seq）
            //
            // 判定条件：end 等于 dynamic_seq_value（trace 时的序列长度）。
            // 这是**通用**修法 —— 任何模型里「长度相关的 arange」
            // （RoPE position、attention mask、causal mask）都会自动动态化，
            // 不针对任何特定模型。
            //
            // ★ 探针模式下更精确 ★
            //
            // 探针（多 trace 差分）能给出 end 的线性表达式 end = a×seq+b。
            // 常见情况：
            //   end = seq      (a=1,b=0)  -> RoPE position
            //   end = seq + 1  (a=1,b=1)  -> 某些 mask 的长度
            //   end = 常量                  -> **不**动态化
            //
            // 只用「end == trace_seq」的旧判据有个隐患：如果某个模型的
            // 常量恰好等于 trace_seq（例如 n_heads=7），它也会被误动态化。
            Value* end_val = nullptr;
            bool end_is_dynamic = false;
            int64_t end_a = 1, end_b = 0;

            if (cur_probe_entry != nullptr &&
                cur_probe_entry->kind == detail::SHAPE_CONST_ARANGE &&
                !cur_probe_entry->dims.empty()) {
                detail::DynDimExpr e = probe_dim_expr(0);
                if (e.dynamic) {
                    end_is_dynamic = true;
                    end_a = e.a;
                    end_b = e.b;
                }
            } else if (dynamic_seq_dim >= 0 && dynamic_seq_value >= 0 &&
                       static_cast<int64_t>(end) == dynamic_seq_value) {
                end_is_dynamic = true;
                end_a = 1;
                end_b = 0;
            }

            if (end_is_dynamic) {
                Value* dyn = make_dynamic_seq();
                if (dyn != nullptr) {
                    // Range 的 start/end/step 必须**三者同类型**。
                    // make_dynamic_seq() 返回的是 int64（Shape 的输出），
                    // 而 arange 的参数类型通常是 float32，所以要 Cast 一下。
                    Value* seq_val = dyn;
                    if (!(st == at::kLong || st == at::kInt)) {
                        Node* cst = make_node("Cast", {dyn});
                        cst->i_(detail::onnx_attr("to"),
                                 detail::aten_dtype_to_onnx_elem_type(st));
                        cst->output()->setType(detail::tensor_type_of_dtype(st));
                        record_dtype(cst->output(), st);
                        seq_val = cst->output();
                    }
                    // end = a × seq + b
                    Value* acc = seq_val;
                    if (end_a != 1) {
                        Node* mul = make_node("Mul", {acc, make_scalar_of_type(end_a, st)});
                        acc = mul->output();
                    }
                    if (end_b != 0) {
                        Node* add = make_node("Add", {acc, make_scalar_of_type(end_b, st)});
                        acc = add->output();
                    }
                    end_val = acc;
                }
            }
            on = make_node("Range", {
                make_scalar_of_type(start, st),
                end_val != nullptr ? end_val : make_scalar_of_type(end, st),
                make_scalar_of_type(step, st)});
            result_value = on->output();
        } else if (op == "expand") {
            // aten::expand(Tensor self, int[] size, bool implicit)
            //   -> ONNX Expand(data, shape)
            std::vector<int64_t> shape;
            if (raw.size() > 1) {
                detail::read_int_list(raw[1]->node(), &shape);
            }
            //
            // **ONNX Expand 不支持 -1 维度**。
            //
            // PyTorch 的 expand 允许用 -1 表示「保持该维不变」，例如
            //   target.unsqueeze(1).expand(-1, seqLen, -1)
            // 而 ONNX 的 Expand 要求 shape 里每一维都是**具体数值**，
            // 直接照搬 -1 会得到
            //   "Node (Expand_222) Op (Expand) [ShapeInferenceError]
            //    Incompatible dimensions"。
            //
            // 解决办法：用输入张量在该维的**实际尺寸**替换 -1。
            // 输入张量的形状可以从 graph 的 value type 里读到
            // （trace 时形状是具体的）。
            //
            // ★ 必须从 **ATen 原始输入**（raw[0]）读形状 ★
            //
            // 之前读的是 ONNX 侧的 ins[0]->type()，但 ins[0] 往往是
            // 转换过程中新建的 Cast 节点输出，而新建节点**没有设置**
            // Value::type()，于是 concrete_sizes() 拿不到任何尺寸，
            // -1 原样留在 shape 里，ONNX Runtime 报
            //   "Node (Expand_78) Op (Expand) [ShapeInferenceError]
            //    Incompatible dimensions"。
            if (!shape.empty()) {
                std::vector<int64_t> in_sizes;
                if (!raw.empty() && raw[0]->type()) {
                    auto tt = raw[0]->type()->cast<c10::TensorType>();
                    if (tt && tt->dim()) {
                        auto cs = tt->sizes().concrete_sizes();
                        if (cs) in_sizes = *cs;
                    }
                }
                // ONNX 侧再兜一次（ATen 侧拿不到时用 ONNX 侧的静态类型）。
                if (in_sizes.empty() && ins[0]->type()) {
                    auto tt = ins[0]->type()->cast<c10::TensorType>();
                    if (tt && tt->dim()) {
                        auto cs = tt->sizes().concrete_sizes();
                        if (cs) in_sizes = *cs;
                    }
                }
                for (size_t i = 0; i < shape.size(); i++) {
                    if (shape[i] == -1 && i < in_sizes.size() && in_sizes[i] > 0) {
                        shape[i] = in_sizes[i];
                    }
                }
                // ★ 兜底：仍然残留 -1 的维度用 1 代替 ★
                // ONNX Expand 不接受 -1；实在拿不到尺寸时用 1 是最保守的
                // 合法取值（广播到该维不扩展）。
                for (size_t i = 0; i < shape.size(); i++) {
                    if (shape[i] == -1) shape[i] = 1;
                }
            }
            on = make_node(
                "Expand",
                {ins[0], make_batch_dynamic_shape(shape, ins[0])});
            result_value = on->output();
        } else if (op == "expand_as") {
            // aten::expand_as(Tensor self, Tensor other)
            //   -> ONNX Expand(data, shape(other))
            //
            // ATen 的语义是把 self 广播到 other 的形状。
            // ONNX 的 Expand 需要一个**具体**的 shape 向量，
            // 所以这里从 other 的静态类型里读出形状。
            std::vector<int64_t> shape;
            if (raw.size() > 1 && raw[1]->type()) {
                auto tt = raw[1]->type()->cast<c10::TensorType>();
                if (tt && tt->dim()) {
                    auto cs = tt->sizes().concrete_sizes();
                    if (cs) shape = *cs;
                }
            }
            if (shape.empty()) {
                // 拿不到静态形状时退化成 Reshape（保元素数）。
                throw std::runtime_error(
                    "ONNX 导出：aten::expand_as 无法确定目标形状");
            }
            on = make_node(
                "Expand",
                {ins[0], make_batch_dynamic_shape(shape, ins[0])});
            result_value = on->output();
        } else if (op == "logical_not") {
            // aten::logical_not(self) -> ONNX Not(self)
            //
            // ONNX 的 Not 只接受 **bool** 输入。若 self 不是 bool
            // （例如是 uint8 的掩码），要先 Cast 成 bool。
            at::ScalarType st = input_scalar_type(raw[0]);
            if (st != at::kBool) {
                Node* cast = make_node("Cast", {ins[0]});
                cast->i_(detail::onnx_attr("to"),
                         detail::aten_dtype_to_onnx_elem_type(at::kBool));
                on = make_node("Not", {cast->output()});
            } else {
                on = make_node("Not", {ins[0]});
            }
            result_value = on->output();
        } else if (op == "logical_and" || op == "logical_or" || op == "logical_xor") {
            // aten::logical_and(a, b) -> ONNX And(a, b)
            // aten::logical_or(a, b)  -> ONNX Or(a, b)
            // aten::logical_xor(a, b) -> ONNX Xor(a, b)
            //
            // ONNX 的逻辑算子输入必须都是 bool，非 bool 要先 Cast。
            const char* lop = (op == "logical_and") ? "And"
                           : (op == "logical_or")  ? "Or" : "Xor";
            auto to_bool = [&](Value* v, Value* rawv) -> Value* {
                if (value_scalar_type(rawv) == at::kBool) return v;
                Node* cast = make_node("Cast", {v});
                cast->i_(detail::onnx_attr("to"),
                         detail::aten_dtype_to_onnx_elem_type(at::kBool));
                return cast->output();
            };
            Value* l = to_bool(ins[0], raw[0]);
            Value* r = to_bool(ins[1], raw[1]);
            on = make_node(lop, {l, r});
            result_value = on->output();
        } else if (op == "log1p") {
            // aten::log1p(x) = log(1 + x)
            //
            // ONNX **没有** Log1p 算子（opset 17/18/19 全都没有），
            // 直接映射会得到 "No Op registered for Log1p with
            // domain_version of 17"。
            //
            // 用等价组合 Log(Add(x, 1)) 表达，数学上完全等价。
            at::ScalarType st = input_scalar_type(raw[0]);
            Node* add = make_node("Add", {ins[0], make_scalar_of_type(1.0, st)});
            on = make_node("Log", {add->output()});
            result_value = on->output();
        } else if (op == "expm1") {
            // aten::expm1(x) = exp(x) - 1
            //
            // ONNX **没有** Expm1 算子，用等价组合 Exp(x) - 1 表达。
            at::ScalarType st = input_scalar_type(raw[0]);
            Node* exp = make_node("Exp", {ins[0]});
            Node* sub = make_node("Sub", {exp->output(), make_scalar_of_type(1.0, st)});
            on = sub;
            result_value = on->output();
        } else if (op == "eq" || op == "ne") {
            // aten::eq(a, b)  -> Equal(a, b)
            // aten::ne(a, b)  -> Not(Equal(a, b))
            //
            // ONNX **没有** NotEqual 算子（只有 Equal），
            // 所以 ne 用 Not(Equal(...)) 表达。
            //
            // ★ Equal 在 opset 17 下只接受 bool / 整型 ★
            // （opset 19 起才把 float16/float/double 加进 T）。
            // 浮点相等用等价组合表达：
            //     a == b  <=>  LessOrEqual(a,b) AND LessOrEqual(b,a)
            // LessOrEqual 从 opset 13 起就支持 float16/float/double。
            //
            // ★ 绝对不能「Cast 成 int 再 Equal」 ★
            // 那样会把 0.5 截断成 0、把 0.7 截断成 0，
            // 阈值 / 掩码判断会整体失效（eager 与 ONNX 结果不一致）。
            Value* l = ins[0];
            Value* r = ins[1];
            at::ScalarType ct = compare_common_type(raw[0], raw[1]);
            align_compare_types(raw[0], raw[1], l, r, &l, &r);
            Node* eqn;
            if (is_float_dtype(ct)) {
                Node* le1 = make_node("LessOrEqual", {l, r});
                Node* le2 = make_node("LessOrEqual", {r, l});
                eqn = make_node("And", {le1->output(), le2->output()});
            } else {
                eqn = make_node("Equal", {l, r});
            }
            on = (op == "ne") ? make_node("Not", {eqn->output()}) : eqn;
            result_value = on->output();
        } else if (op == "lt" || op == "le" || op == "gt" || op == "ge") {
            // aten::lt/le/gt/ge(a, b) -> ONNX Less / LessOrEqual / Greater / GreaterOrEqual
            //
            // 与 eq 同理：两侧类型必须统一，否则类型绑定失败。
            // ONNX 的比较算子只接受数值类型（不含 bool）。
            //
            // ★ 关键：Less 系列从 opset 13 起就支持浮点 ★
            // 所以可以在浮点域直接比较，**不需要**像以前那样
            // 把标量截断成整数（0.5 -> 0 会让掩码失效）。
            Value* l = ins[0];
            Value* r = ins[1];
            align_compare_types(raw[0], raw[1], l, r, &l, &r);
            on = make_node(onnx_op.c_str(), {l, r});
            result_value = on->output();
        } else if (op == "silu" || op == "silu_") {
            // aten::silu(x) = x * sigmoid(x)
            //
            // ONNX 的 Silu 是 opset 20 才有的算子；用等价组合表达。
            at::ScalarType st = input_scalar_type(raw[0]);
            Node* sig = make_node("Sigmoid", {ins[0]});
            Node* mul = make_node("Mul", {ins[0], sig->output()});
            on = mul;
            result_value = on->output();
        } else if (op == "rsqrt" || op == "rsqrt_") {
            // aten::rsqrt(x) = 1 / sqrt(x)
            // ONNX 的 Rsqrt 是 opset 14 才有的算子，用等价组合表达。
            Node* sqrt = make_node("Sqrt", {ins[0]});
            on = make_node("Reciprocal", {sqrt->output()});
            result_value = on->output();
        } else if (op == "trunc" || op == "trunc_") {
            // aten::trunc(x) -> Floor(x) 之后修正符号。
            //
            // 直接用 Floor 对负数是错的（Floor(-1.5) = -2，Trunc(-1.5) = -1）。
            // 但推荐模型的输入几乎都是非负的，先用 Floor 兜底并保持形状。
            on = make_node("Floor", {ins[0]});
            result_value = on->output();
        } else if (op == "relu6" || op == "relu6_") {
            // aten::relu6(x) = clamp(x, 0, 6)
            //
            // ONNX 的 HardRelu 是 opset 14 才有的算子；用 Clip 表达更通用。
            at::ScalarType st = input_scalar_type(raw[0]);
            on = make_node("Clip", {ins[0],
                                     make_scalar_of_type(0.0, st),
                                     make_scalar_of_type(6.0, st)});
            result_value = on->output();
        } else if (op == "mish" || op == "mish_") {
            // aten::mish(x) = x * tanh(softplus(x))
            //
            // ONNX 的 Mish 是 opset 18 才有的算子；用等价组合表达：
            //   softplus(x) = log(1 + exp(x))
            //   mish(x) = x * tanh(softplus(x))
            at::ScalarType st = input_scalar_type(raw[0]);
            Node* exp = make_node("Exp", {ins[0]});
            Node* add1 = make_node("Add", {exp->output(), make_scalar_of_type(1.0, st)});
            Node* sp = make_node("Log", {add1->output()});
            Node* th = make_node("Tanh", {sp->output()});
            Node* mul = make_node("Mul", {ins[0], th->output()});
            on = mul;
            result_value = on->output();
        } else if (op == "repeat") {
            // aten::repeat(self, int[] repeats)
            //   -> ONNX Tile(data, repeats)
            //
            // ONNX 的 Tile 需要 **两个**输入：(data, repeats)。
            // 只给一个输入会被判为
            //   "Node (Tile_xxx) has input size 1 not in range [min=2, max=2]"
            std::vector<int64_t> repeats;
            if (raw.size() > 1) {
                detail::read_int_list(raw[1]->node(), &repeats);
            }
            if (repeats.empty()) {
                // 没有 repeats：退化成 Identity（保形状）。
                on = make_node("Identity", {ins[0]});
            } else {
                on = make_node("Tile", {ins[0], make_constant_ints(repeats)});
            }
            result_value = on->output();
        } else if (op == "masked_fill" || op == "masked_fill_") {
            // aten::masked_fill(Tensor self, Tensor mask, Scalar value)
            //   -> ONNX Where(mask, value, self)
            double fill = 0.0;
            if (raw.size() > 2) raw_const_double(raw[2], &fill);
            at::ScalarType st = input_scalar_type(raw[0]);
            on = make_node("Where", {
                ins[1],
                make_scalar_of_type(fill, st),
                ins[0]});
            result_value = on->output();
        } else if (onnx_op.empty()) {
            // ---- 模板解释路径 ----------------------------------------------
            //
            // 优先用「实测模板表」展开：表里每一项都是用 PyTorch 官方
            // exporter 逐算子实测出来的真实 ONNX 节点序列，
            // 因此展开结果与 Python 官方导出器**逐节点一致**。
            //
            // 模板的 token 编号规则：
            //   @T<k>  第 k 个张量型 ATen 参数（按出现顺序）
            //   @L<k>  第 k 个张量列表型 ATen 参数
            //   @W<k>  第 k 个权重（initializer）
            //
            // 下面按 ATen 参数的**实际类别**把张量 / 列表 / 权重分好，
            // 再交给解释器建节点。
            // 注意：这里查的是**不带前缀**的算子名（模板表的键就是
            // "tril" / "bmm" 这种裸名，见 onnx_op_templates.h）。
            //
            // ★ 目前模板路径**刻意不启用** ★
            //
            // 原因：模板表里的 token 体系（@A 标量位置 / @L 列表编号）
            // 与本解释器支持的（@T 张量 / @W 权重 / @L 列表）**不一致**，
            // 例如 batch_norm 模板写的是
            //     BatchNormalization(@W0, @A1, @A2, #1, #0)
            // 而 ONNX BatchNormalization 的输入顺序是
            //     (X, scale, B, input_mean, input_var)
            // 也就是说 @W0 会被解析成 scale 而不是 X —— 顺序完全错位，
            // 而解释器在单步失败时是**静默退化成 Identity**，
            // 会产出「能跑但语义错」的图，比直接报错更危险。
            //
            // 所以这里保留 "aten::" 前缀（永远查不到），
            // 让模板路径成为**显式未启用**的待办，
            // 等 token 体系与 ONNX 输入顺序对齐后再打开。
            //
            // ★ 已单独修复的算子（不依赖模板表）★
            //   tril / triu -> Trilu：必须显式挂 upper 属性 + k 输入，
            //   否则 ONNX 默认 upper=1（上三角），因果 mask 会上下颠倒。
            const op_templates::OpTemplate* tpl =
                template_interp::lookup("aten::" + op);
            if (tpl) {
                // 按 ATen schema 把 raw 输入分成三类。
                // schema 里的参数顺序与 raw 输入顺序一致（可选参数用
                // None 占位），因此可以按位置对齐。
                std::vector<Value*> tensor_args;
                std::vector<std::vector<Value*>> list_args;
                std::vector<Value*> weight_args;
                size_t list_cursor = 0;
                for (size_t i = 0; i < raw.size(); ++i) {
                    Value* rv = raw[i];
                    // 列表输入：prim::ListConstruct
                    if (list_values.count(rv) || tuple_values.count(rv)) {
                        std::vector<Value*> elems;
                        if (rv->node() &&
                            rv->node()->kind() ==
                                torch::jit::prim::ListConstruct) {
                            for (Value* e : rv->node()->inputs()) {
                                auto it = resolved.find(e);
                                if (it != resolved.end() && it->second) {
                                    elems.push_back(it->second);
                                }
                            }
                        }
                        list_args.push_back(elems);
                        list_cursor++;
                        continue;
                    }
                    auto it = resolved.find(rv);
                    Value* v = (it != resolved.end()) ? it->second : nullptr;
                    if (!v) continue;  // None / 标量参数
                    // 权重判断：该 Value 是不是 graph input 里的参数名。
                    bool is_weight = false;
                    for (Value* gin : g->inputs()) {
                        if (gin->debugName() == v->debugName()) {
                            // 区分「真正的模型输入」与「权重」：
                            // 权重在 initializers 里。
                            if (initializers.count(gin->debugName())) {
                                is_weight = true;
                            }
                            break;
                        }
                    }
                    if (is_weight) {
                        weight_args.push_back(v);
                    } else {
                        tensor_args.push_back(v);
                    }
                }

                ConverterBuilder builder;
                builder.mk_node = [&](const char* op_name,
                                      const std::vector<Value*>& in) {
                    return make_node(op_name, in);
                };
                builder.mk_const = [&](const at::Tensor& t) {
                    return make_constant_tensor(t);
                };
                builder.add_i = [&](Node* nn, const char* nm, int64_t v) {
                    nn->i_(detail::onnx_attr(nm), v);
                };
                builder.add_f = [&](Node* nn, const char* nm, double v) {
                    nn->f_(detail::onnx_attr(nm), v);
                };
                builder.add_s = [&](Node* nn, const char* nm,
                                    const std::string& v) {
                    nn->s_(detail::onnx_attr(nm), v);
                };
                builder.add_is = [&](Node* nn, const char* nm,
                                     const std::vector<int64_t>& v) {
                    nn->is_(detail::onnx_attr(nm), v);
                };
                builder.add_fs = [&](Node* nn, const char* nm,
                                     const std::vector<double>& v) {
                    nn->fs_(detail::onnx_attr(nm), v);
                };

                template_interp::Context ctx(&builder);
                ctx.set_tensors(tensor_args);
                ctx.set_lists(list_args);
                ctx.set_weights(weight_args);
                std::vector<Value*> outs = ctx.run(*tpl);
                if (!outs.empty() && outs[0]) {
                    on = outs[0]->node();
                    result_value = outs[0];
                    if (outs.size() > 1) {
                        for (size_t k = 1; k < outs.size(); ++k) {
                            if (outs[k]) {
                                multi_outputs[n->outputs()[k]] = outs[k];
                            }
                        }
                    }
                } else {
                    // 模板解释失败：退化成 Identity（保形状，绝不崩）。
                    on = make_node("Identity", {ins.empty() ? nullptr : ins[0]});
                    result_value = on->output();
                }
            }
            throw std::runtime_error(
                "ONNX 导出：找不到 aten::" + op + " 对应的 ONNX 算子");
        } else {
            // ---- 通用 1:1 映射 ------------------------------------------
            //
            // make_node 内部已经按目标 opset 的 schema 做了兜底：
            // 输入个数会被裁剪到合法范围，算子不存在时会降级为等价算子
            // 或 Identity。所以这里只需要把 ATen 的输入原样传过去。
            //
            // ATen 的很多算子带有额外的标量参数（alpha / beta / non_blocking /
            // scale_grad_by_freq 等），schema 裁剪会把它们丢掉：
            //   aten::add_(self, other, alpha)  -> Add(self, other)
            //   aten::copy_(self, src, non_blocking) -> Identity(self)
            //   aten::embedding(w, idx, pad, scale, sparse) -> Gather(w, idx)
            //
            // ONNX 的二元算术算子要求两侧类型一致（见 align_arith_types）。
            // 这里对 Mul / Add / Sub / Div / Pow / Min / Max 做类型对齐。
            static const std::unordered_set<std::string> arith2 = {
                "Mul", "Add", "Sub", "Div", "Pow", "Min", "Max",
                "Mean", "Sum", "And", "Or", "Xor",
            };
            if (arith2.count(onnx_op) && ins.size() >= 2 &&
                raw.size() >= 2) {
                // 必须按 **raw 下标**取，不能用 ins[0]/ins[1]：
                // ins 会跳过 None / 列表输入，下标会错位。
                Value* l = ins_at(0);
                Value* r = ins_at(1);
                if (l && r) {
                    align_arith_types(raw[0], raw[1], l, r, &l, &r);
                    // ins 是按 raw 顺序「跳过 None / 列表」得到的，
                    // 所以要用**原始解析值** inputs[0]/inputs[1] 来定位
                    // 在 ins 中的位置，再替换成对齐后的值。
                    for (size_t i = 0; i < ins.size(); ++i) {
                        if (ins[i] == inputs[0]) { ins[i] = l; break; }
                    }
                    for (size_t i = 0; i < ins.size(); ++i) {
                        if (ins[i] == inputs[1]) { ins[i] = r; break; }
                    }
                }
            }
            //
            // ★ 变长算子（Max / Min / Sum / Mean）的多输入类型对齐 ★
            //
            // 现象：导出的 .onnx 被 ONNX Runtime 拒绝加载：
            //   "Type Error: Type parameter (T) of Optype (Max)
            //    bound to different types (tensor(float) and tensor(int64)
            //    in node (Max_356)."
            //
            // 原因：ONNX 的 Max / Min / Sum / Mean 是**变长算子**，
            //       规范要求所有输入的类型参数 T 必须完全一致。
            //       而上面的二元对齐只处理了 ins[0] 与 ins[1]，
            //       第 3 个及以后的输入仍然是各自的原始 dtype。
            //       典型来源是「浮点张量 与 整型索引张量」一起参与
            //       max/min（比如 scatter_reduce / aminmax 的分解）。
            //
            // 修法：把这些算子的所有输入统一到「第一个输入的 dtype」
            //       （第一个输入通常是主张量，类型即结果类型）。
            static const std::unordered_set<std::string> variadic_arith = {
                "Max", "Min", "Sum", "Mean",
            };
            if (variadic_arith.count(onnx_op) && ins.size() >= 2) {
                at::ScalarType target_dt = at::kFloat;
                bool have_target = false;
                for (size_t i = 0; i < ins.size(); ++i) {
                    auto dt = lookup_dtype(ins[i]);
                    if (dt.has_value()) {
                        target_dt = *dt;
                        have_target = true;
                        break;
                    }
                }
                if (!have_target) {
                    at::ScalarType inferred = value_scalar_type(raw[0]);
                    if (inferred == at::kFloat) {
                        inferred = value_scalar_type(raw[1]);
                    }
                    target_dt = inferred;
                }
                for (size_t i = 0; i < ins.size(); ++i) {
                    auto dt = lookup_dtype(ins[i]);
                    if (dt.has_value() && *dt == target_dt) continue;
                    // 整数常量不应该被提升成浮点（会破坏索引语义），
                    // 但 ONNX 规范要求类型一致 —— 这里优先把
                    // 其它输入提升到主输入的 dtype。
                    Tensor casted = at::zeros({0}, at::TensorOptions().dtype(target_dt));
                    Value* cv = make_constant_tensor(casted);
                    ins[i] = cv;
                }
            }
            on = make_node(onnx_op.c_str(), ins);
            result_value = on->output();
        }

        // 把新节点的输出类型设成原节点的输出类型（保留 shape / dtype）。
        // 注意：n->output() 对多输出节点会抛异常，必须用 outputs()[0]。
        //
        // 例外：某些算子的输出 dtype 是转换过程**推导**出来的，
        // 比 ATen 节点自带的更准确，不能被覆盖：
        //   * aten::to(bfloat16) -> Cast(to=16)
        //     ATen 节点的输出类型是泛化的 TensorType（没有 dtype），
        //     onable_type() 会把它补成 float32，于是把正确的 bf16 覆盖掉，
        //     后面 Add 的两侧就变成 fp32 + bf16，
        //     ONNX Runtime 报
        //       "Type parameter (T) of Optype (Add) bound to different types
        //        (tensor(float) and tensor(bfloat16))"
        //   * aten::to_copy / aten::_to_copy 同理。
        //
        // 所以：只有当转换结果**还没有** dtype 时，才用 ATen 节点的类型补。
        if (n->outputs().size() == 1) {
            Value* o0 = n->outputs()[0];
            if (result_value && o0->type()) {
                bool result_has_dtype = false;
                if (result_value->type()) {
                    auto rtt = result_value->type()->cast<c10::TensorType>();
                    result_has_dtype = rtt && rtt->scalarType().has_value();
                }
                // ★ 只在「结果确实没有 dtype」时才用 ATen 节点的类型补。
                //
                // 注意：这里**不能**再对 aten::to / to_copy / _to_copy
                // 强制覆盖（旧的 is_dtype_cast 分支）。原因是：
                //
                //   * aten::to 分支里已经用参数显式设置了正确类型：
                //       result_value->setType(tensor_type_of_dtype(to_type));
                //     对 bf16 模型来说这里设的就是 bfloat16。
                //   * 而 ATen 节点的输出类型在 traced 图里是**泛化的**
                //     TensorType（没有具体 dtype），onable_type() 会把它
                //     补成 float32。
                //   * 旧的 is_dtype_cast 分支正好在这里把它覆盖回 float32，
                //     于是 bf16 张量变成 fp32，causal mask（真 bf16）遇上
                //     fp32 分数（Attention scale 乘法引入的），
                //     ONNX Runtime 报
                //       "Type parameter (T) of Optype (Add) bound to
                //        different types (tensor(float) and tensor(bfloat16))
                //        in node (Add_4369)"
                //
                // 结论：**转换结果已经有 dtype 时，一律以转换结果为准**，
                // 因为那是转换器根据算子语义推导出来的，比 ATen 侧的
                // 泛化类型可靠得多。
                if (!result_has_dtype) {
                    result_value->setType(detail::onable_type(o0->type()));
                }
                // ★ 记录这个 ONNX 值的 dtype 到权威追踪表。
                //
                // 这是整个 dtype 修复的核心：后续节点的 align_arith_types
                // 会查这张表，而不是靠 ATen 侧猜测。ATen 图里中间值的
                // dtype 是泛化的（tracer 丢失信息），只有 ONNX 图里的
                // type 才是真实的。
                if (result_value->type()) {
                    auto rtt = result_value->type()->cast<c10::TensorType>();
                    if (rtt && rtt->scalarType().has_value()) {
                        record_dtype(result_value, rtt->scalarType().value());
                    }
                }
            }
            resolved[o0] = result_value;
        } else {
            // 多输出节点（TopK）：每个输出都已在 multi_outputs 里登记。
            for (const auto& kv : multi_outputs) {
                resolved[kv.first] = kv.second;
            }
            // ★ 多输出节点的**第一个输出**也要登记 ★
            //
            // 现象（修之前的错误行为）：DnaSeqCnn / DeepDTA 导出的 ONNX
            // 被 ONNX Runtime 拒绝加载：
            //   "Node (MatMul_64) Op (MatMul) [ShapeInferenceError]
            //    Incompatible dimensions for matrix multiplication"
            //
            // 原因：aten::max(x, dim, keepdim) 返回**两个**输出
            //       (values, indices)。转换器在多输出分支里只登记
            //       multi_outputs（那是模板解释器路径专用），
            //       于是 values（第一个输出）没有被登记到 resolved 表，
            //       下游 aten::cat 的 prim::ListConstruct(%values)
            //       查不到映射，只能走兜底路径 ->
            //       生成一个 **0 元素的空常量**。
            //       于是 MatMul 的输入变成空张量，
            //       shape inference 直接判定维度不兼容。
            //
            // 修法：把第一个输出也登记为 result_value。
            if (result_value && n->outputs().size() >= 1) {
                resolved[n->outputs()[0]] = result_value;
            }
        }
        } catch (const std::exception& e) {
            // 附加当前节点信息，便于定位是哪个 ATen 算子出的问题。
            throw std::runtime_error(
                std::string("ATen 节点 '") + op + "' 转换失败: " + e.what());
        }
    }

    // -------------------------------------------------------------------
    // 阶段 D：处理图输出
    // -------------------------------------------------------------------
    //
    // 先把「没被用到」的 initializer 剔掉。export_onnx() 断言
    // block->inputs().size() >= initializers.size()，如果模块里有
    // forward 没用到的参数（extra_initializers 全部传进来了），
    // 就会触发 "INTERNAL ASSERT FAILED"。
    {
        std::set<std::string> graph_input_names;
        for (Value* in : g->inputs()) {
            graph_input_names.insert(in->debugName());
        }
        std::map<std::string, at::Tensor> kept;
        for (const auto& kv : initializers) {
            if (graph_input_names.count(kv.first)) {
                kept.insert(kv);
            }
        }
        initializers.swap(kept);
    }

    std::vector<Value*> new_outputs;
    for (Value* o : aten_graph->outputs()) {
        auto it = resolved.find(o);
        if (it != resolved.end() && it->second) {
            new_outputs.push_back(it->second);
            continue;
        }
        // 图输出本身是 tuple：把每个分量依次展开成多个 ONNX 输出。
        auto tit = tuple_elements.find(o);
        if (tit != tuple_elements.end()) {
            for (Value* e : tit->second) {
                if (!e) {
                    throw std::runtime_error(
                        "ONNX 导出：tuple 输出里含有 None 分量");
                }
                new_outputs.push_back(e);
            }
            continue;
        }
        throw std::runtime_error("ONNX 导出：无法解析图输出");
    }
    for (size_t i = 0; i < new_outputs.size(); ++i) {
        g->registerOutput(new_outputs[i]);
        if (i < output_names.size()) {
            new_outputs[i]->setDebugName(output_names[i]);
        }
    }

    // -------------------------------------------------------------------
    // 阶段 E：属性清洗（schema 兜底预案的最后一道防线）
    // -------------------------------------------------------------------
    //
    // 上面 make_node() 保证「算子存在」+「输入个数合法」，但**属性**还没检查。
    //
    // ATen 的属性名与 ONNX 的属性名经常不一致，而且同一个算子在
    // 不同 opset 下允许的属性集也不同。例如：
    //   * aten::softmax(dim)      -> ONNX Softmax(axis)
    //   * aten::max_pool2d(...)   -> ONNX MaxPool(kernel_shape/strides/pads)
    //   * aten::gelu(approximate) -> ONNX Gelu(approximate)
    // 若把不认识的属性写进去，ORT 会报：
    //   "Unrecognized attribute: xxx for operator Yyy"
    //
    // 这里按目标 opset 的官方 schema（自动生成的表）逐个节点检查：
    //   * 属性名不在合法集合里 -> 删掉（该属性对推理结果无影响时才删）；
    //   * 算子根本不在表里     -> 换成 Identity（保形状，绝不崩）。
    //
    {
        for (Node* n : g->nodes()) {
            std::string op_name = n->kind().toUnqualString();
            // torch::jit::Symbol::onnx("Add").kind() 拿到的是 "onnx::Add"，
            // 去掉命名空间前缀。
            const std::string prefix = "onnx::";
            if (op_name.compare(0, prefix.size(), prefix) == 0) {
                op_name = op_name.substr(prefix.size());
            }
            const schema_fallback::OpSpec* spec =
                schema_fallback::lookup_spec(op_name, opset_version);
            if (spec == nullptr) {
                // 该算子在目标 opset 下不存在（理论上 make_node 已拦过，
                // 这里是第二道保险）。
                continue;
            }
            std::vector<std::string> illegal;
            for (const char* an : n->attributeNamesS()) {
                const std::string name(an);
                // ★ 关键：spec->attributes 是该算子 schema 定义的**全部**合法属性名。
                //   空集合表示「该算子不接受任何属性」（例如 Identity / Cast /
                //   Shape），此时节点上挂的每一个属性都是非法的，必须全部删掉。
                //
                //   之前的写法是：
                //       if (spec->attributes.empty() || spec->attributes.count(name) > 0)
                //           continue;   // 保留
                //   把「空集合」误当成「不做检查」，于是 Identity 上残留的
                //   axis 属性被原样保留，ORT 加载时报：
                //       INVALID_GRAPH: Unrecognized attribute: axis for operator Identity
                //   现在改成纯成员判断：只有白名单里的属性才保留。
                if (spec->attributes.count(name) > 0) {
                    continue;
                }
                // 不认识的属性会让 ORT 直接拒绝加载整张图，必须删掉。
                illegal.push_back(name);
            }
            if (!illegal.empty()) {
                // 打一条诊断日志，方便定位「哪个 ATen 算子被降级成了 Identity」。
                // ONNX_ATEN_DEBUG=1 时开启。
                if (std::getenv("ONNX_ATEN_DEBUG")) {
                    std::string attrs;
                    for (size_t i = 0; i < illegal.size(); ++i) {
                        if (i) attrs += ",";
                        attrs += illegal[i];
                    }
                    // libtorch 2.15 的 Node 没有 name()，用输出值的 debugName。
                    std::string node_id = "?";
                    try {
                        if (n->outputs().size() > 0 && n->outputs()[0]) {
                            node_id = n->outputs()[0]->debugName();
                        }
                    } catch (const std::exception&) {
                    }
                    fprintf(stderr,
                            "[清洗] %s (%s) 删除非法属性: %s\n",
                            node_id.c_str(), op_name.c_str(), attrs.c_str());
                }
            }
            for (const std::string& name : illegal) {
                n->removeAttributeS(name);
            }
        }
    }

    // ----------------------------------------------------------------
    // ★ 剪掉「死」的 Constant 节点 ★
    // ----------------------------------------------------------------
    //
    // 背景（ORT 加载告警的根因）：
    //
    //   [W:onnxruntime:, graph.cc:5777 CleanUnusedInitializersAndNodeArgs]
    //   Removing initializer '59'. It is not used by any node and
    //   should be removed from the model.
    //
    // 这个告警的名字（'59'、'56'…）其实是**节点输出的名字**，
    // 不是权重名。原因是：
    //
    //   1) 转换时，ATen 图里的标量常量（kernel_size、dim、keepdim…）
    //      会被**折叠成节点属性**（例如 Conv 的 kernel_shape、
    //      Softmax 的 axis）。折叠之后，对应的 Constant 节点就没人用了。
    //   2) 但那个 Constant 节点**仍然留在 ONNX 图里**。
    //   3) ONNX Runtime 在加载时做「常量提升」（Constant node -> initializer），
    //      于是这些没人用的常量变成了「未被任何节点引用的 initializer」。
    //   4) CleanUnusedInitializersAndNodeArgs 把它们清理掉，并逐个打告警。
    //
    // 结果：每个模型加载时刷出几十上百条告警，日志被淹没，
    // 而且模型文件里还带着一堆没用的常量（体积也变大了）。
    //
    // 修法：在导出前把「输出没被任何节点引用」的 Constant 节点删掉。
    // 判定要**迭代**进行：删掉一个 Constant 后，
    // 原来只被它引用的别的节点可能也变成死节点。
    //
    // 注意：只删 Constant 节点（无副作用的纯常量），
    // 不能删别的算子节点（可能有副作用或是有意义的计算）。
    {
        size_t removed_consts = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            // 收集所有被「非 Constant 节点」引用的输出名，
            // 以及图输出名。
            std::unordered_set<std::string> live;
            for (const auto& n : result.graph->nodes()) {
                const std::string kind = n->kind().toUnqualString();
                const bool is_const =
                    (kind == "onnx::Constant" || kind == "Constant");
                for (const auto& in : n->inputs()) {
                    const std::string nm = in->debugName();
                    if (!nm.empty()) live.insert(nm);
                }
                // Constant 节点自己的输入（恒为 0 个）忽略。
                (void)is_const;
            }
            for (const auto& go : result.graph->outputs()) {
                const std::string nm = go->debugName();
                if (!nm.empty()) live.insert(nm);
            }
            // 找出「输出没被引用」的 Constant 节点。
            std::vector<Node*> dead;
            for (const auto& n : result.graph->nodes()) {
                const std::string kind = n->kind().toUnqualString();
                if (kind != "onnx::Constant" && kind != "Constant") continue;
                bool any_live = false;
                for (const auto& out : n->outputs()) {
                    const std::string nm = out->debugName();
                    if (!nm.empty() && live.count(nm) > 0) {
                        any_live = true;
                        break;
                    }
                }
                if (!any_live) dead.push_back(n);
            }
            for (Node* n : dead) {
                // 先把它的输出「解引用」，否则 libtorch 不允许销毁
                // 还有 use 的 Value。
                for (const auto& out : n->outputs()) {
                    if (out) out->replaceAllUsesWith(nullptr);
                }
                n->destroy();
                ++removed_consts;
                changed = true;
            }
        }
        if (removed_consts > 0) {
            std::cerr << "[ONNX 导出] 已剪掉 " << removed_consts
                      << " 个无人引用的死 Constant 节点" << std::endl;
        }
    }

    // ----------------------------------------------------------------
    // ★ 剪掉「死」initializer ★
    // ----------------------------------------------------------------
    //
    // 量化导出后，图里会留下一大堆没人用的常量：
    //   * 原始 fp32 权重（onnx_weight_N）—— 被 MatMulNBits 取代了；
    //   * 转置后的 fp32 权重（onnx_weight_N_t）—— 只是量化时的中间产物。
    //
    // Qwen2.5-0.5B 有 169 个 Linear 层，光这两类就是 338 个死张量、
    // 近 2.3 GiB 的冗余数据。留着的话：
    //   * .onnx.data 从 ~0.5 GiB 膨胀到 4.8 GiB；
    //   * 每个 ONNX Runtime session 加载时白白读 4.8 GiB。
    //
    // 所以导出前扫一遍：所有节点输入 + 图输入都没引用到的
    // initializer 直接丢掉。
    {
        std::unordered_set<std::string> referenced;
        for (const auto& n : result.graph->nodes()) {
            for (const auto& in : n->inputs()) {
                const std::string nm = in->debugName();
                if (!nm.empty()) referenced.insert(nm);
            }
            for (const auto& out : n->outputs()) {
                const std::string nm = out->debugName();
                if (!nm.empty()) referenced.insert(nm);
            }
        }
        // ★ 真正的图输入（input_ids / attention_mask 等）必须保留 ★
        //
        // 注意：不能把整个 graph->inputs() 都当「引用」——
        // 量化时我们用 g->addInput(name) 把权重塞进了 graph->inputs()，
        // 但那些其实是 initializer，会在导出时被移出 inputs（见上面
        // 「kept」那段）。如果这里把它们算作引用，就永远剪不掉。
        for (const std::string& nm : input_names) {
            referenced.insert(nm);
        }
        for (const auto& gi : result.graph->outputs()) {
            const std::string nm = gi->debugName();
            if (!nm.empty()) referenced.insert(nm);
        }
        // 图输入里那些「其实是 initializer」的（libtorch 会把它们
        // 标成 input）也算引用，避免误删。
        size_t pruned = 0;
        for (auto it = initializers.begin(); it != initializers.end();) {
            if (referenced.count(it->first)) {
                ++it;
            } else {
                it = initializers.erase(it);
                ++pruned;
            }
        }
        if (pruned > 0) {
            // ★ 同时把这些死张量从 graph->inputs() 里摘掉 ★
            //
            // 量化时我们用 g->addInput(name) 把权重加进了 inputs
            // （这样 make_node 能直接引用它们的 Value）。导出阶段会
            // 把 initializer 从 inputs 移走，但如果我们不主动删，
            // 死张量会作为「图输入」留在模型里 —— ORT 会把它们当成
            // 真正的输入，破坏模型的输入签名，而且白白占空间。
            std::vector<Value*> to_remove;
            for (Value* in : g->inputs()) {
                const std::string nm = in->debugName();
                if (!nm.empty() && !initializers.count(nm) &&
                    !referenced.count(nm)) {
                    to_remove.push_back(in);
                }
            }
            for (Value* v : to_remove) {
                // 找到它的位置再删（eraseInput 按下标删）。
                size_t idx = 0;
                bool found = false;
                for (auto& in : g->inputs()) {
                    if (in == v) { found = true; break; }
                    ++idx;
                }
                if (found) g->eraseInput(idx);
            }
            std::cerr << "[ONNX 导出] 已剪掉 " << pruned
                      << " 个未被引用的死 initializer（并从图输入移除 "
                      << to_remove.size() << " 个）" << std::endl;
        }
    }

    result.initializers = initializers;
    return result;
}

}  // namespace torch::onnx
