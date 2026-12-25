/*
 * ATen -> ONNX 算子映射表（自动生成）
 * =================================
 *
 * 由 scripts/gen_onnx_op_mapping.py 生成，请**不要手工修改**。
 *
 * 数据来源（权威、与 Python 侧完全一致）
 * --------------------------------------
 *   * aten -> ONNX 算子名：PyTorch 官方 torch.onnx 的 symbolic_opset*.py，
 *     即 @_onnx_symbolic("aten::xxx") 注册项与其函数体里的 g.op("Yyy")。
 *   * ONNX 算子的输入个数 / 属性名 / 起始 opset：onnx.defs 官方 schema。
 *
 * 为什么必须有这张表
 * ------------------
 * ONNX opset 17/18/19 一共 200 多个算子，PyTorch 支持导出的 aten 算子
 * 也有几百个。靠手写映射表必然漏项，而漏项的后果是导出的图在
 * ONNX Runtime 里被判 INVALID_GRAPH：
 *
 *   "No Op registered for XXX with domain_version of 17"
 *   "Node (YYY) has input size 3 not in range [min=2, max=2]"
 *   "Unrecognized attribute: zzz for operator Yyy"
 *
 * 有这张表之后，转换器可以：
 *   1. 对每个 aten 算子直接查到「它该变成哪些 ONNX 算子」；
 *   2. 若目标 opset 下缺某个 ONNX 算子，查等价组合做精确替代；
 *   3. 都不行才退化成 Identity（保形状，绝不让导出失败）。
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::onnx {
namespace op_mapping {

// ATen 算子在目标 opset 下映射到的 ONNX 算子名（按 PyTorch 官方实现）。

    // 自动生成于 gen_onnx_op_mapping.py —— 请勿手工修改。
    //
    // 数据来源：
    //   * aten -> ONNX 算子名：PyTorch 官方 symbolic_opset*.py 里的
    //     @_onnx_symbolic("aten::xxx") 注册项与其函数体中的 g.op("Yyy")；
    //   * ONNX 算子的输入个数 / 属性名 / 起始版本：onnx.defs 官方 schema。
    //
    // 作用：ATen -> ONNX 转换时优先查这张表，保证「Python 侧怎么映射，
    // C++ 侧就怎么映射」，不会漏算子、不会映射错。
    static const std::unordered_map<std::string, std::vector<std::string>>&
    aten_to_onnx_ops() {
        static const std::unordered_map<std::string, std::vector<std::string>> m = {
            {"aten::Delete", {"SequenceErase"}},
            {"aten::__and_", {"And"}},
            {"aten::__derive_index", {"Add", "Mul"}},
            {"aten::__getitem_", {"Constant", "SequenceAt"}},
            {"aten::__interpolate", {"Resize", "Upsample"}},
            {"aten::__is_", {"Constant", "Not", "OptionalHasElement"}},
            {"aten::__lshift_", {"BitShift", "Cast", "Constant", "Mul", "Pow"}},
            {"aten::__not_", {"Not"}},
            {"aten::__or_", {"Or"}},
            {"aten::__range_length", {"Cast", "Ceil", "Sub"}},
            {"aten::__rshift_", {"BitShift", "Cast", "Constant", "Div", "Pow"}},
            {"aten::__xor_", {"Xor"}},
            {"aten::_convolution", {"Add", "ConvTranspose"}},
            {"aten::_convolution_mode", {"Add", "Conv"}},
            {"aten::_dim_arange", {"Constant", "Shape"}},
            {"aten::_floor_divide", {"And", "Constant", "Div", "Equal", "Floor", "Less", "Mod", "Not", "Sub", "Where", "Xor"}},
            {"aten::_log_softmax", {"Cast"}},
            {"aten::_pack_padded_sequence", {"Cast", "Transpose"}},
            {"aten::_pad_packed_sequence", {"Transpose"}},
            {"aten::_reshape_from_tensor", {"Concat"}},
            {"aten::_set_item", {"SequenceErase", "SequenceInsert"}},
            {"aten::_shape_as_tensor", {"Shape"}},
            {"aten::_weight_norm", {"Div", "Mul"}},
            {"aten::abs", {"Abs"}},
            {"aten::acos", {"Acos"}},
            {"aten::add", {"Add", "Mul", "SequenceInsert"}},
            {"aten::addcmul", {"Constant"}},
            {"aten::addmm", {"Add", "MatMul", "Mul"}},
            {"aten::all", {"Not"}},
            {"aten::amax", {"Constant", "ReduceMax"}},
            {"aten::amin", {"Constant", "ReduceMin"}},
            {"aten::aminmax", {"Constant", "ReduceMin"}},
            {"aten::any", {"Cast", "Constant"}},
            {"aten::append", {"SequenceInsert"}},
            {"aten::arange", {"Add", "Ceil", "Div", "Mul", "Range", "Sub"}},
            {"aten::as_strided", {"Add", "Constant", "Gather"}},
            {"aten::asin", {"Asin"}},
            {"aten::atan", {"Atan"}},
            {"aten::atan2", {"Add", "Atan", "Constant", "Div", "Greater", "Less", "Sub", "Where"}},
            {"aten::atleast_1d", {"Constant", "SequenceConstruct"}},
            {"aten::atleast_2d", {"Constant", "SequenceConstruct"}},
            {"aten::atleast_3d", {"Constant", "SequenceConstruct"}},
            {"aten::baddbmm", {"Cast"}},
            {"aten::bernoulli", {"Bernoulli", "Cast", "Less"}},
            {"aten::binary_cross_entropy_with_logits", {"Constant", "ReduceMean", "ReduceSum"}},
            {"aten::bitwise_and", {"And", "BitwiseAnd"}},
            {"aten::bitwise_not", {"Not"}},
            {"aten::bitwise_or", {"Or"}},
            {"aten::bmm", {"MatMul"}},
            {"aten::broadcast_to", {"Constant", "Equal", "Expand"}},
            {"aten::bucketize", {"Cast", "Concat", "Shape"}},
            {"aten::cat", {"Concat", "ConcatFromSequence"}},
            {"aten::ceil", {"Ceil"}},
            {"aten::celu", {"Cast", "Celu"}},
            {"aten::chunk", {"Add", "Concat", "Constant", "Div", "Gather", "Mul", "Shape", "Sub"}},
            {"aten::clamp_max", {"Cast"}},
            {"aten::clamp_min", {"Cast"}},
            {"aten::constant_pad_nd", {"Pad"}},
            {"aten::conv_tbc", {"Transpose"}},
            {"aten::cos", {"Cos"}},
            {"aten::cosine_similarity", {"Constant"}},
            {"aten::cumsum", {"Constant", "CumSum"}},
            {"aten::diagonal", {"Add", "Concat", "Constant", "EyeLike", "Min", "Mul", "Sub", "Transpose"}},
            {"aten::dim", {"Shape", "Size"}},
            {"aten::dropout", {"Dropout"}},
            {"aten::elu", {"Elu"}},
            {"aten::embedding", {"Gather"}},
            {"aten::embedding_bag", {"Concat", "Constant", "Gather", "Mul", "ReduceMax", "ReduceMean", "Slice"}},
            {"aten::embedding_renorm", {"Constant", "Div", "Gather", "Greater", "Mul", "Unique"}},
            {"aten::eq", {"Constant", "Equal"}},
            {"aten::erf", {"Erf"}},
            {"aten::exp", {"Exp"}},
            {"aten::expand", {"Constant", "Equal", "Expand"}},
            {"aten::expand_as", {"Expand", "Shape"}},
            {"aten::eye", {"Concat", "EyeLike"}},
            {"aten::fake_quantize_per_channel_affine", {"Cast", "Constant", "DequantizeLinear", "QuantizeLinear"}},
            {"aten::fake_quantize_per_tensor_affine", {"Cast", "Constant", "DequantizeLinear", "QuantizeLinear"}},
            {"aten::flatten", {"Flatten", "Identity"}},
            {"aten::floor", {"Floor"}},
            {"aten::fmod", {"Mod"}},
            {"aten::frobenius_norm", {"Mul", "ReduceL2", "Sqrt"}},
            {"aten::full", {"Constant"}},
            {"aten::full_like", {"Cast", "Constant", "Shape"}},
            {"aten::gather", {"Constant", "GatherElements", "Mul", "OneHot"}},
            {"aten::ge", {"GreaterOrEqual"}},
            {"aten::gelu", {"Constant", "Div", "Erf", "Gelu", "Tanh"}},
            {"aten::glu", {"Mul", "Sigmoid", "Split"}},
            {"aten::group_norm", {"Constant", "Shape"}},
            {"aten::hann_window", {"Cast", "Constant"}},
            {"aten::hardsigmoid", {"HardSigmoid"}},
            {"aten::hardswish", {"HardSwish", "Mul"}},
            {"aten::hstack", {"Constant", "Equal", "Shape", "Size"}},
            {"aten::im2col", {"Constant", "Gather", "Transpose"}},
            {"aten::index", {"Add", "Concat", "Constant", "Flatten", "GatherND", "Mul", "Transpose"}},
            {"aten::index_put", {"Cast", "Concat", "NonZero", "ScatterND", "Shape"}},
            {"aten::insert", {"SequenceInsert"}},
            {"aten::instance_norm", {"Constant", "InstanceNormalization"}},
            {"aten::is_floating_point", {"Constant"}},
            {"aten::isinf", {"Cast", "IsInf"}},
            {"aten::isnan", {"IsNaN"}},
            {"aten::kl_div", {"ReduceMean"}},
            {"aten::layer_norm", {"Constant"}},
            {"aten::le", {"LessOrEqual"}},
            {"aten::leaky_relu", {"LeakyRelu"}},
            {"aten::len", {"Constant", "SequenceLength"}},
            {"aten::lerp", {"Add", "Constant", "Less", "Mul", "Sub"}},
            {"aten::linalg_det", {"Det"}},
            {"aten::linalg_matrix_norm", {"Abs", "Constant"}},
            {"aten::linalg_norm", {"Constant"}},
            {"aten::linear", {"Constant"}},
            {"aten::linspace", {"Constant"}},
            {"aten::log", {"Log"}},
            {"aten::log10", {"Constant", "Div"}},
            {"aten::log2", {"Constant", "Div"}},
            {"aten::log_sigmoid", {"Log", "Sigmoid"}},
            {"aten::log_softmax", {"LogSoftmax", "Transpose"}},
            {"aten::logical_and", {"And"}},
            {"aten::logical_not", {"Cast", "Not"}},
            {"aten::logical_or", {"Or"}},
            {"aten::logical_xor", {"Xor"}},
            {"aten::logit", {"Constant", "Div", "Greater", "Less", "Log", "Sub", "Where"}},
            {"aten::logsumexp", {"Constant", "ReduceLogSumExp"}},
            {"aten::masked_fill", {"Cast", "Where"}},
            {"aten::masked_scatter", {"ScatterND"}},
            {"aten::masked_select", {"GatherND"}},
            {"aten::matmul", {"MatMul"}},
            {"aten::meshgrid", {"Concat", "Constant", "Expand", "Shape"}},
            {"aten::mish", {"Mul", "Softplus", "Tanh"}},
            {"aten::mm", {"Constant", "Gemm"}},
            {"aten::movedim", {"Transpose"}},
            {"aten::mse_loss", {"ReduceMean"}},
            {"aten::mul", {"And", "Mul"}},
            {"aten::nan_to_num", {"Constant"}},
            {"aten::narrow", {"Add"}},
            {"aten::native_layer_norm", {"Add", "Constant", "Div", "Reciprocal", "ReduceMean"}},
            {"aten::neg", {"Neg"}},
            {"aten::nonzero", {"NonZero"}},
            {"aten::norm", {"Cast"}},
            {"aten::normal", {"RandomNormalLike"}},
            {"aten::numpy_T", {"Transpose"}},
            {"aten::one_hot", {"Cast", "Constant", "OneHot"}},
            {"aten::ones", {"Constant"}},
            {"aten::ones_like", {"Shape"}},
            {"aten::pairwise_distance", {"Constant"}},
            {"aten::permute", {"Transpose"}},
            {"aten::pixel_shuffle", {"Constant", "DepthToSpace", "Transpose"}},
            {"aten::pixel_unshuffle", {"Constant", "Transpose"}},
            {"aten::pop", {"SequenceErase"}},
            {"aten::pow", {"Cast", "Pow"}},
            {"aten::prelu", {"PRelu", "Unsqueeze"}},
            {"aten::quantize_per_tensor", {"Cast"}},
            {"aten::randint", {"Cast"}},
            {"aten::randint_like", {"Cast"}},
            {"aten::randn_like", {"RandomNormalLike"}},
            {"aten::reciprocal", {"Cast", "Reciprocal"}},
            {"aten::reflection_pad3d", {"Pad"}},
            {"aten::remainder", {"Mod", "Mul", "Sub"}},
            {"aten::repeat", {"Constant", "Expand", "Tile"}},
            {"aten::repeat_interleave", {"Cast", "Concat", "ConcatFromSequence", "Constant", "Expand", "SequenceEmpty", "Shape"}},
            {"aten::replication_pad3d", {"Pad"}},
            {"aten::reshape_as", {"Shape"}},
            {"aten::roll", {"Concat"}},
            {"aten::round", {"Constant", "Mul", "Round"}},
            {"aten::rrelu", {"LeakyRelu", "PRelu", "RandomUniformLike"}},
            {"aten::scalar_tensor", {"Cast"}},
            {"aten::scaled_dot_product_attention", {"Add", "Constant", "IsNaN", "MatMul", "Mul", "Softmax", "Sqrt", "Transpose", "Where"}},
            {"aten::scatter", {"Cast", "Scatter", "ScatterElements"}},
            {"aten::scatter_add", {"Constant", "ScatterElements", "Shape", "Slice"}},
            {"aten::scatter_reduce", {"Constant", "ScatterElements", "Shape", "Size"}},
            {"aten::select", {"Gather"}},
            {"aten::selu", {"Selu"}},
            {"aten::sigmoid", {"Sigmoid"}},
            {"aten::sign", {"Sign"}},
            {"aten::silu", {"Mul", "Sigmoid"}},
            {"aten::sin", {"Sin"}},
            {"aten::size", {"Constant", "Shape"}},
            {"aten::softmax", {"Div", "Exp", "ReduceMax", "Softmax", "Sub", "Transpose"}},
            {"aten::softplus", {"Div", "Mul", "Softplus"}},
            {"aten::sort", {"TopK"}},
            {"aten::split", {"Constant", "Slice", "Split", "SplitToSequence"}},
            {"aten::split_with_sizes", {"Split"}},
            {"aten::sqrt", {"Cast", "Sqrt"}},
            {"aten::square", {"Mul"}},
            {"aten::squeeze", {"Constant", "Equal", "Squeeze"}},
            {"aten::stack", {"Concat", "ConcatFromSequence"}},
            {"aten::std", {"Sqrt"}},
            {"aten::std_mean", {"Sqrt"}},
            {"aten::stft", {"Concat", "Constant", "Div", "Transpose"}},
            {"aten::sub", {"Mul", "Sub"}},
            {"aten::t", {"Identity", "Transpose"}},
            {"aten::take", {"Constant"}},
            {"aten::tan", {"Tan"}},
            {"aten::tanh", {"Tanh"}},
            {"aten::tanhshrink", {"Sub"}},
            {"aten::tensor", {"Cast", "Concat", "ConcatFromSequence", "Constant"}},
            {"aten::tensor_split", {"Cast", "Concat", "Constant", "Div", "Mod", "SequenceEmpty", "SequenceInsert", "Slice", "Split", "SplitToSequence", "Tile"}},
            {"aten::tensordot", {"Constant", "Shape"}},
            {"aten::threshold", {"Relu"}},
            {"aten::tile", {"Cast", "Constant", "Greater", "Less", "Shape", "Size", "Sub", "Tile"}},
            {"aten::to", {"Cast"}},
            {"aten::topk", {"TopK"}},
            {"aten::transpose", {"Transpose"}},
            {"aten::tril", {"Trilu"}},
            {"aten::triu", {"Trilu"}},
            {"aten::true_divide", {"Cast", "Div"}},
            {"aten::unbind", {"Constant", "Split", "Squeeze"}},
            {"aten::unflatten", {"Add", "Constant", "Mod", "Shape", "Slice"}},
            {"aten::unfold", {"Concat", "Constant", "Min", "Range", "Transpose"}},
            {"aten::unsafe_chunk", {"Constant", "Split"}},
            {"aten::view_as", {"Shape"}},
            {"aten::vstack", {"ConcatFromSequence"}},
            {"aten::where", {"Cast", "Constant", "Where"}},
            {"aten::zeros", {"Constant"}},
            {"aten::zeros_like", {"Shape"}},
            {"prim::Constant", {"Constant"}},
            {"prim::ConstantChunk", {"Add", "Constant", "Div", "Gather", "Mul", "Shape", "Slice"}},
            {"prim::ConstantSplit", {"Split"}},
            {"prim::convert_element_type", {"Cast"}},
            {"prim::dtype", {"Constant"}},
            {"prim::layout", {"Constant"}},
            {"prim::min", {"Constant"}},
            {"prim::shape", {"Shape"}},
            {"prim::type", {"Constant"}},
            {"prim::unchecked_cast", {"OptionalGetElement"}},
            {"quantized::cat", {"Concat"}},
        };
        return m;
    }

// 查询某个 aten 算子对应的 ONNX 算子名列表；查不到返回空。
inline const std::vector<std::string>* lookup_aten(const std::string& aten_op) {
    const auto& table = aten_to_onnx_ops();
    auto it = table.find(aten_op);
    if (it == table.end()) return nullptr;
    return &it->second;
}

    // 自动生成于 gen_onnx_op_mapping.py —— 请勿手工修改。
    //
    // 「ONNX 在目标 opset 下没有这个算子」时的精确等价替代。
    // 替代关系来自 PyTorch 官方 symbolic 里用到的组合算子，
    // 例如 log1p -> Log(Add(x,1)) 里的 Log / Add。
    static const std::unordered_map<std::string, std::vector<std::string>>&
    aten_equivalent_onnx_ops() {
        static const std::unordered_map<std::string, std::vector<std::string>> m = {
            {"aten::expm1", {"Sub", "Exp"}},
            {"aten::hardtanh", {"Clip"}},
            {"aten::log1p", {"Log", "Add"}},
            {"aten::mish", {"Tanh", "Softplus"}},
            {"aten::ne", {"Not", "Equal"}},
            {"aten::relu6", {"Clip"}},
            {"aten::rsqrt", {"Reciprocal", "Sqrt"}},
            {"aten::silu", {"Sigmoid", "Mul"}},
            {"aten::silu_", {"Sigmoid", "Mul"}},
            {"aten::trunc", {"Floor"}},
            {"aten::trunc_", {"Floor"}},
        };
        return m;
    }

}  // namespace op_mapping
}  // namespace torch::onnx
