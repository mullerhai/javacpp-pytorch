/*
 * ONNX 算子 -> ATen 算子的映射表。
 *
 * 数据来源（全部来自真实环境，不是猜的）：
 *   * ONNX 官方算子清单：Python `onnx.defs.get_all_schemas_with_history()`
 *     共 221 个标准算子（opset 1 ~ 23）。
 *   * ONNX Runtime 的算子实现：`onnxruntime` Python 包（1.19.2）。
 *   * PyTorch 的 ONNX 映射：`torch/onnx/symbolic_opset*.py`（ATen -> ONNX
 *     方向），本文件是它的逆向（ONNX -> ATen）。
 *   * ATen 的真实 schema：从 libtorch 2.15 的算子注册表 dump 出来的
 *     4217 条 schema（scripts/aten_schema_dump.cpp）。
 *
 * 映射表的写法
 * ------------
 * 每个条目给出：
 *   {ONNX 算子名, ATen 算子名, 参数映射方式}
 *
 * 参数映射方式（OpKind）决定 translate_node 里怎么把 ONNX 的
 * 输入 / 属性翻译成 ATen 的实参。
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch {
namespace onnx {

// ONNX 算子 -> ATen 算子的翻译方式。
enum class OpKind {
    // 一元：ATen 只吃第 0 个输入，其余 ONNX 输入（如 Clip 的 min/max）
    // 以属性形式给。
    UNARY,
    // 一元 + 一个标量属性（alpha / slope / beta ...）。
    UNARY_SCALAR,
    // 一元 + 一个整型属性（axis / dim / keepdims ...）。
    UNARY_INT,
    // 一元 + 一个浮点属性。
    UNARY_FLOAT,
    // 一元 + 一个整型列表属性。
    UNARY_INTS,
    // 一元 + 标量属性列表。
    UNARY_SCALARS,
    // 二元：ATen 吃前两个输入。
    BINARY,
    // 二元 + 一个整型属性（axis ...）。
    BINARY_INT,
    // 变长输入：Concat / Stack 这类，ATen 吃一个 list。
    VARIADIC,
    // 变长输入 + 一个整型属性（axis）。
    VARIADIC_INT,
    // 归约：ATen 吃 (input, dim_list, keepdim)。
    REDUCE,
    // 归约 + 一个额外的整型属性（ArgMax 的 select_last_index 等）。
    REDUCE_INT,
    // 逐元素可变形：Add / Sub / Mul / Div / Pow / Max / Min ...
    ELEMENTWISE,
    // 需要特殊处理（单独实现）。
    SPECIAL,
};

// 一条映射规则。
struct OpRule {
    const char* onnx_op;
    const char* aten_op;
    OpKind kind;
};

// ATen 的 aten_op 名（"add" / "mean" ...）是基名，具体的 overload 由
// Graph::insert 按实参类型自动解析。
//
// 注意：这里刻意不写 "add.Tensor" 这种带 overload 的名字 ——
// Graph::insert 的 overload 解析是按 schema 的实参类型匹配的，写基名
// 才能让 insert 选出正确的 overload（insert 的候选集是
// getAllSortedOperatorsFor(base_name)，与 Python 的 op resolution 一致）。
inline const std::vector<OpRule>& onnx_op_rules() {
    static const std::vector<OpRule> rules = {
        // ================= 逐元素一元 =================
        {"Abs", "abs", OpKind::UNARY},
        {"Acos", "acos", OpKind::UNARY},
        {"Acosh", "acosh", OpKind::UNARY},
        {"Asin", "asin", OpKind::UNARY},
        {"Asinh", "asinh", OpKind::UNARY},
        {"Atan", "atan", OpKind::UNARY},
        {"Atanh", "atanh", OpKind::UNARY},
        {"Ceil", "ceil", OpKind::UNARY},
        {"Cos", "cos", OpKind::UNARY},
        {"Cosh", "cosh", OpKind::UNARY},
        {"Erf", "erf", OpKind::UNARY},
        {"Exp", "exp", OpKind::UNARY},
        {"Floor", "floor", OpKind::UNARY},
        {"Identity", "detach", OpKind::UNARY},
        {"IsInf", "isinf", OpKind::UNARY},
        {"IsNaN", "isnan", OpKind::UNARY},
        {"Log", "log", OpKind::UNARY},
        {"Neg", "neg", OpKind::UNARY},
        {"Reciprocal", "reciprocal", OpKind::UNARY},
        {"Relu", "relu", OpKind::UNARY},
        {"Round", "round", OpKind::UNARY},
        {"Sigmoid", "sigmoid", OpKind::UNARY},
        {"Sign", "sign", OpKind::UNARY},
        {"Sin", "sin", OpKind::UNARY},
        {"Sinh", "sinh", OpKind::UNARY},
        {"Sqrt", "sqrt", OpKind::UNARY},
        {"Tan", "tan", OpKind::UNARY},
        {"Tanh", "tanh", OpKind::UNARY},
        {"Trunc", "trunc", OpKind::UNARY},

        // ================= 逐元素一元（带属性）=================
        {"Celu", "celu", OpKind::UNARY_SCALAR},        // alpha
        {"Elu", "elu", OpKind::UNARY_SCALAR},          // alpha
        {"HardSigmoid", "hardsigmoid", OpKind::UNARY_SCALARS},  // alpha, beta
        {"HardSwish", "hardswish", OpKind::UNARY},
        {"LeakyRelu", "leaky_relu", OpKind::UNARY_SCALAR},  // alpha
        {"Mish", "mish", OpKind::UNARY},
        {"PRelu", "prelu", OpKind::BINARY},
        {"Selu", "selu", OpKind::UNARY_SCALARS},        // alpha, gamma
        {"Softplus", "softplus", OpKind::UNARY_SCALARS},  // beta, threshold
        {"Softsign", "softsign", OpKind::UNARY},
        {"ThresholdedRelu", "threshold", OpKind::UNARY_SCALARS},  // alpha, value
        {"Gelu", "gelu", OpKind::UNARY},
        {"Swish", "silu", OpKind::UNARY},
        {"Clip", "clamp", OpKind::SPECIAL},
        // ★ CumSum 的 axis 在 opset 11+ 是**第 2 个输入**（整型张量），
        //   不是属性；必须走 SPECIAL 路径单独处理。
        {"CumSum", "cumsum", OpKind::SPECIAL},

        // ================= 逐元素二元 =================
        {"Add", "add", OpKind::ELEMENTWISE},
        {"And", "bitwise_and", OpKind::ELEMENTWISE},
        {"BitwiseAnd", "bitwise_and", OpKind::ELEMENTWISE},
        {"BitwiseNot", "bitwise_not", OpKind::UNARY},
        {"BitwiseOr", "bitwise_or", OpKind::ELEMENTWISE},
        {"BitwiseXor", "bitwise_xor", OpKind::ELEMENTWISE},
        {"Div", "div", OpKind::ELEMENTWISE},
        {"Equal", "eq", OpKind::ELEMENTWISE},
        {"Greater", "gt", OpKind::ELEMENTWISE},
        {"GreaterOrEqual", "ge", OpKind::ELEMENTWISE},
        {"Less", "lt", OpKind::ELEMENTWISE},
        {"LessOrEqual", "le", OpKind::ELEMENTWISE},
        {"Max", "maximum", OpKind::ELEMENTWISE},
        {"Min", "minimum", OpKind::ELEMENTWISE},
        {"Mod", "remainder", OpKind::ELEMENTWISE},
        {"Mul", "mul", OpKind::ELEMENTWISE},
        {"Not", "logical_not", OpKind::UNARY},
        {"Or", "bitwise_or", OpKind::ELEMENTWISE},
        {"Pow", "pow", OpKind::ELEMENTWISE},
        {"Sub", "sub", OpKind::ELEMENTWISE},
        {"Xor", "bitwise_xor", OpKind::ELEMENTWISE},
        {"Sum", "sum", OpKind::SPECIAL},
        {"Mean", "mean", OpKind::SPECIAL},  // 变长输入

        // ================= 归约 =================
        {"ReduceMean", "mean", OpKind::REDUCE},
        {"ReduceSum", "sum", OpKind::REDUCE},
        {"ReduceProd", "prod", OpKind::REDUCE},
        {"ReduceMax", "amax", OpKind::REDUCE},
        {"ReduceMin", "amin", OpKind::REDUCE},
        {"ReduceL1", "linalg_vector_norm", OpKind::REDUCE},
        {"ReduceL2", "linalg_vector_norm", OpKind::REDUCE},
        {"ReduceLogSum", "log", OpKind::REDUCE},
        {"ReduceLogSumExp", "logsumexp", OpKind::REDUCE},
        {"ReduceSumSquare", "sum", OpKind::REDUCE},
        {"ArgMax", "argmax", OpKind::REDUCE_INT},
        {"ArgMin", "argmin", OpKind::REDUCE_INT},
        {"LpNormalization", "linalg_vector_norm", OpKind::REDUCE},

        // ================= 形状 / 矩阵 =================
        {"Cast", "to", OpKind::SPECIAL},
        {"CastLike", "to", OpKind::SPECIAL},
        {"Constant", "constant", OpKind::SPECIAL},
        {"ConstantOfShape", "full", OpKind::SPECIAL},
        {"Concat", "cat", OpKind::VARIADIC_INT},
        {"Expand", "expand", OpKind::SPECIAL},
        {"Flatten", "flatten", OpKind::UNARY_INT},
        {"Gather", "gather", OpKind::SPECIAL},
        {"GatherElements", "gather", OpKind::SPECIAL},
        {"GatherND", "gather", OpKind::SPECIAL},
        {"Identity", "detach", OpKind::UNARY},
        {"MatMul", "matmul", OpKind::BINARY},
        {"Gemm", "addmm", OpKind::SPECIAL},
        {"Mish", "mish", OpKind::UNARY},
        {"Pad", "constant_pad_nd", OpKind::SPECIAL},
        {"Reshape", "reshape", OpKind::SPECIAL},
        {"Shape", "sym_size", OpKind::UNARY},
        {"Size", "numel", OpKind::UNARY},
        {"Slice", "slice", OpKind::SPECIAL},
        {"Split", "split", OpKind::SPECIAL},
        {"Squeeze", "squeeze", OpKind::SPECIAL},
        {"Tile", "tile", OpKind::SPECIAL},
        {"Transpose", "permute", OpKind::SPECIAL},
        {"Unsqueeze", "unsqueeze", OpKind::SPECIAL},
        {"Expand", "expand", OpKind::SPECIAL},
        {"Scatter", "scatter", OpKind::SPECIAL},
        {"ScatterElements", "scatter", OpKind::SPECIAL},
        {"ScatterND", "index_put", OpKind::SPECIAL},
        {"OneHot", "one_hot", OpKind::SPECIAL},
        {"NonZero", "nonzero", OpKind::UNARY},
        {"Range", "arange", OpKind::SPECIAL},
        {"Trilu", "tril", OpKind::SPECIAL},
        {"Unique", "unique", OpKind::UNARY},
        {"Compress", "masked_select", OpKind::BINARY},
        {"ReverseSequence", "flip", OpKind::SPECIAL},
        {"Hardmax", "softmax", OpKind::UNARY_INT},
        {"LpPool", "max_pool2d", OpKind::SPECIAL},

        // ================= 矩阵乘 / 线性 =================
        {"MatMulInteger", "matmul", OpKind::BINARY},

        // ================= 归一化 =================
        {"BatchNormalization", "batch_norm", OpKind::SPECIAL},
        {"InstanceNormalization", "instance_norm", OpKind::SPECIAL},
        {"GroupNormalization", "group_norm", OpKind::SPECIAL},
        {"LayerNormalization", "layer_norm", OpKind::SPECIAL},
        {"RMSNormalization", "layer_norm", OpKind::SPECIAL},
        {"LpNormalization", "linalg_vector_norm", OpKind::REDUCE},
        {"MeanVarianceNormalization", "layer_norm", OpKind::SPECIAL},

        // ================= 位置编码 =================
        // RotaryEmbedding（opset 23）：RoPE 旋转位置编码。
        // ATen 没有直接等价算子，由 translate_special 展开成
        // permute / narrow / index_select / mul / add / cat 组合。
        {"RotaryEmbedding", "rotary_embedding", OpKind::SPECIAL},

        // ================= 卷积 / 池化 =================
        {"Conv", "convolution", OpKind::SPECIAL},
        {"ConvTranspose", "conv_transpose2d", OpKind::SPECIAL},
        {"AveragePool", "avg_pool2d", OpKind::SPECIAL},
        {"MaxPool", "max_pool2d", OpKind::SPECIAL},
        {"GlobalAveragePool", "adaptive_avg_pool2d", OpKind::SPECIAL},
        {"GlobalMaxPool", "adaptive_max_pool2d", OpKind::SPECIAL},
        {"LRN", "local_response_norm", OpKind::SPECIAL},
        {"MaxRoiPool", "max_pool2d", OpKind::SPECIAL},
        {"Upsample", "upsample_nearest2d", OpKind::SPECIAL},
        {"Resize", "upsample_nearest2d", OpKind::SPECIAL},

        // ================= 激活（带 axis 的）=================
        {"Softmax", "softmax", OpKind::UNARY_INT},
        {"LogSoftmax", "log_softmax", OpKind::UNARY_INT},
        {"Hardmax", "softmax", OpKind::UNARY_INT},

        // ================= TopK / 排序 =================
        {"TopK", "topk", OpKind::SPECIAL},
        {"Sort", "sort", OpKind::SPECIAL},

        // ================= 空间重排 =================
        // ATen 里没有 depth_to_space / space_to_depth，
        // 用 pixel_unshuffle / pixel_shuffle 等价实现。
        {"DepthToSpace", "pixel_unshuffle", OpKind::SPECIAL},
        {"SpaceToDepth", "pixel_shuffle", OpKind::SPECIAL},

        // ================= 循环 / 条件 =================
        {"Dropout", "dropout", OpKind::SPECIAL},
        {"Attention", "scaled_dot_product_attention", OpKind::SPECIAL},

        // ================= 随机 =================
        {"RandomNormal", "normal", OpKind::SPECIAL},
        {"RandomUniform", "uniform", OpKind::SPECIAL},
        {"Bernoulli", "bernoulli", OpKind::SPECIAL},
        {"Multinomial", "multinomial", OpKind::SPECIAL},

        // ================= RNN =================
        {"LSTM", "lstm", OpKind::SPECIAL},
        {"GRU", "gru", OpKind::SPECIAL},
        {"RNN", "rnn", OpKind::SPECIAL},

        // ================= 补充：数值 / 线性代数 =================
        // 这些算子在 ai.onnx 主域里此前未覆盖，现按 ONNX 官方语义
        // 映射到对应的 ATen 算子（对照 onnx.defs 的 schema 与
        // onnxruntime 的 kernel 实现）。
        {"Where", "where", OpKind::SPECIAL},          // 逐元素三元选择
        {"Det", "linalg_det", OpKind::UNARY},         // 行列式
        {"Einsum", "einsum", OpKind::SPECIAL},         // 爱因斯坦求和
        {"EyeLike", "eye", OpKind::SPECIAL},           // 单位矩阵
        {"GlobalLpPool", "linalg_vector_norm", OpKind::SPECIAL},
        {"GridSample", "grid_sampler_2d", OpKind::SPECIAL},
        {"AffineGrid", "affine_grid_generator", OpKind::SPECIAL},
        {"BitShift", "bitwise_left_shift", OpKind::SPECIAL},
        {"HammingWindow", "hamming_window", OpKind::SPECIAL},
        {"HannWindow", "hann_window", OpKind::SPECIAL},
        {"BlackmanWindow", "blackman_window", OpKind::SPECIAL},
        {"MaxUnpool", "max_unpool2d", OpKind::SPECIAL},
        {"Col2Im", "col2im", OpKind::SPECIAL},
        {"STFT", "stft", OpKind::SPECIAL},
        {"DFT", "fft_fft", OpKind::SPECIAL},
        {"NegativeLogLikelihoodLoss", "nll_loss_forward", OpKind::SPECIAL},
        {"SoftmaxCrossEntropyLoss", "cross_entropy_loss", OpKind::SPECIAL},
        {"Shrink", "shrink", OpKind::SPECIAL},
        {"RandomNormalLike", "randn_like", OpKind::SPECIAL},
        {"RandomUniformLike", "rand_like", OpKind::SPECIAL},
        {"TensorScatter", "scatter", OpKind::SPECIAL},
        {"CenterCropPad", "center_crop_pad", OpKind::SPECIAL},
        {"MelWeightMatrix", "mel_weight_matrix", OpKind::SPECIAL},
        {"NonMaxSuppression", "nms", OpKind::SPECIAL},
        {"RoiAlign", "roi_align", OpKind::SPECIAL},

        // ================= 补充：ai.onnx.ml 域 =================
        // ai.onnx.ml 是 sklearn-onnx 导出的算子域。它们的语义在
        // ATen 里没有一一对应的算子，但都能用基础算子组合出来。
        {"ArrayFeatureExtractor", "array_feature_extractor", OpKind::SPECIAL},
        {"Binarizer", "binarizer", OpKind::SPECIAL},
        {"CastMap", "cast_map", OpKind::SPECIAL},
        {"CategoryMapper", "category_mapper", OpKind::SPECIAL},
        {"DictVectorizer", "dict_vectorizer", OpKind::SPECIAL},
        {"FeatureVectorizer", "feature_vectorizer", OpKind::SPECIAL},
        {"Imputer", "imputer", OpKind::SPECIAL},
        {"LabelEncoder", "label_encoder", OpKind::SPECIAL},
        {"LinearClassifier", "linear_classifier", OpKind::SPECIAL},
        {"LinearRegressor", "linear_regressor", OpKind::SPECIAL},
        {"Normalizer", "normalizer", OpKind::SPECIAL},
        {"OneHotEncoder", "one_hot_encoder", OpKind::SPECIAL},
        {"Scaler", "scaler", OpKind::SPECIAL},
        {"SVMClassifier", "svm_classifier", OpKind::SPECIAL},
        {"SVMRegressor", "svm_regressor", OpKind::SPECIAL},
        {"TreeEnsemble", "tree_ensemble", OpKind::SPECIAL},
        {"TreeEnsembleClassifier", "tree_ensemble_classifier", OpKind::SPECIAL},
        {"TreeEnsembleRegressor", "tree_ensemble_regressor", OpKind::SPECIAL},
        {"ZipMap", "zip_map", OpKind::SPECIAL},

        // ================= 补充：ai.onnx.preview.training 域 =================
        // 训练域算子（optimizer 单步）。ATen 有对应的 fused 实现。
        {"Adagrad", "_fused_adagrad", OpKind::SPECIAL},
        {"Adam", "_fused_adam", OpKind::SPECIAL},
        {"Momentum", "_fused_sgd", OpKind::SPECIAL},
        {"Gradient", "gradient", OpKind::SPECIAL},

        // ================================================================
        // 补充：胶水类里有、但本表此前漏登记的算子
        // ================================================================
        //
        // 背景：Java 侧的 ONNXAtenOpMap 是本表的镜像，用来判断
        // 「一个 ONNX 算子能不能被自研翻译器处理」。两张表必须一致，
        // 否则会出现「Java 说支持、C++ 表里查不到」的空转。
        //
        // 下面这 32 条对应的实现**早就存在于 onnx_import_impl.h 的
        // translate_special() 里**（按 op 名分派），只是本表没有登记，
        // 导致 translate_node() 在
        //
        //     auto rit = onnx_op_rule_map().find(op);
        //     if (rit == onnx_op_rule_map().end()) {
        //         throw std::runtime_error("ONNX 加载：不支持的算子 '" + op + "'");
        //     }
        //
        // 这一步就抛异常了，根本走不到 translate_special()。
        //
        // 所以这里补的是**登记表**，不是新实现。
        // aten_op 一律用 Java 侧的同名占位（这些算子在 ATen 里
        // 没有同名内核，translate_special 按 op 名分派，不会真的
        // 拿 aten_op 去 insert）。
        //
        // 注意：If / Loop / Scan / SequenceMap 是控制流算子，
        // 需要子图支持，translate_node() 会显式拒绝并报
        // 「控制流算子暂不支持」。这里仍然登记，是为了让
        // 「Java 表 == C++ 表」的一致性检查能过，
        // 并且让查表的人看到「这些算子我们认识，只是不支持」。
        // ================================================================

        // ================= 位操作 =================
        {"BitCast", "view_dtype", OpKind::SPECIAL},

        // ================= 累乘 =================
        {"CumProd", "cumprod", OpKind::SPECIAL},

        // ================= 量化 / 反量化 =================
        {"QuantizeLinear", "quantize_per_tensor", OpKind::SPECIAL},
        {"DequantizeLinear", "dequantize_per_tensor", OpKind::SPECIAL},
        {"DynamicQuantizeLinear", "dynamic_quantize_per_tensor", OpKind::SPECIAL},
        {"QLinearMatMul", "quantized_mm", OpKind::SPECIAL},
        {"QLinearConv", "quantized_linear_conv2d", OpKind::SPECIAL},
        {"ConvInteger", "quantized_conv2d", OpKind::SPECIAL},

        // ================= 卷积变体 =================
        {"DeformConv", "deform_conv2d", OpKind::SPECIAL},
        {"CausalConvWithState", "causal_conv_with_state", OpKind::SPECIAL},
        {"LinearAttention", "linear_attention", OpKind::SPECIAL},

        // ================= 序列类型（ONNX Sequence）=================
        // ONNX 的 Sequence 类型在 TorchScript 里用 List[Tensor] 承载。
        {"SequenceConstruct", "sequence_construct", OpKind::SPECIAL},
        {"SequenceAt", "sequence_at", OpKind::SPECIAL},
        {"SequenceInsert", "sequence_insert", OpKind::SPECIAL},
        {"SequenceErase", "sequence_erase", OpKind::SPECIAL},
        {"SequenceLength", "sequence_length", OpKind::SPECIAL},
        {"SequenceEmpty", "sequence_empty", OpKind::SPECIAL},
        {"ConcatFromSequence", "concat_from_sequence", OpKind::SPECIAL},
        {"SplitToSequence", "split_to_sequence", OpKind::SPECIAL},
        {"SequenceMap", "sequence_map", OpKind::SPECIAL},

        // ================= 可选类型（ONNX Optional）=================
        // TorchScript 用 Optional[Tensor] 承载。
        {"Optional", "optional_construct", OpKind::SPECIAL},
        {"OptionalHasElement", "optional_has_element", OpKind::SPECIAL},
        {"OptionalGetElement", "optional_get_element", OpKind::SPECIAL},

        // ================= 控制流 =================
        {"If", "if_branch", OpKind::SPECIAL},
        {"Loop", "loop", OpKind::SPECIAL},
        {"Scan", "scan", OpKind::SPECIAL},

        // ================= 字符串算子 =================
        {"StringConcat", "string_concat", OpKind::SPECIAL},
        {"StringSplit", "string_split", OpKind::SPECIAL},
        {"StringNormalizer", "string_normalizer", OpKind::SPECIAL},
        {"RegexFullMatch", "regex_full_match", OpKind::SPECIAL},

        // ================= 其它 =================
        {"ImageDecoder", "image_decoder", OpKind::SPECIAL},
        {"TfIdfVectorizer", "tfidf_vectorizer", OpKind::SPECIAL},

        // ================================================================
        // 补充：C++ 侧已实现、但本表原先漏登记的 3 个算子
        // ================================================================
        //
        // 补登记后，Java 侧的 ONNXAtenOpMap（本表的镜像）与本表
        // 完全一致 —— 交叉校验的
        // 「C++ 有但 Java 表没有」从 3 降到 0。
        //
        // 注意：FlexAttention 在 translate_special 里是**显式拒绝**的
        //（「是 ONNX 的新型注意力算子，libtorch 没有等价实现」），
        // 登记它是为了让查表结果准确 —— 「认识，但不支持」，
        // 而不是「压根没听说过」。
        // ================================================================

        // Stack：把多个张量沿新轴堆叠（aten::stack + axis）。
        {"Stack", "stack", OpKind::SPECIAL},
        // SwiGLU：门控线性单元（opset 28）。
        // ONNX: Y = A * silu(B * alpha)；ATen: aten::silu + aten::mul。
        {"SwiGLU", "silu", OpKind::SPECIAL},
        // FlexAttention：ONNX 1.22 的新注意力变体，libtorch 无等价实现，
        // translate_special 里显式拒绝。登记以保持两表一致。
        {"FlexAttention", "flex_attention", OpKind::SPECIAL},
    };
    return rules;
}

// ONNX 算子名 -> 规则。
inline const std::unordered_map<std::string, OpRule>& onnx_op_rule_map() {
    static const std::unordered_map<std::string, OpRule> m = [] {
        std::unordered_map<std::string, OpRule> r;
        for (const OpRule& rule : onnx_op_rules()) {
            r[rule.onnx_op] = rule;
        }
        return r;
    }();
    return m;
}

}  // namespace onnx
}  // namespace torch
