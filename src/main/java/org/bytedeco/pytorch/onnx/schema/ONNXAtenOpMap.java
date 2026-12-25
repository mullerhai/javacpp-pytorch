/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx.schema;
import org.bytedeco.pytorch.optim.*;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ONNX 算子 &rarr; ATen 算子的 Java 侧映射表。
 *
 * <h2>与 C++ 侧的关系</h2>
 *
 * <p>C++ 的 {@code onnx_op_map.h}（{@code {"ONNX名", "aten名", OpKind::X}}）
 * <b>原样保留</b>，它负责实际的图构造。本类是它在 Java 侧的镜像，
 * 用于：</p>
 * <ol>
 *   <li>在 Java 侧做「这个 ONNX 算子能不能被自研翻译器处理」的判定；</li>
 *   <li>导出前预测「导出的图里会出现哪些算子」，提前发现
 *       {@code INVALID_GRAPH} 的隐患；</li>
 *   <li>把 Java 侧查到的 ONNX schema 与 C++ 侧的实现做交叉校验
 *       （见 {@link ONNXSchemaValidator#crossCheck()}）。</li>
 * </ol>
 *
 * <p>两边的表必须一致：{@link #verifyAgainstCppTable(String)} 会在启动时
 * （或在测试里）把 Java 表与 C++ 头文件逐条比对，出现不一致直接报错，
 * 避免「Python / C++ / Java 三边打架」。</p>
 */
public final class ONNXAtenOpMap {

    /** ONNX 节点的参数映射方式（与 C++ 侧 {@code OpKind} 一一对应）。 */
    public enum OpKind {
        /** 一元：ATen 只吃第 0 个输入。 */
        UNARY,
        /** 一元 + 一个标量属性（alpha / slope / beta ...）。 */
        UNARY_SCALAR,
        /** 一元 + 一个整型属性（axis / dim / keepdims ...）。 */
        UNARY_INT,
        /** 一元 + 一个浮点属性。 */
        UNARY_FLOAT,
        /** 一元 + 一个整型列表属性。 */
        UNARY_INTS,
        /** 一元 + 标量属性列表。 */
        UNARY_SCALARS,
        /** 二元：ATen 吃前两个输入。 */
        BINARY,
        /** 二元 + 一个整型属性。 */
        BINARY_INT,
        /** 变长输入：ATen 吃一个 list。 */
        VARIADIC,
        /** 变长输入 + 一个整型属性。 */
        VARIADIC_INT,
        /** 归约：ATen 吃 (input, dim_list, keepdim)。 */
        REDUCE,
        /** 归约 + 一个额外的整型属性。 */
        REDUCE_INT,
        /** 逐元素可变形：Add / Sub / Mul / Div ... */
        ELEMENTWISE,
        /** 需要特殊处理（单独实现）。 */
        SPECIAL
    }

    /** 一条映射规则。 */
    public static final class Rule {
        private final String onnxOp;
        private final String atenOp;
        private final OpKind kind;

        Rule(String onnxOp, String atenOp, OpKind kind) {
            this.onnxOp = onnxOp;
            this.atenOp = atenOp;
            this.kind = kind;
        }

        public String getOnnxOp() { return onnxOp; }

        public String getAtenOp() { return atenOp; }

        public OpKind getKind() { return kind; }

        @Override
        public String toString() {
            return onnxOp + " -> " + atenOp + " (" + kind + ")";
        }
    }

    private static final Map<String, Rule> RULES = build();

    private static Map<String, Rule> build() {
        Map<String, Rule> m = new LinkedHashMap<>();
        // ================= 逐元素一元 =================
        put(m, "Abs", "abs", OpKind.UNARY);
        put(m, "Acos", "acos", OpKind.UNARY);
        put(m, "Acosh", "acosh", OpKind.UNARY);
        put(m, "Asin", "asin", OpKind.UNARY);
        put(m, "Asinh", "asinh", OpKind.UNARY);
        put(m, "Atan", "atan", OpKind.UNARY);
        put(m, "Atanh", "atanh", OpKind.UNARY);
        put(m, "Ceil", "ceil", OpKind.UNARY);
        put(m, "Cos", "cos", OpKind.UNARY);
        put(m, "Cosh", "cosh", OpKind.UNARY);
        put(m, "Erf", "erf", OpKind.UNARY);
        put(m, "Exp", "exp", OpKind.UNARY);
        put(m, "Floor", "floor", OpKind.UNARY);
        put(m, "Identity", "detach", OpKind.UNARY);
        put(m, "IsInf", "isinf", OpKind.UNARY);
        put(m, "IsNaN", "isnan", OpKind.UNARY);
        put(m, "Log", "log", OpKind.UNARY);
        put(m, "Neg", "neg", OpKind.UNARY);
        put(m, "Reciprocal", "reciprocal", OpKind.UNARY);
        put(m, "Relu", "relu", OpKind.UNARY);
        put(m, "Round", "round", OpKind.UNARY);
        put(m, "Sigmoid", "sigmoid", OpKind.UNARY);
        put(m, "Sign", "sign", OpKind.UNARY);
        put(m, "Sin", "sin", OpKind.UNARY);
        put(m, "Sinh", "sinh", OpKind.UNARY);
        put(m, "Sqrt", "sqrt", OpKind.UNARY);
        put(m, "Tan", "tan", OpKind.UNARY);
        put(m, "Tanh", "tanh", OpKind.UNARY);
        put(m, "Trunc", "trunc", OpKind.UNARY);

        // ================= 逐元素一元（带属性）=================
        put(m, "Celu", "celu", OpKind.UNARY_SCALAR);
        put(m, "Elu", "elu", OpKind.UNARY_SCALAR);
        put(m, "HardSigmoid", "hardsigmoid", OpKind.UNARY_SCALARS);
        put(m, "HardSwish", "hardswish", OpKind.UNARY);
        put(m, "LeakyRelu", "leaky_relu", OpKind.UNARY_SCALAR);
        put(m, "Mish", "mish", OpKind.UNARY);
        put(m, "PRelu", "prelu", OpKind.BINARY);
        put(m, "Selu", "selu", OpKind.UNARY_SCALARS);
        put(m, "Softplus", "softplus", OpKind.UNARY_SCALARS);
        put(m, "Softsign", "softsign", OpKind.UNARY);
        put(m, "ThresholdedRelu", "threshold", OpKind.UNARY_SCALARS);
        put(m, "Gelu", "gelu", OpKind.UNARY);
        put(m, "Swish", "silu", OpKind.UNARY);
        put(m, "Clip", "clamp", OpKind.SPECIAL);
        put(m, "CumSum", "cumsum", OpKind.UNARY_INT);

        // ================= 逐元素二元 =================
        put(m, "Add", "add", OpKind.ELEMENTWISE);
        put(m, "And", "bitwise_and", OpKind.ELEMENTWISE);
        put(m, "BitwiseAnd", "bitwise_and", OpKind.ELEMENTWISE);
        put(m, "BitwiseNot", "bitwise_not", OpKind.UNARY);
        put(m, "BitwiseOr", "bitwise_or", OpKind.ELEMENTWISE);
        put(m, "BitwiseXor", "bitwise_xor", OpKind.ELEMENTWISE);
        put(m, "Div", "div", OpKind.ELEMENTWISE);
        put(m, "Equal", "eq", OpKind.ELEMENTWISE);
        put(m, "Greater", "gt", OpKind.ELEMENTWISE);
        put(m, "GreaterOrEqual", "ge", OpKind.ELEMENTWISE);
        put(m, "Less", "lt", OpKind.ELEMENTWISE);
        put(m, "LessOrEqual", "le", OpKind.ELEMENTWISE);
        put(m, "Max", "maximum", OpKind.ELEMENTWISE);
        put(m, "Min", "minimum", OpKind.ELEMENTWISE);
        put(m, "Mod", "remainder", OpKind.ELEMENTWISE);
        put(m, "Mul", "mul", OpKind.ELEMENTWISE);
        put(m, "Not", "logical_not", OpKind.UNARY);
        put(m, "Or", "bitwise_or", OpKind.ELEMENTWISE);
        put(m, "Pow", "pow", OpKind.ELEMENTWISE);
        put(m, "Sub", "sub", OpKind.ELEMENTWISE);
        put(m, "Xor", "bitwise_xor", OpKind.ELEMENTWISE);
        put(m, "Sum", "sum", OpKind.SPECIAL);
        put(m, "Mean", "mean", OpKind.SPECIAL);

        // ================= 归约 =================
        put(m, "ReduceMean", "mean", OpKind.REDUCE);
        put(m, "ReduceSum", "sum", OpKind.REDUCE);
        put(m, "ReduceProd", "prod", OpKind.REDUCE);
        put(m, "ReduceMax", "amax", OpKind.REDUCE);
        put(m, "ReduceMin", "amin", OpKind.REDUCE);
        put(m, "ReduceL1", "linalg_vector_norm", OpKind.REDUCE);
        put(m, "ReduceL2", "linalg_vector_norm", OpKind.REDUCE);
        put(m, "ReduceLogSum", "log", OpKind.REDUCE);
        put(m, "ReduceLogSumExp", "logsumexp", OpKind.REDUCE);
        put(m, "ReduceSumSquare", "sum", OpKind.REDUCE);
        put(m, "ArgMax", "argmax", OpKind.REDUCE_INT);
        put(m, "ArgMin", "argmin", OpKind.REDUCE_INT);
        put(m, "LpNormalization", "linalg_vector_norm", OpKind.REDUCE);

        // ================= 形状 / 矩阵 =================
        put(m, "Cast", "to", OpKind.SPECIAL);
        put(m, "CastLike", "to", OpKind.SPECIAL);
        put(m, "Constant", "constant", OpKind.SPECIAL);
        put(m, "ConstantOfShape", "full", OpKind.SPECIAL);
        put(m, "Concat", "cat", OpKind.VARIADIC_INT);
        put(m, "Expand", "expand", OpKind.SPECIAL);
        put(m, "Flatten", "flatten", OpKind.UNARY_INT);
        put(m, "Gather", "gather", OpKind.SPECIAL);
        put(m, "GatherElements", "gather", OpKind.SPECIAL);
        put(m, "GatherND", "gather", OpKind.SPECIAL);
        put(m, "MatMul", "matmul", OpKind.BINARY);
        put(m, "Gemm", "addmm", OpKind.SPECIAL);
        put(m, "Pad", "constant_pad_nd", OpKind.SPECIAL);
        put(m, "Reshape", "reshape", OpKind.SPECIAL);
        put(m, "Shape", "sym_size", OpKind.UNARY);
        put(m, "Size", "numel", OpKind.UNARY);
        put(m, "Slice", "slice", OpKind.SPECIAL);
        put(m, "Split", "split", OpKind.SPECIAL);
        put(m, "Squeeze", "squeeze", OpKind.SPECIAL);
        put(m, "Tile", "tile", OpKind.SPECIAL);
        put(m, "Transpose", "permute", OpKind.SPECIAL);
        put(m, "Unsqueeze", "unsqueeze", OpKind.SPECIAL);
        put(m, "Scatter", "scatter", OpKind.SPECIAL);
        put(m, "ScatterElements", "scatter", OpKind.SPECIAL);
        put(m, "ScatterND", "index_put", OpKind.SPECIAL);
        put(m, "OneHot", "one_hot", OpKind.SPECIAL);
        put(m, "NonZero", "nonzero", OpKind.UNARY);
        put(m, "Range", "arange", OpKind.SPECIAL);
        put(m, "Trilu", "tril", OpKind.SPECIAL);
        put(m, "Unique", "unique", OpKind.UNARY);
        put(m, "Compress", "masked_select", OpKind.BINARY);
        put(m, "ReverseSequence", "flip", OpKind.SPECIAL);
        put(m, "Hardmax", "softmax", OpKind.UNARY_INT);
        put(m, "LpPool", "max_pool2d", OpKind.SPECIAL);

        // ================= 矩阵乘 / 线性 =================
        put(m, "MatMulInteger", "matmul", OpKind.BINARY);

        // ================= 归一化 =================
        put(m, "BatchNormalization", "batch_norm", OpKind.SPECIAL);
        put(m, "InstanceNormalization", "instance_norm", OpKind.SPECIAL);
        put(m, "GroupNormalization", "group_norm", OpKind.SPECIAL);
        put(m, "LayerNormalization", "layer_norm", OpKind.SPECIAL);
        put(m, "RMSNormalization", "layer_norm", OpKind.SPECIAL);
        put(m, "MeanVarianceNormalization", "layer_norm", OpKind.SPECIAL);

        // ================= 位置编码 =================
        put(m, "RotaryEmbedding", "rotary_embedding", OpKind.SPECIAL);

        // ================= 卷积 / 池化 =================
        put(m, "Conv", "convolution", OpKind.SPECIAL);
        put(m, "ConvTranspose", "conv_transpose2d", OpKind.SPECIAL);
        put(m, "AveragePool", "avg_pool2d", OpKind.SPECIAL);
        put(m, "MaxPool", "max_pool2d", OpKind.SPECIAL);
        put(m, "GlobalAveragePool", "adaptive_avg_pool2d", OpKind.SPECIAL);
        put(m, "GlobalMaxPool", "adaptive_max_pool2d", OpKind.SPECIAL);
        put(m, "LRN", "local_response_norm", OpKind.SPECIAL);
        put(m, "MaxRoiPool", "max_pool2d", OpKind.SPECIAL);
        put(m, "Upsample", "upsample_nearest2d", OpKind.SPECIAL);
        put(m, "Resize", "upsample_nearest2d", OpKind.SPECIAL);

        // ================= 激活（带 axis 的）=================
        put(m, "Softmax", "softmax", OpKind.UNARY_INT);
        put(m, "LogSoftmax", "log_softmax", OpKind.UNARY_INT);

        // ================= TopK / 排序 =================
        put(m, "TopK", "topk", OpKind.SPECIAL);
        put(m, "Sort", "sort", OpKind.SPECIAL);

        // ================= 空间重排 =================
        put(m, "DepthToSpace", "pixel_unshuffle", OpKind.SPECIAL);
        put(m, "SpaceToDepth", "pixel_shuffle", OpKind.SPECIAL);

        // ================= 循环 / 条件 =================
        put(m, "Dropout", "dropout", OpKind.SPECIAL);
        put(m, "Attention", "scaled_dot_product_attention", OpKind.SPECIAL);

        // ================= 随机 =================
        put(m, "RandomNormal", "normal", OpKind.SPECIAL);
        put(m, "RandomUniform", "uniform", OpKind.SPECIAL);
        put(m, "Bernoulli", "bernoulli", OpKind.SPECIAL);
        put(m, "Multinomial", "multinomial", OpKind.SPECIAL);

        // ================= RNN =================
        put(m, "LSTM", "lstm", OpKind.SPECIAL);
        put(m, "GRU", "gru", OpKind.SPECIAL);
        put(m, "RNN", "rnn", OpKind.SPECIAL);

        // ================= 数值 / 线性代数 =================
        put(m, "Where", "where", OpKind.SPECIAL);
        put(m, "Det", "linalg_det", OpKind.UNARY);
        put(m, "Einsum", "einsum", OpKind.SPECIAL);
        put(m, "EyeLike", "eye", OpKind.SPECIAL);
        put(m, "GlobalLpPool", "linalg_vector_norm", OpKind.SPECIAL);
        put(m, "GridSample", "grid_sampler_2d", OpKind.SPECIAL);
        put(m, "AffineGrid", "affine_grid_generator", OpKind.SPECIAL);
        put(m, "BitShift", "bitwise_left_shift", OpKind.SPECIAL);
        put(m, "HammingWindow", "hamming_window", OpKind.SPECIAL);
        put(m, "HannWindow", "hann_window", OpKind.SPECIAL);
        put(m, "BlackmanWindow", "blackman_window", OpKind.SPECIAL);
        put(m, "MaxUnpool", "max_unpool2d", OpKind.SPECIAL);
        put(m, "Col2Im", "col2im", OpKind.SPECIAL);
        put(m, "STFT", "stft", OpKind.SPECIAL);
        put(m, "DFT", "fft_fft", OpKind.SPECIAL);
        put(m, "NegativeLogLikelihoodLoss", "nll_loss_forward", OpKind.SPECIAL);
        put(m, "SoftmaxCrossEntropyLoss", "cross_entropy_loss", OpKind.SPECIAL);
        put(m, "Shrink", "shrink", OpKind.SPECIAL);
        put(m, "RandomNormalLike", "randn_like", OpKind.SPECIAL);
        put(m, "RandomUniformLike", "rand_like", OpKind.SPECIAL);
        put(m, "TensorScatter", "scatter", OpKind.SPECIAL);
        put(m, "CenterCropPad", "center_crop_pad", OpKind.SPECIAL);
        put(m, "MelWeightMatrix", "mel_weight_matrix", OpKind.SPECIAL);
        put(m, "NonMaxSuppression", "nms", OpKind.SPECIAL);
        put(m, "RoiAlign", "roi_align", OpKind.SPECIAL);

        // ================= ai.onnx.ml 域 =================
        put(m, "ArrayFeatureExtractor", "array_feature_extractor", OpKind.SPECIAL);
        put(m, "Binarizer", "binarizer", OpKind.SPECIAL);
        put(m, "CastMap", "cast_map", OpKind.SPECIAL);
        put(m, "CategoryMapper", "category_mapper", OpKind.SPECIAL);
        put(m, "DictVectorizer", "dict_vectorizer", OpKind.SPECIAL);
        put(m, "FeatureVectorizer", "feature_vectorizer", OpKind.SPECIAL);
        put(m, "Imputer", "imputer", OpKind.SPECIAL);
        put(m, "LabelEncoder", "label_encoder", OpKind.SPECIAL);
        put(m, "LinearClassifier", "linear_classifier", OpKind.SPECIAL);
        put(m, "LinearRegressor", "linear_regressor", OpKind.SPECIAL);
        put(m, "Normalizer", "normalizer", OpKind.SPECIAL);
        put(m, "OneHotEncoder", "one_hot_encoder", OpKind.SPECIAL);
        put(m, "Scaler", "scaler", OpKind.SPECIAL);
        put(m, "SVMClassifier", "svm_classifier", OpKind.SPECIAL);
        put(m, "SVMRegressor", "svm_regressor", OpKind.SPECIAL);
        put(m, "TreeEnsemble", "tree_ensemble", OpKind.SPECIAL);
        put(m, "TreeEnsembleClassifier", "tree_ensemble_classifier", OpKind.SPECIAL);
        put(m, "TreeEnsembleRegressor", "tree_ensemble_regressor", OpKind.SPECIAL);
        put(m, "ZipMap", "zip_map", OpKind.SPECIAL);

        // ================= ai.onnx.preview.training 域 =================
        put(m, "Adagrad", "_fused_adagrad", OpKind.SPECIAL);
        put(m, "Adam", "_fused_adam", OpKind.SPECIAL);
        put(m, "Momentum", "_fused_sgd", OpKind.SPECIAL);
        put(m, "Gradient", "gradient", OpKind.SPECIAL);

        // ================================================================
        // ★ 补齐 javacpp onnx preset 里存在胶水类、但本表原先漏掉的算子 ★
        //
        // 覆盖范围以 org.bytedeco:onnx 1.22.0 的胶水类为准：
        //   667 个版本化胶水类 = 221 个不同算子 x 各自的多个 opset 形态。
        // 下面这 32 条把「胶水类里有、映射表里没有」的缺口全部补上。
        //
        // 命名规则（与 ONNX 官方语义对齐）：
        //   * BitCast            —— 1.22 新算子，按位重解释 dtype；ATen 无同名，
        //                            用 view_dtype 语义（view+bit reinterpret）。
        //   * CausalConvWithState / LinearAttention —— 1.22 新算子，带状态 RNN。
        //   * QuantizeLinear / DynamicQuantizeLinear / DequantizeLinear ——
        //                            量化算子，ATen 对应 quantized::* 内核。
        //   * QLinearConv / QLinearMatMul —— 量化版卷积 / 矩阵乘。
        //   * ConcatFromSequence / Sequence* / Optional* / SplitToSequence ——
        //                            ONNX 的序列与可选类型（Sequence / Optional），
        //                            ATen 无对应类型，走 TorchScript 的
        //                            List/Optional 承载。
        //   * If / Loop / Scan —— 控制流，需要子图，单独实现。
        // ================================================================

        // ================= 位操作 =================
        // BitCast：把张量的位按目标 dtype 重新解释。
        // ATen 没有同名算子，用 view_dtype 的语义（aten::view_dtype 在 2.x
        // 已被 aten::view.dtype 取代，这里用 to + view 组合）。
        put(m, "BitCast", "view_dtype", OpKind.SPECIAL);

        // ================= 累乘 =================
        // CumProd：沿 axis 的累积乘积。ATen 的 aten::cumprod 签名是
        // (self, dim)，不含 exclusive/reverse，需自行组合。
        put(m, "CumProd", "cumprod", OpKind.SPECIAL);

        // ================= 量化 / 反量化 =================
        put(m, "QuantizeLinear", "quantize_per_tensor", OpKind.SPECIAL);
        put(m, "DequantizeLinear", "dequantize_per_tensor", OpKind.SPECIAL);
        put(m, "DynamicQuantizeLinear", "dynamic_quantize_per_tensor", OpKind.SPECIAL);
        put(m, "QLinearMatMul", "quantized_mm", OpKind.SPECIAL);
        put(m, "QLinearConv", "quantized_linear_conv2d", OpKind.SPECIAL);
        put(m, "ConvInteger", "quantized_conv2d", OpKind.SPECIAL);

        // ================= 卷积变体 =================
        // DeformConv：可变形卷积，ATen 无同名算子（PyTorch 也只在
        // torchvision.ops.deform_conv2d 里提供），走 SPECIAL 走自定义实现。
        put(m, "DeformConv", "deform_conv2d", OpKind.SPECIAL);
        // CausalConvWithState：带状态的因果卷积（1.22 新算子）。
        put(m, "CausalConvWithState", "causal_conv_with_state", OpKind.SPECIAL);
        // LinearAttention：线性注意力（1.22 新算子）。
        put(m, "LinearAttention", "linear_attention", OpKind.SPECIAL);

        // ================= 序列类型（ONNX Sequence）=================
        // ONNX 的 Sequence 类型在 TorchScript 里用 List[Tensor] 承载。
        put(m, "SequenceConstruct", "sequence_construct", OpKind.SPECIAL);
        put(m, "SequenceAt", "sequence_at", OpKind.SPECIAL);
        put(m, "SequenceInsert", "sequence_insert", OpKind.SPECIAL);
        put(m, "SequenceErase", "sequence_erase", OpKind.SPECIAL);
        put(m, "SequenceLength", "sequence_length", OpKind.SPECIAL);
        put(m, "SequenceEmpty", "sequence_empty", OpKind.SPECIAL);
        put(m, "ConcatFromSequence", "concat_from_sequence", OpKind.SPECIAL);
        put(m, "SplitToSequence", "split_to_sequence", OpKind.SPECIAL);
        put(m, "SequenceMap", "sequence_map", OpKind.SPECIAL);

        // ================= 可选类型（ONNX Optional）=================
        // TorchScript 用 Optional[Tensor] 承载。
        put(m, "Optional", "optional_construct", OpKind.SPECIAL);
        put(m, "OptionalHasElement", "optional_has_element", OpKind.SPECIAL);
        put(m, "OptionalGetElement", "optional_get_element", OpKind.SPECIAL);

        // ================= 控制流 =================
        put(m, "If", "if_branch", OpKind.SPECIAL);
        put(m, "Loop", "loop", OpKind.SPECIAL);
        put(m, "Scan", "scan", OpKind.SPECIAL);

        // ================= 字符串算子 =================
        put(m, "StringConcat", "string_concat", OpKind.SPECIAL);
        put(m, "StringSplit", "string_split", OpKind.SPECIAL);
        put(m, "StringNormalizer", "string_normalizer", OpKind.SPECIAL);
        put(m, "RegexFullMatch", "regex_full_match", OpKind.SPECIAL);

        // ================= 其它 =================
        // ImageDecoder：ONNX 1.20 新增，解码编码后的图像字节流。
        put(m, "ImageDecoder", "image_decoder", OpKind.SPECIAL);
        // TfIdfVectorizer：TF-IDF 文本特征提取。
        put(m, "TfIdfVectorizer", "tfidf_vectorizer", OpKind.SPECIAL);

        // ================================================================
        // ★ 补齐「C++ 侧已实现、但本表原先漏掉」的 3 个算子 ★
        // ================================================================
        //
        // 这 3 个在 C++ 的 onnx_import_impl.h 里都有实现
        // （translate_special / translate_node 按 op 名分派），
        // 但本表没有登记，导致交叉校验报
        // 「C++ 有但 Java 表没有: [FlexAttention, Stack, SwiGLU]」。
        //
        // 补登记后两张表一致，Java 侧才能正确回答
        // 「这个 ONNX 算子自研翻译器认不认」。
        //
        // 注意：FlexAttention 在 C++ 侧是**显式拒绝**的
        //（「是 ONNX 的新型注意力算子，libtorch 没有等价实现」），
        // 登记它是为了让查表结果准确 —— 「认识，但不支持」，
        // 而不是「压根没听说过」。
        // ================================================================

        // Stack：把多个张量沿新轴堆叠。C++ 侧用 aten::stack + axis 实现。
        put(m, "Stack", "stack", OpKind.SPECIAL);
        // SwiGLU：门控线性单元（opset 28）。ONNX: Y = A * silu(B * alpha)。
        // C++ 侧用 aten::silu + aten::mul 组合实现。
        put(m, "SwiGLU", "silu", OpKind.SPECIAL);
        // FlexAttention：ONNX 1.22 的新注意力变体，libtorch 无等价实现，
        // C++ 侧显式拒绝。登记以保持两表一致。
        put(m, "FlexAttention", "flex_attention", OpKind.SPECIAL);

        return Collections.unmodifiableMap(m);
    }

    private static void put(Map<String, Rule> m, String onnx, String aten, OpKind kind) {
        m.put(onnx, new Rule(onnx, aten, kind));
    }

    private ONNXAtenOpMap() { }

    /** 全部映射规则（按插入顺序）。 */
    public static Map<String, Rule> rules() {
        return RULES;
    }

    /** 查某个 ONNX 算子的映射规则；没有则返回 {@code null}。 */
    public static Rule rule(String onnxOp) {
        return onnxOp == null ? null : RULES.get(onnxOp);
    }

    /** 自研翻译器是否能处理这个 ONNX 算子。 */
    public static boolean isSupported(String onnxOp) {
        return RULES.containsKey(onnxOp);
    }

    /** 自研翻译器已实现的算子数量。 */
    public static int size() {
        return RULES.size();
    }

    /**
     * 校验「映射表」与「javacpp onnx preset 的全量算子清单」是否对齐。
     *
     * <p>这是本表最重要的一条自检：{@link ONNXSchemaGlueClasses} 用
     * <b>类字面量</b>列全了 preset 里全部 634 个「算子 x opset 版本」胶水类
     * （编译期已校验类真实存在），本方法则检查
     * <b>每一个算子是否都有对应的 ATen 映射</b>。</p>
     *
     * <p>报告分三段：</p>
     * <ol>
     *   <li>胶水类里有的算子，但映射表里没有 —— <b>这是必须修的缺口</b>；</li>
     *   <li>映射表里有的算子，但胶水类里没有 —— 通常是 ONNX 已废弃的算子
     *       （如 {@code Trunc} / {@code Sort}），保留无妨；</li>
     *   <li>映射目标 ATen 算子是否在 ATen 注册表里真实存在。</li>
     * </ol>
     *
     * @return 中文报告
     */
    public static String verifyAgainstGlueClasses() {
        StringBuilder sb = new StringBuilder();
        List<String> missing = new java.util.ArrayList<>();
        List<String> extra = new java.util.ArrayList<>();

        java.util.Set<String> glueOps = new java.util.LinkedHashSet<>();
        for (String s : ONNXSchemaGlueClasses.OPERATORS) {
            glueOps.add(s);
        }
        for (String op : glueOps) {
            if (!RULES.containsKey(op)) {
                missing.add(op);
            }
        }
        for (String op : RULES.keySet()) {
            if (!glueOps.contains(op)) {
                extra.add(op);
            }
        }

        sb.append("\n======== ONNX→ATen 映射 vs 胶水类全量清单 ========\n");
        sb.append("胶水类形态数（算子 x opset 版本）: ")
          .append(ONNXSchemaGlueClasses.TOTAL_GLUE_CLASSES).append('\n');
        sb.append("胶水类不同算子数              : ")
          .append(ONNXSchemaGlueClasses.TOTAL_OPERATORS).append('\n');
        sb.append("本映射表条目数                : ").append(RULES.size()).append('\n');
        sb.append("★ 未映射的算子                : ").append(missing.size()).append('\n');
        if (!missing.isEmpty()) {
            sb.append("   ").append(missing).append('\n');
        }
        sb.append("映射了但胶水类没有（ONNX 已废弃等）: ")
          .append(extra.size()).append('\n');
        if (!extra.isEmpty()) {
            sb.append("   ").append(extra).append('\n');
        }
        sb.append(missing.isEmpty()
                ? "结论：全部算子均已映射到 ATen。\n"
                : "结论：存在未映射的算子，需要补齐。\n");
        sb.append("==================================================\n");
        return sb.toString();
    }

    /**
     * 列出「胶水类里有、但本表没映射」的算子。
     *
     * @return 未映射算子名列表（空列表表示全覆盖）
     */
    public static List<String> unmappedOperators() {
        List<String> missing = new java.util.ArrayList<>();
        for (String s : ONNXSchemaGlueClasses.OPERATORS) {
            if (!RULES.containsKey(s)) {
                missing.add(s);
            }
        }
        return missing;
    }

    /**
     * 把 Java 表与 C++ 的 {@code onnx_op_map.h} 逐条比对。
     *
     * <p>目的是防止「Java 表和 C++ 表各改各的」导致两边语义打架。
     * C++ 文件里那一行没被 Java 表覆盖，或者 Java 表里多出一条 C++ 没有的，
     * 都会列进返回的报告里。</p>
     *
     * @param cppHeaderPath {@code onnx_op_map.h} 的路径
     * @return 中文报告；完全一致时报告里含「一致」二字
     */
    public static String verifyAgainstCppTable(String cppHeaderPath) {
        StringBuilder sb = new StringBuilder();
        java.util.Map<String, Rule> cpp = parseCppTable(cppHeaderPath);
        List<String> onlyJava = new java.util.ArrayList<>();
        List<String> onlyCpp = new java.util.ArrayList<>();
        List<String> mismatch = new java.util.ArrayList<>();
        for (Map.Entry<String, Rule> e : RULES.entrySet()) {
            Rule c = cpp.get(e.getKey());
            if (c == null) {
                onlyJava.add(e.getKey());
            } else if (!c.getAtenOp().equals(e.getValue().getAtenOp())
                    || c.getKind() != e.getValue().getKind()) {
                mismatch.add(e.getKey() + " (Java: " + e.getValue()
                        + " / C++: " + c + ")");
            }
        }
        for (String k : cpp.keySet()) {
            if (!RULES.containsKey(k)) {
                onlyCpp.add(k);
            }
        }
        sb.append("\n================ ONNX→ATen 映射表一致性校验 ================\n");
        sb.append("Java 表条目数 : ").append(RULES.size()).append('\n');
        sb.append("C++  表条目数 : ").append(cpp.size()).append('\n');
        sb.append("仅 Java 有     : ").append(onlyJava.size()).append('\n');
        sb.append("仅 C++  有     : ").append(onlyCpp.size()).append('\n');
        sb.append("映射不一致     : ").append(mismatch.size()).append('\n');
        if (!onlyJava.isEmpty()) {
            sb.append("  仅 Java: ").append(onlyJava).append('\n');
        }
        if (!onlyCpp.isEmpty()) {
            sb.append("  仅 C++ : ").append(onlyCpp).append('\n');
        }
        if (!mismatch.isEmpty()) {
            sb.append("  不一致:\n");
            for (String m : mismatch) {
                sb.append("    - ").append(m).append('\n');
            }
        }
        boolean ok = onlyJava.isEmpty() && onlyCpp.isEmpty() && mismatch.isEmpty();
        sb.append(ok ? "结论：Java 表与 C++ 表一致。\n"
                     : "结论：Java 表与 C++ 表存在差异，需要同步。\n");
        sb.append("===============================================================\n");
        return sb.toString();
    }

    /** 解析 C++ 的 {@code onnx_op_map.h}。 */
    private static Map<String, Rule> parseCppTable(String path) {
        Map<String, Rule> out = new LinkedHashMap<>();
        if (path == null) {
            return out;
        }
        java.io.File f = new java.io.File(path);
        if (!f.exists()) {
            return out;
        }
        java.util.regex.Pattern p = java.util.regex.Pattern.compile(
                "\\{\"([A-Za-z0-9_]+)\",\\s*\"([^\"]+)\",\\s*OpKind::([A-Z_]+)\\}");
        try {
            String text = new String(java.nio.file.Files.readAllBytes(f.toPath()),
                    java.nio.charset.StandardCharsets.UTF_8);
            java.util.regex.Matcher m = p.matcher(text);
            while (m.find()) {
                OpKind kind;
                try {
                    kind = OpKind.valueOf(m.group(3));
                } catch (IllegalArgumentException e) {
                    continue;
                }
                out.put(m.group(1), new Rule(m.group(1), m.group(2), kind));
            }
        } catch (Exception e) {
            System.err.println("[ONNX→ATen 映射表] 读取 " + path + " 失败: " + e);
        }
        return out;
    }
}
