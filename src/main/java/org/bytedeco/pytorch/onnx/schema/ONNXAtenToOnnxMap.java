/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx.schema;
import org.bytedeco.pytorch.autograd.*;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ATen 算子 &rarr; ONNX 算子的 Java 侧映射表。
 *
 * <h2>与 C++ 侧的关系</h2>
 *
 * <p>C++ 的 {@code onnx_aten_converter.h} 里的
 * {@code aten_op_to_onnx_op()}（<b>原样保留</b>）是导出时的权威实现。
 * 本类是它在 Java 侧的镜像，用于：</p>
 * <ol>
 *   <li>Java 版导出器把 ATen 节点翻译成 ONNX 节点时查表；</li>
 *   <li>导出前预测「这个模型会用到哪些 ONNX 算子」，提前发现
 *       无映射的 ATen 算子（会直接导致导出失败）。</li>
 * </ol>
 *
 * <p>本表与 C++ 表由 {@link #verifyAgainstCppTable(String)} 做交叉校验，
 * 保证两边不会各改各的。</p>
 *
 * @see ONNXAtenOpMap
 * @see ONNXOpClassMapping
 */
public final class ONNXAtenToOnnxMap {

    /** ATen 算子名 &rarr; ONNX 算子名。 */
    private static final Map<String, String> MAP = new LinkedHashMap<>();

    private static void put(String aten, String onnx) {
        MAP.put(aten, onnx);
    }

    static {
        // ---- 一元逐元素 --------------------------------------------------
        put("abs", "Abs");           put("acos", "Acos");
        put("asin", "Asin");         put("atan", "Atan");
        put("ceil", "Ceil");         put("cos", "Cos");
        put("cosh", "Cosh");         put("erf", "Erf");
        put("exp", "Exp");           put("expm1", "Expm1");
        put("floor", "Floor");       put("log", "Log");
        put("log1p", "Log1p");       put("neg", "Neg");
        put("reciprocal", "Reciprocal");
        put("round", "Round");       put("rsqrt", "Rsqrt");
        put("sign", "Sign");         put("sin", "Sin");
        put("sinh", "Sinh");         put("sqrt", "Sqrt");
        put("tan", "Tan");           put("tanh", "Tanh");
        put("trunc", "Trunc");       put("silu", "Silu");
        put("mish", "Mish");         put("relu", "Relu");
        put("sigmoid", "Sigmoid");   put("softplus", "Softplus");
        put("softsign", "Softsign");
        put("hardsigmoid", "HardSigmoid");
        put("hardswish", "HardSwish");
        put("relu6", "HardRelu");    put("selu", "Selu");
        put("elu", "Elu");           put("leaky_relu", "LeakyRelu");
        put("prelu", "PRelu");
        // ---- transformers / MoE 常见逐元素算子 ----------------------------
        put("silu_", "Silu");        put("gelu", "Gelu");
        put("gelu_", "Gelu");        put("quick_gelu", "QuickGelu");
        put("quick_gelu_", "QuickGelu");
        put("sigmoid_", "Sigmoid");  put("tanh_", "Tanh");
        put("relu_", "Relu");        put("exp_", "Exp");
        put("log_", "Log");         put("neg_", "Neg");
        put("sin_", "Sin");          put("cos_", "Cos");
        put("sqrt_", "Sqrt");        put("abs_", "Abs");
        put("reciprocal_", "Reciprocal");
        put("celu", "Celu");         put("softshrink", "Softshrink");
        put("softplus_", "Softplus");
        put("threshold", "Threshold");
        put("hardtanh_", "Hardtanh"); put("glu", "Gelu");

        // ---- 二元逐元素 --------------------------------------------------
        put("add", "Add");           put("sub", "Sub");
        put("mul", "Mul");           put("div", "Div");
        put("pow", "Pow");           put("max", "Max");
        put("min", "Min");           put("remainder", "Mod");
        put("fmod", "Mod");
        put("bitwise_and", "BitwiseAnd");
        put("bitwise_or", "BitwiseOr");
        put("bitwise_xor", "BitwiseXor");
        put("bitwise_not", "BitwiseNot");
        put("atan2", "Atan");        put("hypot", "Hypot");
        put("copysign", "Copysign");

        // ---- 比较算子 ----------------------------------------------------
        put("eq", "Equal");          put("ne", "NotEqual");
        put("lt", "Less");           put("le", "LessOrEqual");
        put("gt", "Greater");        put("ge", "GreaterOrEqual");

        // ---- 原地 / 自赋值变体（ONNX 用同一算子表达）----------------------
        put("add_", "Add");          put("sub_", "Sub");
        put("mul_", "Mul");          put("div_", "Div");
        put("pow_", "Pow");          put("clamp_", "Clip");
        put("relu_", "Relu");        put("sigmoid_", "Sigmoid");
        put("tanh_", "Tanh");        put("neg_", "Neg");
        put("abs_", "Abs");          put("exp_", "Exp");
        put("log_", "Log");          put("sqrt_", "Sqrt");
        put("reciprocal_", "Reciprocal");
        put("copy_", "Identity");

        // ---- 工厂类算子 --------------------------------------------------
        put("zeros", "ConstantOfShape");
        put("ones", "ConstantOfShape");
        put("full", "ConstantOfShape");
        put("new_zeros", "ConstantOfShape");
        put("empty", "ConstantOfShape");
        put("new_empty", "ConstantOfShape");
        put("zeros_like", "ConstantOfShape");
        put("ones_like", "ConstantOfShape");
        put("full_like", "ConstantOfShape");
        put("arange", "Range");      put("linspace", "Range");
        put("eye", "Eye");           put("randn", "RandomNormal");
        put("rand", "RandomUniform");
        put("rand_like", "RandomUniform");
        put("randn_like", "RandomNormal");
        put("expand", "Expand");     put("expand_copy", "Expand");
        put("masked_fill", "Where"); put("masked_fill_", "Where");
        put("where", "Where");       put("item", "Item");

        // ---- 形状 / 矩阵 --------------------------------------------------
        put("mm", "MatMul");         put("matmul", "MatMul");
        put("bmm", "MatMul");        put("dot", "MatMul");
        // addmm(bias, x, wT, beta, alpha) 与 linear(x, w, b) 在 ONNX 里
        // 都要拆成 MatMul + Add —— 但把它们标成 MatMul 会让翻译器
        // 丢掉 bias，所以单独在 Translator 里做特判。
        put("addmm", "MatMul");      put("linear", "MatMul");
        put("addmv", "MatMul");      put("addr", "MatMul");
        put("t", "Transpose");       put("transpose", "Transpose");
        put("permute", "Transpose"); put("reshape", "Reshape");
        put("view", "Reshape");      put("flatten", "Reshape");
        put("squeeze", "Squeeze");   put("unsqueeze", "Unsqueeze");
        put("tile", "Tile");         put("concat", "Concat");
        put("cat", "Concat");        put("split", "Split");
        put("chunk", "Split");       put("split_with_sizes", "Split");
        put("unbind", "Split");      put("stack", "Stack");
        put("slice", "Slice");       put("narrow", "Slice");
        put("select", "Gather");     put("gather", "Gather");
        put("index_select", "Gather");
        put("embedding", "Gather");
        put("constant_pad_nd", "Pad");
        // ---- transformers / MoE 相关形状算子 ------------------------------
        put("index", "Gather");      put("take", "Gather");
        put("repeat_interleave", "RepeatInterleave");
        put("repeat", "Tile");       put("roll", "Slice");
        put("nonzero", "NonZero");   put("masked_select", "Compress");
        put("einsum", "Einsum");     put("outer", "MatMul");
        put("diagonal", "Diagonal"); put("tril", "Trilu");
        put("triu", "Trilu");        put("unfold", "Unfold");
        put("as_strided", "AsStrided");
        put("split_with_sizes_copy", "Split");
        put("unflatten", "Reshape");
        // ---- MoE 路由相关 -----------------------------------------------
        put("topk", "TopK");         put("values", "TopK");
        put("indices", "TopK");
        put("scatter", "Scatter");   put("scatter_add", "ScatterAdd");
        put("masked_scatter", "Scatter");
        put("clamp", "Clip");        put("clamp_min", "Clip");
        put("clamp_max", "Clip");
        put("copy", "Identity");     put("alias", "Identity");
        put("view_as", "Reshape");   put("view_copy", "Reshape");
        put("reshape_as", "Reshape");
        put("permute_copy", "Transpose");
        put("slice_copy", "Slice");
        put("detach", "Identity");
        // dropout：eval 模式下语义就是 Identity（train=True 需要随机掩码，
        // 导出时按 C++ 通路的做法直接拒绝）。
        put("dropout", "Identity");
        put("clone", "Identity");
        put("hardsigmoid_", "HardSigmoid");
        put("hardtanh_", "Hardtanh");
        put("native_layer_norm", "LayerNormalization");
        // ---- dtype / 布局转换 --------------------------------------------
        //
        // ★ `to` / `contiguous` 必须映射 ★
        //
        // ATen 的 `to(dtype)` 在 ONNX 里是 Cast（带 `to` 属性），
        // `contiguous()` 在 ONNX 里没有对应算子 —— 语义上就是 Identity
        // （contiguous 只是内存布局标记，不改数值）。
        //
        // 之前这两个没进映射表 → 节点被**整个跳过** → 它的下游算子
        // （Squeeze / Clip / Mul）拿不到输入来源 → 被迫生成
        // `unk_N` 占位 → ONNX Runtime 报
        // "Node input 'unk_0' is not a graph input, initializer"。
        //
        // `to` 的真实展开（读 dtype 常量 → 生成 Cast 属性）在
        // AtenExpander.expandCast() 里做；这里只保证映射表能查到，
        // 让 expandCast 有机会接手。
        put("to", "Cast");            put("to_copy", "Cast");
        put("_to_copy", "Cast");      put("contiguous", "Identity");
        put("contiguous_", "Identity");
        // ---- 逻辑运算（ONNX: And / Or / Not，输入必须都是 bool）-----------
        put("logical_and", "And");   put("logical_or", "Or");
        put("logical_not", "Not");   put("logical_xor", "Xor");
        // ---- 形状广播 ---------------------------------------------------
        put("expand_as", "Expand");  put("broadcast_to", "Expand");
        put("squeeze_copy", "Squeeze");
        put("unsqueeze_copy", "Unsqueeze");
        // ---- 动态形状：aten::size(x, dim) -> Shape(x) 再 Gather ----
        //
        // ONNX 没有直接的「取某一维长度」算子，要用
        //     Shape(x) -> Gather(Shape, [dim]) -> Squeeze -> 标量
        // 组合出来。Translator 对 size / item 有专门展开逻辑。
        put("size", "Shape");

        // ---- 归约 ----------------------------------------------------------
        put("mean", "ReduceMean");   put("sum", "ReduceSum");
        put("prod", "ReduceProd");   put("argmax", "ArgMax");
        put("argmin", "ArgMin");     put("cumsum", "CumSum");
        put("log_softmax", "LogSoftmax");
        put("softmax", "Softmax");
        // ---- transformers / MoE 常用归约 ----------------------------------
        put("amax", "ReduceMax");    put("amin", "ReduceMin");
        put("any", "ReduceAny");     put("all", "ReduceAll");
        put("norm", "ReduceL2");     put("linalg_vector_norm", "ReduceL2");
        put("logsumexp", "ReduceLogSumExp");
        put("cumprod", "CumProd");
        put("median", "ReduceMedian");

        // ---- 归一化 / 层 ---------------------------------------------------
        put("batch_norm", "BatchNormalization");
        put("instance_norm", "InstanceNormalization");
        put("max_pool2d", "MaxPool"); put("max_pool1d", "MaxPool");
        put("max_pool3d", "MaxPool");
        put("avg_pool2d", "AveragePool");
        put("avg_pool1d", "AveragePool");
        put("avg_pool3d", "AveragePool");
        // ---- transformers / MoE / RNN 相关层 ------------------------------
        put("group_norm", "GroupNormalization");
        put("layer_norm", "LayerNormalization");
        put("local_response_norm", "LRN");
        put("rms_norm", "RMSNormalization");
        put("scaled_dot_product_attention", "Attention");
        put("_scaled_dot_product_flash_attention", "Attention");
        put("lstm", "LSTM");         put("gru", "GRU");
        put("rnn", "RNN");
        put("conv1d", "Conv");       put("conv2d", "Conv");
        put("conv3d", "Conv");
        put("conv_transpose1d", "ConvTranspose");
        put("conv_transpose2d", "ConvTranspose");
        put("conv_transpose3d", "ConvTranspose");
    }

    private ONNXAtenToOnnxMap() { }

    /**
     * 查 ATen 算子对应的 ONNX 算子名。
     *
     * @param atenOp ATen 算子名（"add" / "matmul" ...，不含 "aten::" 前缀）
     * @return ONNX 算子名；没有映射时返回 {@code null}
     */
    public static String toOnnxOp(String atenOp) {
        if (atenOp == null) {
            return null;
        }
        return MAP.get(atenOp);
    }

    /**
     * 查 ATen 算子对应的 ONNX 算子名，带 "aten::" 前缀的输入也能处理。
     *
     * @param atenOp ATen 算子名
     * @return ONNX 算子名；没有映射时返回 {@code null}
     */
    public static String toOnnxOpQualified(String atenOp) {
        if (atenOp == null) {
            return null;
        }
        String s = atenOp.startsWith("aten::") ? atenOp.substring(6) : atenOp;
        return MAP.get(s);
    }

    /** 全部映射（只读）。 */
    public static Map<String, String> map() {
        return Collections.unmodifiableMap(MAP);
    }

    /** 映射条目数。 */
    public static int size() {
        return MAP.size();
    }

    /**
     * 把 Java 表与 C++ 的 {@code aten_op_to_onnx_op()} 交叉校验。
     *
     * @param converterHeaderPath {@code onnx_aten_converter.h} 的路径
     * @return 中文报告
     */
    public static String verifyAgainstCppTable(String converterHeaderPath) {
        StringBuilder sb = new StringBuilder();
        Map<String, String> cpp = parseCppTable(converterHeaderPath);
        List<String> onlyJava = new java.util.ArrayList<>();
        List<String> onlyCpp = new java.util.ArrayList<>();
        List<String> mismatch = new java.util.ArrayList<>();

        for (Map.Entry<String, String> e : MAP.entrySet()) {
            String c = cpp.get(e.getKey());
            if (c == null) {
                onlyJava.add(e.getKey() + " -> " + e.getValue());
            } else if (!c.equals(e.getValue())) {
                mismatch.add(e.getKey() + ": Java=" + e.getValue() + " C++=" + c);
            }
        }
        for (Map.Entry<String, String> e : cpp.entrySet()) {
            if (!MAP.containsKey(e.getKey())) {
                onlyCpp.add(e.getKey() + " -> " + e.getValue());
            }
        }

        sb.append("\n======== ATen->ONNX 映射表 交叉校验 ========\n");
        sb.append("Java 表条目数 : ").append(MAP.size()).append('\n');
        sb.append("C++ 表条目数  : ").append(cpp.size()).append('\n');
        sb.append("★ 映射值不一致 : ").append(mismatch.size()).append('\n');
        if (!mismatch.isEmpty()) {
            sb.append("   ").append(mismatch).append('\n');
        }
        sb.append("Java 有 C++ 没有 : ").append(onlyJava.size()).append('\n');
        if (!onlyJava.isEmpty()) {
            sb.append("   ").append(onlyJava).append('\n');
        }
        sb.append("C++ 有 Java 没有 : ").append(onlyCpp.size()).append('\n');
        if (!onlyCpp.isEmpty()) {
            sb.append("   ").append(onlyCpp).append('\n');
        }
        boolean ok = mismatch.isEmpty() && onlyJava.isEmpty() && onlyCpp.isEmpty();
        sb.append(ok ? "结论：两侧映射表完全一致。\n"
                      : "结论：两侧映射表存在差异。\n");
        sb.append("============================================\n");
        return sb.toString();
    }

    /** 从 C++ 头文件里解析 {@code {"aten", "Onnx"}} 条目。 */
    private static Map<String, String> parseCppTable(String path) {
        Map<String, String> out = new LinkedHashMap<>();
        if (path == null) {
            return out;
        }
        java.io.File f = new java.io.File(path);
        if (!f.exists()) {
            return out;
        }
        try {
            String text = new String(java.nio.file.Files.readAllBytes(f.toPath()),
                    java.nio.charset.StandardCharsets.UTF_8);
            java.util.regex.Matcher m = java.util.regex.Pattern
                    .compile("\\{\\s*\"([A-Za-z0-9_]+)\"\\s*,\\s*\"([A-Za-z0-9_]+)\"\\s*\\}")
                    .matcher(text);
            while (m.find()) {
                out.put(m.group(1), m.group(2));
            }
        } catch (Exception e) {
            System.err.println("[ATen->ONNX 映射] 解析 C++ 表失败: " + e);
        }
        return out;
    }
}
