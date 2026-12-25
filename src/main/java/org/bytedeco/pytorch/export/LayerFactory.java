/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.export;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.enumtype.*;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.options.DetailConv1dOptions;
import org.bytedeco.pytorch.nn.options.DetailConv2dOptions;
import org.bytedeco.pytorch.nn.options.DetailConv3dOptions;

import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

/**
 * <b>libtorch 内置层的泛型工厂</b> —— 覆盖 {@code torch::nn} 下的<b>全部</b>
 * 内置模块（约 170 种），而不是手写一堆 switch 分支。
 *
 * <h2>设计思路</h2>
 * <p>libtorch 每个内置层都由「一个 Options 类 + 一个 Impl 类」组成，例如：</p>
 * <pre>
 *   LinearImpl(LinearOptions)
 *   Conv2dImpl(Conv2dOptions)
 *   BatchNorm1dImpl(BatchNormOptions)
 *   LSTMImpl(LSTMOptions)
 * </pre>
 *
 * <p>Options 类的字段名与 Python 侧 {@code nn.Linear(...)} 的关键字参数
 * <b>一一对应</b>（{@code in_features} / {@code out_features} / {@code eps} /
 * {@code p} / {@code num_layers} …），并且都有<b>流式 setter</b>：</p>
 *
 * <pre>
 *   LinearOptions().in_features(64).out_features(128).bias(true)
 * </pre>
 *
 * <p>所以只要知道「层类型名 + 超参表」，就能用反射把层构造出来。
 * 本类正是这个「反射工厂」。</p>
 *
 * <h2>为什么用反射</h2>
 * <ul>
 *   <li><b>全面</b>：新增的 libtorch 层只要 Options 有 setter 就自动支持，
 *       不需要改本文件；</li>
 *   <li><b>健壮</b>：某个字段类型不支持时只跳过该字段，不影响整层构造；</li>
 *   <li><b>可维护</b>：170 个层 × 平均 5 个字段 = 850 个赋值点，
 *       手写 switch 极易漏项。</li>
 * </ul>
 *
 * <h2>类型名规范化</h2>
 * <p>config.json 里的层类型 token 来自 {@code module_structure}，例如
 * {@code LINEAR}、{@code CONV_2D}、{@code BATCH_NORM_1D}。本类把它们
 * 规范化成 Java 类名：</p>
 * <pre>
 *   "LINEAR"       → LinearImpl      / LinearOptions
 *   "CONV_2D"      → Conv2dImpl      / Conv2dOptions
 *   "BATCH_NORM_1D"→ BatchNorm1dImpl / BatchNormOptions
 *   "SEQ"          → SequentialImpl  / （容器，无 Options）
 * </pre>
 */
public final class LayerFactory {
    private LayerFactory() { }

    // ==================================================================
    // 类型名规范化
    // ==================================================================

    /** 层 token → Options 类名。 */
    private static final Map<String, String> OPTIONS_CLASS = new HashMap<>();
    /** 层 token → Impl 类名。 */
    private static final Map<String, String> IMPL_CLASS = new HashMap<>();

    /** 容器类型（无 Options，靠子节点构造）。 */
    public static final String[] CONTAINERS = {
            "SEQUENTIAL", "MODULE_LIST", "MODULE_DICT", "PARAMETER_LIST",
            "PARAMETER_DICT", "ANY", "MODULE"
    };

    static {
        // ---- 线性 / 嵌入 ----
        put("LINEAR", "Linear", "Linear");
        put("BILINEAR", "Bilinear", "Bilinear");
        put("EMBEDDING", "Embedding", "Embedding");
        put("EMBEDDING_BAG", "EmbeddingBag", "EmbeddingBag");
        put("EMBEDDINGBAG", "EmbeddingBag", "EmbeddingBag");

        // ---- 归一化 ----
        put("LAYER_NORM", "LayerNorm", "LayerNorm");
        put("LAYERNORM", "LayerNorm", "LayerNorm");
        put("BATCH_NORM_1D", "BatchNorm1d", "BatchNorm1d");
        put("BATCH_NORM_2D", "BatchNorm2d", "BatchNorm2d");
        put("BATCH_NORM_3D", "BatchNorm3d", "BatchNorm3d");
        put("INSTANCE_NORM_1D", "InstanceNorm1d", "InstanceNorm1d");
        put("INSTANCE_NORM_2D", "InstanceNorm2d", "InstanceNorm2d");
        put("INSTANCE_NORM_3D", "InstanceNorm3d", "InstanceNorm3d");
        put("GROUP_NORM", "GroupNorm", "GroupNorm");
        put("LOCAL_RESPONSE_NORM", "LocalResponseNorm", "LocalResponseNorm");
        put("CROSS_MAP_LRN_2D", "CrossMapLRN2d", "CrossMapLRN2d");

        // ---- 卷积 ----
        put("CONV_1D", "Conv1d", "Conv1d");
        put("CONV_2D", "Conv2d", "Conv2d");
        put("CONV_3D", "Conv3d", "Conv3d");
        put("CONV_TRANSPOSE_1D", "ConvTranspose1d", "ConvTranspose1d");
        put("CONV_TRANSPOSE_2D", "ConvTranspose2d", "ConvTranspose2d");
        put("CONV_TRANSPOSE_3D", "ConvTranspose3d", "ConvTranspose3d");

        // ---- 激活 ----
        put("RELU", "ReLU", "ReLU");
        put("RELU6", "ReLU6", "ReLU6");
        put("LEAKY_RELU", "LeakyReLU", "LeakyReLU");
        put("LEAKYRELU", "LeakyReLU", "LeakyReLU");
        put("RRELU", "RReLU", "RReLU");
        put("GELU", "GELU", "GELU");
        put("SILU", "SiLU", "SiLU");
        put("SWISH", "SiLU", "SiLU");
        put("MISH", "Mish", "Mish");
        put("ELU", "ELU", "ELU");
        put("CELU", "CELU", "CELU");
        put("SELU", "SELU", "SELU");
        put("TANH", "Tanh", "Tanh");
        put("HARDTANH", "Hardtanh", "Hardtanh");
        put("HARDSHRINK", "Hardshrink", "Hardshrink");
        put("SOFTSHRINK", "Softshrink", "Softshrink");
        put("TANHSHRINK", "Tanhshrink", "Tanhshrink");
        put("SIGMOID", "Sigmoid", "Sigmoid");
        put("LOG_SIGMOID", "LogSigmoid", "LogSigmoid");
        put("SOFTPLUS", "Softplus", "Softplus");
        put("SOFTSIGN", "Softsign", "Softsign");
        put("GLU", "GLU", "GLU");
        put("LOG_SOFTMAX", "LogSoftmax", "LogSoftmax");
        put("SOFTMAX", "Softmax", "Softmax");
        put("SOFTMIN", "Softmin", "Softmin");
        put("SOFTMAX2D", "Softmax2d", "Softmax2d");
        put("PRELU", "PReLU", "PReLU");
        put("THRESHOLD", "Threshold", "Threshold");

        // ---- 变换 / 形状 ----
        put("FLATTEN", "Flatten", "Flatten");
        put("UNFLATTEN", "Unflatten", "Unflatten");
        put("IDENTITY", "Identity", "Identity");
        put("FOLD", "Fold", "Fold");
        put("UNFOLD", "Unfold", "Unfold");
        put("PIXEL_SHUFFLE", "PixelShuffle", "PixelShuffle");
        put("PIXEL_UNSHUFFLE", "PixelUnshuffle", "PixelUnshuffle");
        put("UPSAMPLE", "Upsample", "Upsample");
        put("COSINE_SIMILARITY", "CosineSimilarity", "CosineSimilarity");
        put("PAIRWISE_DISTANCE", "PairwiseDistance", "PairwiseDistance");

        // ---- 丢弃 ----
        put("DROPOUT", "Dropout", "Dropout");
        put("DROPOUT2D", "Dropout2d", "Dropout2d");
        put("DROPOUT_2D", "Dropout2d", "Dropout2d");
        put("DROPOUT3D", "Dropout3d", "Dropout3d");
        put("DROPOUT_3D", "Dropout3d", "Dropout3d");
        put("ALPHA_DROPOUT", "AlphaDropout", "AlphaDropout");
        put("FEATURE_ALPHA_DROPOUT", "FeatureAlphaDropout", "FeatureAlphaDropout");

        // ---- 池化 ----
        put("MAX_POOL_1D", "MaxPool1d", "MaxPool1d");
        put("MAX_POOL_2D", "MaxPool2d", "MaxPool2d");
        put("MAX_POOL_3D", "MaxPool3d", "MaxPool3d");
        put("AVG_POOL_1D", "AvgPool1d", "AvgPool1d");
        put("AVG_POOL_2D", "AvgPool2d", "AvgPool2d");
        put("AVG_POOL_3D", "AvgPool3d", "AvgPool3d");
        put("ADAPTIVE_MAX_POOL_1D", "AdaptiveMaxPool1d", "AdaptiveMaxPool1d");
        put("ADAPTIVE_MAX_POOL_2D", "AdaptiveMaxPool2d", "AdaptiveMaxPool2d");
        put("ADAPTIVE_MAX_POOL_3D", "AdaptiveMaxPool3d", "AdaptiveMaxPool3d");
        put("ADAPTIVE_AVG_POOL_1D", "AdaptiveAvgPool1d", "AdaptiveAvgPool1d");
        put("ADAPTIVE_AVG_POOL_2D", "AdaptiveAvgPool2d", "AdaptiveAvgPool2d");
        put("ADAPTIVE_AVG_POOL_3D", "AdaptiveAvgPool3d", "AdaptiveAvgPool3d");
        put("LP_POOL_1D", "LPPool1d", "LPPool1d");
        put("LP_POOL_2D", "LPPool2d", "LPPool2d");
        put("LP_POOL_3D", "LPPool3d", "LPPool3d");
        put("FRACTIONAL_MAX_POOL_2D", "FractionalMaxPool2d", "FractionalMaxPool2d");
        put("FRACTIONAL_MAX_POOL_3D", "FractionalMaxPool3d", "FractionalMaxPool3d");
        put("MAX_UNPOOL_1D", "MaxUnpool1d", "MaxUnpool1d");
        put("MAX_UNPOOL_2D", "MaxUnpool2d", "MaxUnpool2d");
        put("MAX_UNPOOL_3D", "MaxUnpool3d", "MaxUnpool3d");

        // ---- 填充 ----
        put("ZERO_PAD_1D", "ZeroPad1d", "ZeroPad1d");
        put("ZERO_PAD_2D", "ZeroPad2d", "ZeroPad2d");
        put("ZERO_PAD_3D", "ZeroPad3d", "ZeroPad3d");
        put("CONSTANT_PAD_1D", "ConstantPad1d", "ConstantPad1d");
        put("CONSTANT_PAD_2D", "ConstantPad2d", "ConstantPad2d");
        put("CONSTANT_PAD_3D", "ConstantPad3d", "ConstantPad3d");
        put("REFLECTION_PAD_1D", "ReflectionPad1d", "ReflectionPad1d");
        put("REFLECTION_PAD_2D", "ReflectionPad2d", "ReflectionPad2d");
        put("REFLECTION_PAD_3D", "ReflectionPad3d", "ReflectionPad3d");
        put("REPLICATION_PAD_1D", "ReplicationPad1d", "ReplicationPad1d");
        put("REPLICATION_PAD_2D", "ReplicationPad2d", "ReplicationPad2d");
        put("REPLICATION_PAD_3D", "ReplicationPad3d", "ReplicationPad3d");

        // ---- 循环 ----
        put("RNN", "RNN", "RNN");
        put("LSTM", "LSTM", "LSTM");
        put("GRU", "GRU", "GRU");
        put("RNN_CELL", "RNNCell", "RNNCell");
        put("LSTM_CELL", "LSTMCell", "LSTMCell");
        put("GRU_CELL", "GRUCell", "GRUCell");

        // ---- Transformer ----
        put("MULTIHEAD_ATTENTION", "MultiheadAttention", "MultiheadAttention");
        put("TRANSFORMER", "Transformer", "Transformer");
        put("TRANSFORMER_ENCODER", "TransformerEncoder", "TransformerEncoder");
        put("TRANSFORMER_DECODER", "TransformerDecoder", "TransformerDecoder");
        put("TRANSFORMER_ENCODER_LAYER", "TransformerEncoderLayer", "TransformerEncoderLayer");
        put("TRANSFORMER_DECODER_LAYER", "TransformerDecoderLayer", "TransformerDecoderLayer");

        // ---- 损失（作为层也能出现在结构里）----
        put("BCELOSS", "BCELoss", "BCELoss");
        put("BCE_WITH_LOGITS_LOSS", "BCEWithLogitsLoss", "BCEWithLogitsLoss");
        put("CROSS_ENTROPY_LOSS", "CrossEntropyLoss", "CrossEntropyLoss");
        put("KLDIV_LOSS", "KLDivLoss", "KLDivLoss");
        put("L1_LOSS", "L1Loss", "L1Loss");
        put("MSE_LOSS", "MSELoss", "MSELoss");
        put("MULTI_LABEL_MARGIN_LOSS", "MultiLabelMarginLoss", "MultiLabelMarginLoss");
        put("MULTI_LABEL_SOFT_MARGIN_LOSS", "MultiLabelSoftMarginLoss", "MultiLabelSoftMarginLoss");
        put("MULTI_MARGIN_LOSS", "MultiMarginLoss", "MultiMarginLoss");
        put("NLL_LOSS", "NLLLoss", "NLLLoss");
        put("POISSON_NLL_LOSS", "PoissonNLLLoss", "PoissonNLLLoss");
        put("SMOOTH_L1_LOSS", "SmoothL1Loss", "SmoothL1Loss");
        put("HUBER_LOSS", "HuberLoss", "HuberLoss");
        put("MARGIN_RANKING_LOSS", "MarginRankingLoss", "MarginRankingLoss");
        put("COSINE_EMBEDDING_LOSS", "CosineEmbeddingLoss", "CosineEmbeddingLoss");
        put("HINGE_EMBEDDING_LOSS", "HingeEmbeddingLoss", "HingeEmbeddingLoss");
        put("CTC_LOSS", "CTCLoss", "CTCLoss");
        put("TRIPLET_MARGIN_LOSS", "TripletMarginLoss", "TripletMarginLoss");
        put("ADAPTIVE_LOG_SOFTMAX_WITH_LOSS", "AdaptiveLogSoftmaxWithLoss", "AdaptiveLogSoftmaxWithLoss");
    }

    private static void put(String token, String base, String implBase) {
        String t = token.toUpperCase(Locale.ROOT);
        OPTIONS_CLASS.put(t, "org.bytedeco.pytorch.nn.options." + base + "Options");
        IMPL_CLASS.put(t, "org.bytedeco.pytorch.nn.modules." + implBase + "Impl");
    }

    /** 是否是容器（没有 Options，靠子节点构造）。 */
    public static boolean isContainer(String token) {
        if (token == null) return false;
        String t = token.toUpperCase(Locale.ROOT);
        for (String c : CONTAINERS) {
            if (c.equals(t)) return true;
        }
        return false;
    }

    /** 列出所有支持的层 token（供文档 / 校验用）。 */
    public static java.util.Set<String> supportedTokens() {
        return Collections.unmodifiableSet(
                new java.util.TreeSet<>(OPTIONS_CLASS.keySet()));
    }

    // ==================================================================
    // 构造
    // ==================================================================

    /**
     * 用反射构造一个内置层。
     *
     * @param kind  层类型 token（{@code LINEAR} / {@code CONV_2D} / …）
     * @param attrs 超参表（{@code in_features} → {@code "64"}）
     * @return 构造好的模块；无法构造时返回 {@code null}
     */
    public static Module create(String kind, Map<String, String> attrs) {
        if (kind == null) return null;
        String t = kind.toUpperCase(Locale.ROOT);

        // ---- 卷积：要用 DetailConv*Options（完整的 stride/padding/dilation）----
        Module conv = createConv(t, attrs);
        if (conv != null) return conv;

        // ---- 先查运行时扫描出来的目录（覆盖 libtorch 全部内置层）----
        LayerCatalog.Entry entry = LayerCatalog.lookup(t);
        Class<?> optCls = entry != null ? entry.optionsClass() : null;
        Class<?> implCls = entry != null ? entry.implClass() : null;

        // ---- 目录里没有就退回静态映射表 ----
        if (optCls == null || implCls == null) {
            optCls = loadClass(OPTIONS_CLASS.get(t));
            implCls = loadClass(IMPL_CLASS.get(t));
        }
        if (optCls == null || implCls == null) {
            // 退回到「按 Options 类名推导 Impl 类名」的通用规则
            optCls = loadClass("org.bytedeco.pytorch.nn.options." + stripSuffix(t) + "Options");
            implCls = loadClass("org.bytedeco.pytorch.nn.modules." + stripSuffix(t) + "Impl");
            if (optCls == null || implCls == null) return null;
        }

        try {
            // 1) 造 Options
            Object opts = newOptions(optCls, attrs);
            if (opts == null) return null;

            // 2) 造 Impl
            Module m = newImpl(implCls, opts);
            if (m != null) return m;

            // 3) 退回到「无 Options 的直接构造」
            return newImplPositional(implCls);
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 构造卷积层（Conv1d / Conv2d / Conv3d / ConvTranspose*）。
     *
     * <p>卷积的 Options 有两个版本：{@code Conv2dOptions}（简版）与
     * {@code DetailConv2dOptions}（完整版，含 stride/padding/dilation/groups）。
     * Impl 的构造函数只接受 {@code Conv2dOptions}，但内部会把它转成
     * detail 版，所以这里要先用简版构造、再把缺的字段补上。</p>
     */
    private static Module createConv(String t, Map<String, String> attrs) {
        int dim = 0;
        boolean transpose = false;
        if (t.startsWith("CONV_TRANSPOSE_1D")) { dim = 1; transpose = true; }
        else if (t.startsWith("CONV_TRANSPOSE_2D")) { dim = 2; transpose = true; }
        else if (t.startsWith("CONV_TRANSPOSE_3D")) { dim = 3; transpose = true; }
        else if (t.startsWith("CONV_1D")) dim = 1;
        else if (t.startsWith("CONV_2D")) dim = 2;
        else if (t.startsWith("CONV_3D")) dim = 3;
        if (dim == 0) return null;

        try {
            Class<?> implCls = loadClass(IMPL_CLASS.get(t));
            if (implCls == null) return null;

            // 先用 Detail 版本造 Options（字段更全）
            Object detail = createDetailConvOptions(dim, attrs);
            if (detail == null) return null;

            Module m = newImpl(implCls, detail);
            if (m != null) return m;

            // Detail 版本不匹配时，退回简版
            Class<?> simple = loadClass(OPTIONS_CLASS.get(t));
            if (simple == null) return null;
            Object opts = newOptions(simple, attrs);
            if (opts == null) return null;
            return newImpl(implCls, opts);
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 造 Options 实例。
     *
     * <p>优先「无参构造 + setter 灌值」（最通用，libtorch 大多数 Options 都有
     * 无参构造 + 流式 setter）；没有无参构造时，用「参数能从 attrs 凑齐」的
     * 构造器。</p>
     *
     * <p><b>关键</b>：必须排除 JavaCPP 的 {@code XxxOptions(Pointer p)}
     * cast 构造器 —— 它会把 Options 当成 native 指针，直接 SIGSEGV。</p>
     */
    private static Object newOptions(Class<?> optCls, Map<String, String> attrs) {
        // 优先无参构造
        try {
            Constructor<?> c = optCls.getDeclaredConstructor();
            c.setAccessible(true);
            Object o = c.newInstance();
            LayerOptions.apply(o, attrs);
            return o;
        } catch (Throwable ignored) {}

        // 退回到：找到「参数最少且能凑齐」的构造函数，用 attrs 里同名的值填充
        Constructor<?> best = null;
        for (Constructor<?> c : optCls.getDeclaredConstructors()) {
            Class<?>[] ps = c.getParameterTypes();
            if (ps.length == 1 && ps[0] == org.bytedeco.javacpp.Pointer.class) continue;
            if (best == null || c.getParameterCount() < best.getParameterCount()) best = c;
        }
        if (best == null) return null;
        Object[] argv = buildArgs(best, attrs);
        if (argv == null) return null;
        try {
            best.setAccessible(true);
            Object o = best.newInstance(argv);
            applySetters(o, attrs);
            return o;
        } catch (Throwable t) {
            return null;
        }
    }

    /** 按构造函数的参数名从 attrs 里取值。 */
    private static Object[] buildArgs(Constructor<?> c, Map<String, String> attrs) {
        Class<?>[] types = c.getParameterTypes();
        Object[] out = new Object[types.length];
        java.lang.reflect.Parameter[] ps = c.getParameters();
        for (int i = 0; i < types.length; i++) {
            String name = ps[i].getName();
            String v = attrs.get(name);
            if (v == null) {
                // 退化：按参数位置猜（in_channels / out_channels / kernel_size ...）
                v = guessPositional(attrs, i, name);
            }
            if (v == null) {
                // 该参数没有默认值 → 构造不了
                return null;
            }
            Object conv = convertForSetter(v, types[i]);
            if (conv == null) return null;
            out[i] = conv;
        }
        return out;
    }

    /**
     * 用「参数名」从 attrs 取值（供自定义 block 使用）。
     *
     * <p>与 {@link #buildArgs} 的区别：这里不猜位置，只按名字精确匹配，
     * 匹配不上就返回 {@code null}（表示「这个构造函数凑不齐」）。</p>
     */
    static Object[] buildArgsByName(Constructor<?> c, Map<String, String> attrs) {
        Class<?>[] types = c.getParameterTypes();
        Object[] out = new Object[types.length];
        java.lang.reflect.Parameter[] ps = c.getParameters();
        for (int i = 0; i < types.length; i++) {
            String name = ps[i].getName();
            String v = attrs.get(name);
            if (v == null) v = attrs.get(name.toLowerCase(Locale.ROOT));
            if (v == null) return null;
            Object conv = convertForSetter(v, types[i]);
            if (conv == null) return null;
            out[i] = conv;
        }
        return out;
    }

    /** 按位置猜参数值。 */
    private static String guessPositional(Map<String, String> attrs, int index, String paramName) {
        // libtorch 里常见的位置顺序
        String[] order = {
                "in_features", "out_features",
                "in_channels", "out_channels", "kernel_size",
                "num_embeddings", "embedding_dim",
                "num_features",
                "input_size", "hidden_size",
                "embed_dim", "num_heads",
                "d_model", "nhead",
                "num_groups", "num_channels",
                "normalized_shape",
                "output_size"
        };
        for (int i = 0; i < order.length; i++) {
            if (order[i].equalsIgnoreCase(paramName)) {
                return attrs.get(order[i]);
            }
        }
        return null;
    }

    /** 把字符串值转成目标类型。 */
    private static Object convert(String v, Class<?> target) {
        try {
            if (target == long.class || target == Long.class) {
                return (long) Double.parseDouble(v.trim());
            }
            if (target == int.class || target == Integer.class) {
                return (int) Double.parseDouble(v.trim());
            }
            if (target == double.class || target == Double.class) {
                return Double.parseDouble(v.trim());
            }
            if (target == float.class || target == Float.class) {
                return Float.parseFloat(v.trim());
            }
            if (target == boolean.class || target == Boolean.class) {
                return Boolean.parseBoolean(v.trim().toLowerCase(Locale.ROOT));
            }
            if (target == String.class) {
                return v;
            }
            if (target.isEnum()) {
                for (Object o : target.getEnumConstants()) {
                    if (String.valueOf(o).equalsIgnoreCase(v.trim())) return o;
                }
                return null;
            }
            if (target == org.bytedeco.javacpp.LongPointer.class
                    || target == org.bytedeco.javacpp.IntPointer.class) {
                // ExpandingArray<long> 之类
                return null;
            }
        } catch (Throwable ignored) {}
        return null;
    }

    /** 用 setter 把 attrs 灌进 Options。 */
    private static void applySetters(Object opts, Map<String, String> attrs) {
        if (opts == null || attrs == null || attrs.isEmpty()) return;
        // 按字段名排序，保证 "kernel_size" 先于依赖它的字段
        Map<String, String> sorted = new TreeMap<>(attrs);
        for (Map.Entry<String, String> e : sorted.entrySet()) {
            String key = e.getKey();
            String val = e.getValue();
            Method setter = findSetter(opts.getClass(), key);
            if (setter == null) continue;
            Object conv = convertForSetter(val, setter.getParameterTypes()[0]);
            if (conv == null) continue;
            try {
                setter.setAccessible(true);
                setter.invoke(opts, conv);
            } catch (Throwable ignored) {
                // 单个字段失败不影响其它字段
            }
        }
    }

    /** 找 Options 上的 setter（名字相同、返回自身、有一个参数）。 */
    private static Method findSetter(Class<?> cls, String field) {
        String want = field.toLowerCase(Locale.ROOT);
        Method best = null;
        for (Method m : cls.getMethods()) {
            if (m.getParameterCount() != 1) continue;
            if (!m.getReturnType().equals(cls)) continue;
            String mn = m.getName().toLowerCase(Locale.ROOT);
            if (mn.equals(want)) return m;
            if (best == null && mn.equals("set" + want)) best = m;
        }
        return best;
    }

    /** 按 setter 的参数类型转换值（含 ExpandingArray / LongVector 等）。 */
    private static Object convertForSetter(String val, Class<?> target) {
        Object simple = convert(val, target);
        if (simple != null) return simple;

        // long[] / LongPointer（ExpandingArray<long>）
        if (target == org.bytedeco.javacpp.LongPointer.class) {
            long[] a = parseLongArray(val);
            if (a == null) return null;
            org.bytedeco.javacpp.LongPointer p = new org.bytedeco.javacpp.LongPointer(a.length);
            for (int i = 0; i < a.length; i++) p.put(i, a[i]);
            return p;
        }
        if (target == org.bytedeco.pytorch.LongVector.class) {
            long[] a = parseLongArray(val);
            if (a == null) return null;
            org.bytedeco.pytorch.LongVector v = new org.bytedeco.pytorch.LongVector(a.length);
            for (int i = 0; i < a.length; i++) v.put(i, a[i]);
            return v;
        }
        // std::vector<int64_t>（LayerNorm 的 normalized_shape）
        if (target == org.bytedeco.pytorch.LongVector.class
                || target == org.bytedeco.javacpp.LongPointer.class) {
            long[] a = parseLongArray(val);
            if (a == null) return null;
            org.bytedeco.pytorch.LongVector v = new org.bytedeco.pytorch.LongVector(a.length);
            for (int i = 0; i < a.length; i++) v.put(i, a[i]);
            return v;
        }
        if (target == org.bytedeco.pytorch.LongOptional.class) {
            long[] a = parseLongArray(val);
            if (a == null || a.length == 0) return null;
            return new org.bytedeco.pytorch.LongOptional(a[0]);
        }
        if (target == org.bytedeco.javacpp.DoublePointer.class) {
            double[] a = parseDoubleArray(val);
            if (a == null) return null;
            org.bytedeco.javacpp.DoublePointer p = new org.bytedeco.javacpp.DoublePointer(a.length);
            for (int i = 0; i < a.length; i++) p.put(i, a[i]);
            return p;
        }
        if (target == org.bytedeco.javacpp.BoolPointer.class) {
            org.bytedeco.javacpp.BoolPointer p = new org.bytedeco.javacpp.BoolPointer(1);
            p.put(0, Boolean.parseBoolean(val.trim().toLowerCase(Locale.ROOT)));
            return p;
        }
        // std::vector<double>
        if (target == org.bytedeco.pytorch.DoubleVector.class) {
            double[] a = parseDoubleArray(val);
            if (a == null) return null;
            org.bytedeco.pytorch.DoubleVector v = new org.bytedeco.pytorch.DoubleVector(a.length);
            for (int i = 0; i < a.length; i++) v.put(i, a[i]);
            return v;
        }
        return null;
    }

    private static long[] parseLongArray(String s) {
        if (s == null) return null;
        String t = s.trim();
        if (t.startsWith("[") && t.endsWith("]")) t = t.substring(1, t.length() - 1);
        if (t.isEmpty()) return new long[0];
        String[] parts = t.split(",");
        long[] out = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            try {
                out[i] = (long) Double.parseDouble(parts[i].trim());
            } catch (NumberFormatException e) {
                out[i] = 0;
            }
        }
        return out;
    }

    private static double[] parseDoubleArray(String s) {
        if (s == null) return null;
        String t = s.trim();
        if (t.startsWith("[") && t.endsWith("]")) t = t.substring(1, t.length() - 1);
        if (t.isEmpty()) return new double[0];
        String[] parts = t.split(",");
        double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) {
            try {
                out[i] = Double.parseDouble(parts[i].trim());
            } catch (NumberFormatException e) {
                out[i] = 0;
            }
        }
        return out;
    }

    /**
     * 用 Options 构造 Impl。
     *
     * <p><b>关键</b>：必须排除 JavaCPP 生成的「指针 cast 构造器」
     * （{@code XxxImpl(Pointer p)}）。它只有一个 {@code Pointer} 参数，
     * 而 {@code Options} 本身就是 {@code Pointer} 的子类，所以
     * {@code t[0].isInstance(opts)} 会为真 —— 一旦误选它，就会把 Options
     * 当成 native 指针解释，直接 SIGSEGV（实测崩在
     * {@code SharedPtrAdapter<torch::nn::ReLUImpl>::SharedPtrAdapter(...)}）。</p>
     */
    private static Module newImpl(Class<?> implCls, Object opts) {
        if (opts == null) return null;
        // 先找「参数类型 == Options 具体类」的构造器（最精确）
        for (Constructor<?> c : implCls.getDeclaredConstructors()) {
            Class<?>[] t = c.getParameterTypes();
            if (t.length != 1) continue;
            if (t[0] == org.bytedeco.javacpp.Pointer.class) continue;   // 排除 cast 构造器
            if (!t[0].isInstance(opts)) continue;
            Module m = newInstance(c, opts);
            if (m != null) return m;
        }
        // 再放宽：Options 的父类 / 接口
        for (Constructor<?> c : implCls.getDeclaredConstructors()) {
            Class<?>[] t = c.getParameterTypes();
            if (t.length != 1) continue;
            if (t[0] == org.bytedeco.javacpp.Pointer.class) continue;
            if (!t[0].isInstance(opts)) continue;
            Module m = newInstance(c, opts);
            if (m != null) return m;
        }
        return null;
    }

    /** 反射调用一个单参构造器，返回 Module（非 Module 或失败则 null）。 */
    private static Module newInstance(Constructor<?> c, Object arg) {
        try {
            c.setAccessible(true);
            Object o = c.newInstance(arg);
            return (o instanceof Module) ? (Module) o : null;
        } catch (Throwable ignored) {
            return null;
        }
    }

    /** 没有 Options 时，用位置参数直接构造 Impl。 */
    private static Module newImplPositional(Class<?> implCls) {
        for (Constructor<?> c : implCls.getDeclaredConstructors()) {
            if (c.getParameterCount() == 0) {
                try {
                    c.setAccessible(true);
                    Object o = c.newInstance();
                    if (o instanceof Module) return (Module) o;
                } catch (Throwable ignored) {}
            }
        }
        return null;
    }

    /** token → 去掉常见后缀的类名基元（用于回退推导）。 */
    private static String stripSuffix(String token) {
        String t = token.toLowerCase(Locale.ROOT);
        // conv_2d → Conv2d
        t = t.replace("_1d", "1d").replace("_2d", "2d").replace("_3d", "3d");
        t = t.replace("_", "");
        return Character.toUpperCase(t.charAt(0)) + t.substring(1);
    }

    private static Class<?> loadClass(String name) {
        if (name == null) return null;
        try {
            return Class.forName(name);
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * 构造 DetailConv*Options（带完整 stride/padding/dilation/groups/bias 的版本）。
     *
     * <p>{@code Conv2dOptions} 只有 {@code in_channels/out_channels/kernel_size}，
     * 而 {@code DetailConv2dOptions} 才有 {@code stride/padding/dilation/groups/bias}。</p>
     *
     * @param dim   1 / 2 / 3
     * @param attrs 超参表
     * @return Options；构造失败返回 {@code null}
     */
    static Object createDetailConvOptions(int dim, Map<String, String> attrs) {
        try {
            long ic = longOf(attrs, "in_channels", 0);
            long oc = longOf(attrs, "out_channels", 0);
            long[] ks = longArrayOf(attrs, "kernel_size", 1);
            org.bytedeco.javacpp.LongPointer ksp = new org.bytedeco.javacpp.LongPointer(ks.length);
            for (int i = 0; i < ks.length; i++) ksp.put(i, ks[i]);

            Object o;
            switch (dim) {
                case 1: o = new DetailConv1dOptions(ic, oc, ksp); break;
                case 2: o = new DetailConv2dOptions(ic, oc, ksp); break;
                default: o = new DetailConv3dOptions(ic, oc, ksp); break;
            }
            applySetters(o, attrs);
            applyConvPadding(o, attrs);
            return o;
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * 设置卷积的 padding。
     *
     * <p>{@code padding} 的类型是 {@code std::variant<ExpandingArray<N>, kValid, kSame>}，
     * 没有公开的构造器，只能拿 options 里那个成员的<b>引用</b>再赋值。
     * 这里统一按「显式数字 padding」处理（最常见）；{@code same} / {@code valid}
     * 这类符号值走默认值。</p>
     */
    private static void applyConvPadding(Object opts, Map<String, String> attrs) {
        String p = attrs.get("padding");
        if (p == null) return;
        String v = p.trim().toLowerCase(Locale.ROOT);
        if (v.equals("same") || v.equals("valid")) return;   // 保持 libtorch 默认
        long[] pv = parseLongArray(p);
        if (pv == null || pv.length == 0) return;
        try {
            Object paddingObj = null;
            try {
                Method m = opts.getClass().getMethod("padding");
                paddingObj = m.invoke(opts);
            } catch (Throwable ignored) {}
            if (paddingObj == null) return;

            int dim = 1;
            if (opts instanceof DetailConv2dOptions) dim = 2;
            else if (opts instanceof DetailConv3dOptions) dim = 3;

            org.bytedeco.javacpp.LongPointer lp =
                    new org.bytedeco.javacpp.LongPointer(dim);
            for (int i = 0; i < dim; i++) {
                lp.put(i, pv.length == 1 ? pv[0] : pv[i]);
            }
            // std::variant 的 put：把 ExpandingArray 写进去
            Method put = null;
            for (Method m : paddingObj.getClass().getMethods()) {
                if (m.getName().equals("put") && m.getParameterCount() == 1
                        && m.getParameterTypes()[0] == org.bytedeco.javacpp.LongPointer.class) {
                    put = m;
                    break;
                }
            }
            if (put != null) {
                put.setAccessible(true);
                put.invoke(paddingObj, lp);
            }
        } catch (Throwable ignored) {
            // padding 设置失败不影响其它属性
        }
    }

    private static long longOf(Map<String, String> attrs, String key, long def) {
        String v = attrs.get(key);
        if (v == null) return def;
        try {
            return (long) Double.parseDouble(v.trim());
        } catch (NumberFormatException e) {
            return def;
        }
    }

    private static long[] longArrayOf(Map<String, String> attrs, String key, long def) {
        String v = attrs.get(key);
        if (v == null) return new long[]{def};
        long[] a = parseLongArray(v);
        if (a == null || a.length == 0) return new long[]{def};
        return a;
    }
}
