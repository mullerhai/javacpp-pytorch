/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject of the "Classpath" exception),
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
import org.bytedeco.pytorch.nn.modules.*;

import java.io.File;
import java.io.IOException;
import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;

/**
 * <b>libtorch 内置层的<b>自动发现</b>目录</b>。
 *
 * <h2>为什么不用手写映射表</h2>
 * <p>libtorch 的 {@code torch::nn} 有 120+ 个内置模块，而且每次升级 libtorch
 * 都会增删。如果用 {@code switch (kind)} 手写映射，必然漏项 —— 漏掉的层在
 * 复原时会「退化」成空模块，模型直接推理不出来。</p>
 *
 * <p>本类改为<b>运行时扫描 classpath</b>：找出
 * {@code org.bytedeco.pytorch.nn.modules} 包下所有 {@code *Impl} 类，
 * 再在 {@code org.bytedeco.pytorch.nn.options} 里找到对应的
 * {@code *Options} 类，于是得到一张「层 token → (Impl 类, Options 类)」
 * 的完整表。</p>
 *
 * <p>好处：</p>
 * <ul>
 *   <li><b>全面</b>：libtorch 有什么就支持什么，升级即自动覆盖；</li>
 *   <li><b>健壮</b>：扫描失败时回落到内置的静态表，绝不因此崩掉；</li>
 *   <li><b>免维护</b>：不需要手工维护 170 条映射。</li>
 * </ul>
 *
 * <h2>token 归一化规则</h2>
 * <p>token 与类名用<b>同一套</b>归一化规则，所以能一一对上：</p>
 * <pre>
 *   token "CONV_2D"       → 归一化 "CONV2D"   ↔ 类 Conv2dImpl
 *   token "BATCH_NORM_1D" → 归一化 "BATCHNORM1D" ↔ 类 BatchNorm1dImpl
 *   token "LAYER_NORM"    → 归一化 "LAYERNORM"  ↔ 类 LayerNormImpl
 *   token "RELU"          → 归一化 "RELU"      ↔ 类 ReLUImpl
 *   token "LEAKY_RELU"    → 归一化 "LEAKYRELU"  ↔ 类 LeakyReLUImpl
 * </pre>
 * <p>规则：<b>去掉所有非字母数字字符 + 转大写</b>。</p>
 *
 * <h2>别名</h2>
 * <p>少数 token 与类名对不上（历史命名 / 缩写），用 {@link #ALIASES} 显式映射：</p>
 * <pre>
 *   "SWISH" → "SILU"        （SiLUImpl）
 *   "DROPOUT2D" → "DROPOUT2D"（本来就是）
 *   "RMS_NORM" → 无对应内置层（属用户自定义块）
 * </pre>
 */
public final class LayerCatalog {
    private LayerCatalog() { }

    // ==================================================================
    // 目录项
    // ==================================================================

    /** 一个内置层的描述。 */
    public static final class Entry {
        /** 层 token（归一化后的大写形式）。 */
        public final String key;
        /** 层 token（原始形式，用于报错信息）。 */
        public final String token;
        /** {@code *Impl} 类。 */
        public final Class<?> implClass;
        /** {@code *Options} 类（可能为 null —— 有些层没有 Options）。 */
        public final Class<?> optionsClass;
        /** Options 类对应的构造函数参数个数（用于决定构造策略）。 */
        public final int optionsCtorArity;

        Entry(String key, String token, Class<?> implClass,
              Class<?> optionsClass, int optionsCtorArity) {
            this.key = key;
            this.token = token;
            this.implClass = implClass;
            this.optionsClass = optionsClass;
            this.optionsCtorArity = optionsCtorArity;
        }

        /** {@code *Impl} 类。 */
        public Class<?> implClass() { return implClass; }

        /** {@code *Options} 类；可能是 {@code null}。 */
        public Class<?> optionsClass() { return optionsClass; }

        /** Options 类「最简」构造器的参数个数（0 = 有无参构造）。 */
        public int optionsCtorArity() { return optionsCtorArity; }

        @Override public String toString() {
            return key + " → " + implClass.getSimpleName()
                    + (optionsClass != null ? " / " + optionsClass.getSimpleName() : "");
        }
    }

    /** 内置层包名（Impl）。 */
    private static final String IMPL_PKG = "org.bytedeco.pytorch/nn/modules/";
    /** 内置层包名（Options）。 */
    private static final String OPTIONS_PKG = "org.bytedeco/pytorch/nn/options/";
    /** 容器包名。 */
    private static final String CONTAINER_PKG = "org/bytedeco/pytorch/nn/modules/container/";

    /** token 别名 → 真实 token。 */
    private static final Map<String, String> ALIASES = new LinkedHashMap<>();

    static {
        // 历史命名 / 缩写
        ALIASES.put("SWISH", "SILU");
        ALIASES.put("LAYERNORM", "LAYERNORM");
        ALIASES.put("EMBEDDINGBAG", "EMBEDDINGBAG");
        ALIASES.put("DROPOUT1D", "DROPOUT");
        ALIASES.put("SOFTMAX2D", "SOFTMAX2D");
        ALIASES.put("CONVTRANSPOSE1D", "CONVTRANSPOSE1D");
    }

    /** 归一化后的 token → 层描述。 */
    private static volatile Map<String, Entry> ENTRIES;

    /** 扫描是否成功（false 表示用了回落表）。 */
    private static volatile boolean SCANNED;

    /** 扫描过程中的诊断信息。 */
    private static volatile String SCAN_INFO = "";

    // ==================================================================
    // 查询
    // ==================================================================

    /**
     * 查一个 token 对应的内置层。
     *
     * @param kind 层 token（大小写、下划线都随意）
     * @return 层描述；没有则返回 {@code null}
     */
    public static Entry lookup(String kind) {
        if (kind == null) return null;
        Map<String, Entry> m = entries();
        Entry e = m.get(normalize(kind));
        if (e != null) return e;
        // 别名
        String alias = ALIASES.get(normalize(kind));
        if (alias != null) return m.get(normalize(alias));
        return null;
    }

    /** 是否是已知的内置层。 */
    public static boolean isBuiltin(String kind) {
        return lookup(kind) != null;
    }

    /** 全部内置层的 token（归一化形式，排序）。 */
    public static Set<String> supportedTokens() {
        return Collections.unmodifiableSet(new TreeSet<>(entries().keySet()));
    }

    /** 全部内置层描述。 */
    public static Map<String, Entry> all() {
        return Collections.unmodifiableMap(entries());
    }

    /** 扫描是否成功（false 表示使用了回落表）。 */
    public static boolean scanned() {
        return SCANNED;
    }

    /** 扫描诊断信息。 */
    public static String scanInfo() {
        return SCAN_INFO;
    }

    // ==================================================================
    // 归一化
    // ==================================================================

    /**
     * 归一化 token / 类名：去掉非字母数字字符并转大写。
     *
     * <p>{@code "CONV_2D"} / {@code "Conv2dImpl"} → {@code "CONV2D"}。</p>
     */
    public static String normalize(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (Character.isLetterOrDigit(c)) sb.append(Character.toUpperCase(c));
        }
        return sb.toString();
    }

    // ==================================================================
    // 扫描
    // ==================================================================

    private static Map<String, Entry> entries() {
        Map<String, Entry> m = ENTRIES;
        if (m != null) return m;
        synchronized (LayerCatalog.class) {
            if (ENTRIES != null) return ENTRIES;
            Map<String, Entry> scanned = scan();
            if (scanned == null || scanned.isEmpty()) {
                scanned = fallback();
                SCANNED = false;
                SCAN_INFO = "classpath 扫描失败，使用内置回落表（" + scanned.size() + " 项）";
            } else {
                SCANNED = true;
                SCAN_INFO = "classpath 扫描到 " + scanned.size() + " 个内置层";
            }
            ENTRIES = Collections.unmodifiableMap(scanned);
            return ENTRIES;
        }
    }

    /** 扫描 classpath，找所有内置层。 */
    private static Map<String, Entry> scan() {
        try {
            // 1) 找到 nn.modules 所在的 classpath 条目
            URL url = org.bytedeco.pytorch.nn.Module.class.getProtectionDomain()
                    .getCodeSource().getLocation();
            if (url == null) return null;
            File root = new File(url.toURI());

            // 2) 列出所有 *Impl 类名
            Set<String> implNames = new TreeSet<>();
            Set<String> optionNames = new TreeSet<>();
            if (root.isDirectory()) {
                listDir(new File(root, IMPL_PKG), implNames, true);
                listDir(new File(root, CONTAINER_PKG), implNames, false);
                listDir(new File(root, OPTIONS_PKG), optionNames, false);
            } else {
                listJar(root, implNames, optionNames);
            }
            if (implNames.isEmpty()) return null;

            // 3) 匹配 Impl → Options
            Map<String, Entry> out = new TreeMap<>();
            for (String cls : implNames) {
                String simple = cls.substring(cls.lastIndexOf('.') + 1);
                if (!simple.endsWith("Impl")) continue;
                if (simple.endsWith("ImplBase") || simple.endsWith("ImplCloneable")) continue;
                if (simple.endsWith("ImplBaseBase")) continue;

                String base = simple.substring(0, simple.length() - "Impl".length());
                Class<?> implClass = load(cls);
                if (implClass == null) continue;

                // Options 类：优先 <Base>Options，其次从 Impl 的构造函数里找
                Class<?> optClass = load("org.bytedeco.pytorch.nn.options." + base + "Options");
                if (optClass == null) {
                    optClass = findOptionsCtorType(implClass);
                }
                int arity = optionsArity(optClass);

                String key = normalize(base);
                if (key.isEmpty()) continue;
                out.put(key, new Entry(key, base, implClass, optClass, arity));
            }
            return out;
        } catch (Throwable t) {
            SCAN_INFO = "扫描异常: " + t;
            return null;
        }
    }

    /** 列出目录下的类（可选只取 *Impl）。 */
    private static void listDir(File dir, Set<String> out, boolean onlyImpl) {
        File[] fs = dir.listFiles();
        if (fs == null) return;
        for (File f : fs) {
            String n = f.getName();
            if (!n.endsWith(".class")) continue;
            if (n.contains("$")) continue;      // 内部类
            String cls = n.substring(0, n.length() - ".class".length());
            if (onlyImpl && !cls.endsWith("Impl")) continue;
            if (onlyImpl && (cls.endsWith("ImplBase") || cls.endsWith("ImplCloneable")
                    || cls.endsWith("ImplBaseBase"))) continue;
            out.add(pkgFromDir(dir) + "." + cls);
        }
    }

    /** 从目录反推包名。 */
    private static String pkgFromDir(File dir) {
        // dir 的路径形如 <root>/org/bytedeco/pytorch/nn/modules
        String p = dir.getAbsolutePath().replace(File.separatorChar, '/');
        int i = p.lastIndexOf("/org/");
        if (i < 0) return "";
        return p.substring(i + 1).replace('/', '.');
    }

    /** 列出 jar 里的类。 */
    private static void listJar(File jar, Set<String> impls, Set<String> options) {
        try (JarFile jf = new JarFile(jar)) {
            Enumeration<JarEntry> en = jf.entries();
            while (en.hasMoreElements()) {
                JarEntry e = en.nextElement();
                String n = e.getName();
                if (!n.endsWith(".class") || n.contains("$")) continue;
                String cls = n.substring(0, n.length() - ".class".length()).replace('/', '.');
                if (n.startsWith(IMPL_PKG) || n.startsWith(CONTAINER_PKG)) {
                    String simple = cls.substring(cls.lastIndexOf('.') + 1);
                    if (!simple.endsWith("Impl")) continue;
                    if (simple.endsWith("ImplBase") || simple.endsWith("ImplCloneable")
                            || simple.endsWith("ImplBaseBase")) continue;
                    impls.add(cls);
                } else if (n.startsWith(OPTIONS_PKG)) {
                    options.add(cls);
                }
            }
        } catch (IOException ignored) {
            // jar 读不了就当没有
        }
    }

    /** 从 Impl 的构造函数里找出 Options 类型。 */
    private static Class<?> findOptionsCtorType(Class<?> implClass) {
        try {
            for (java.lang.reflect.Constructor<?> c : implClass.getDeclaredConstructors()) {
                Class<?>[] ps = c.getParameterTypes();
                if (ps.length == 1 && ps[0].getName().startsWith("org.bytedeco.pytorch.nn.options.")) {
                    return ps[0];
                }
            }
        } catch (Throwable ignored) {}
        return null;
    }

    /** Options 类的「最简」构造参数个数（0 表示有无参构造）。 */
    private static int optionsArity(Class<?> optClass) {
        if (optClass == null) return 0;
        try {
            for (java.lang.reflect.Constructor<?> c : optClass.getDeclaredConstructors()) {
                Class<?>[] ps = c.getParameterTypes();
                if (ps.length == 1 && ps[0] == org.bytedeco.javacpp.Pointer.class) continue;
                return ps.length;
            }
        } catch (Throwable ignored) {}
        return 0;
    }

    private static Class<?> load(String name) {
        try {
            return Class.forName(name);
        } catch (Throwable t) {
            return null;
        }
    }

    // ==================================================================
    // 回落表
    // ==================================================================

    /**
     * 扫描不可用时的回落表（覆盖绝大多数常用层）。
     *
     * <p>只在极端环境（classpath 被裁剪 / 反射被禁）才会用到。</p>
     */
    private static Map<String, Entry> fallback() {
        Map<String, Entry> out = new TreeMap<>();
        String[][] table = {
            // token, Impl, Options
            {"LINEAR", "Linear", "Linear"},
            {"BILINEAR", "Bilinear", "Bilinear"},
            {"EMBEDDING", "Embedding", "Embedding"},
            {"EMBEDDING_BAG", "EmbeddingBag", "EmbeddingBag"},
            {"LAYER_NORM", "LayerNorm", "LayerNorm"},
            {"BATCH_NORM_1D", "BatchNorm1d", "BatchNorm"},
            {"BATCH_NORM_2D", "BatchNorm2d", "BatchNorm"},
            {"BATCH_NORM_3D", "BatchNorm3d", "BatchNorm"},
            {"INSTANCE_NORM_1D", "InstanceNorm1d", "InstanceNorm"},
            {"INSTANCE_NORM_2D", "InstanceNorm2d", "InstanceNorm"},
            {"INSTANCE_NORM_3D", "InstanceNorm3d", "InstanceNorm"},
            {"GROUP_NORM", "GroupNorm", "GroupNorm"},
            {"LOCAL_RESPONSE_NORM", "LocalResponseNorm", "LocalResponseNorm"},
            {"CROSS_MAP_LRN_2D", "CrossMapLRN2d", "CrossMapLRN2d"},
            {"CONV_1D", "Conv1d", "Conv1d"},
            {"CONV_2D", "Conv2d", "Conv2d"},
            {"CONV_3D", "Conv3d", "Conv3d"},
            {"CONV_TRANSPOSE_1D", "ConvTranspose1d", "ConvTranspose1d"},
            {"CONV_TRANSPOSE_2D", "ConvTranspose2d", "ConvTranspose2d"},
            {"CONV_TRANSPOSE_3D", "ConvTranspose3d", "ConvTranspose3d"},
            {"RELU", "ReLU", "ReLU"},
            {"RELU6", "ReLU6", "ReLU6"},
            {"LEAKY_RELU", "LeakyReLU", "LeakyReLU"},
            {"RRELU", "RReLU", "RReLU"},
            {"GELU", "GELU", "GELU"},
            {"SILU", "SiLU", "SiLU"},
            {"MISH", "Mish", "Mish"},
            {"ELU", "ELU", "ELU"},
            {"CELU", "CELU", "CELU"},
            {"SELU", "SELU", "SELU"},
            {"TANH", "Tanh", "Tanh"},
            {"HARDTANH", "Hardtanh", "Hardtanh"},
            {"HARDSHRINK", "Hardshrink", "Hardshrink"},
            {"SOFTSHRINK", "Softshrink", "Softshrink"},
            {"TANHSHRINK", "Tanhshrink", "Tanhshrink"},
            {"SIGMOID", "Sigmoid", "Sigmoid"},
            {"LOG_SIGMOID", "LogSigmoid", "LogSigmoid"},
            {"SOFTPLUS", "Softplus", "Softplus"},
            {"SOFTSIGN", "Softsign", "Softsign"},
            {"GLU", "GLU", "GLU"},
            {"LOG_SOFTMAX", "LogSoftmax", "LogSoftmax"},
            {"SOFTMAX", "Softmax", "Softmax"},
            {"SOFTMIN", "Softmin", "Softmin"},
            {"SOFTMAX2D", "Softmax2d", "Softmax2d"},
            {"PRELU", "PReLU", "PReLU"},
            {"THRESHOLD", "Threshold", "Threshold"},
            {"FLATTEN", "Flatten", "Flatten"},
            {"UNFLATTEN", "Unflatten", "Unflatten"},
            {"IDENTITY", "Identity", null},
            {"FOLD", "Fold", "Fold"},
            {"UNFOLD", "Unfold", "Unfold"},
            {"PIXEL_SHUFFLE", "PixelShuffle", "PixelShuffle"},
            {"PIXEL_UNSHUFFLE", "PixelUnshuffle", "PixelUnshuffle"},
            {"UPSAMPLE", "Upsample", "Upsample"},
            {"COSINE_SIMILARITY", "CosineSimilarity", "CosineSimilarity"},
            {"PAIRWISE_DISTANCE", "PairwiseDistance", "PairwiseDistance"},
            {"DROPOUT", "Dropout", "Dropout"},
            {"DROPOUT2D", "Dropout2d", "Dropout"},
            {"DROPOUT3D", "Dropout3d", "Dropout"},
            {"ALPHA_DROPOUT", "AlphaDropout", "AlphaDropout"},
            {"FEATURE_ALPHA_DROPOUT", "FeatureAlphaDropout", "FeatureAlphaDropout"},
            {"MAX_POOL_1D", "MaxPool1d", "MaxPool1d"},
            {"MAX_POOL_2D", "MaxPool2d", "MaxPool2d"},
            {"MAX_POOL_3D", "MaxPool3d", "MaxPool3d"},
            {"AVG_POOL_1D", "AvgPool1d", "AvgPool1d"},
            {"AVG_POOL_2D", "AvgPool2d", "AvgPool2d"},
            {"AVG_POOL_3D", "AvgPool3d", "AvgPool3d"},
            {"ADAPTIVE_MAX_POOL_1D", "AdaptiveMaxPool1d", "AdaptiveMaxPool1d"},
            {"ADAPTIVE_MAX_POOL_2D", "AdaptiveMaxPool2d", "AdaptiveMaxPool2d"},
            {"ADAPTIVE_MAX_POOL_3D", "AdaptiveMaxPool3d", "AdaptiveMaxPool3d"},
            {"ADAPTIVE_AVG_POOL_1D", "AdaptiveAvgPool1d", "AdaptiveAvgPool1d"},
            {"ADAPTIVE_AVG_POOL_2D", "AdaptiveAvgPool2d", "AdaptiveAvgPool2d"},
            {"ADAPTIVE_AVG_POOL_3D", "AdaptiveAvgPool3d", "AdaptiveAvgPool3d"},
            {"LP_POOL_1D", "LPPool1d", "LPPool1d"},
            {"LP_POOL_2D", "LPPool2d", "LPPool2d"},
            {"LP_POOL_3D", "LPPool3d", "LPPool3d"},
            {"FRACTIONAL_MAX_POOL_2D", "FractionalMaxPool2d", "FractionalMaxPool2d"},
            {"FRACTIONAL_MAX_POOL_3D", "FractionalMaxPool3d", "FractionalMaxPool3d"},
            {"MAX_UNPOOL_1D", "MaxUnpool1d", "MaxUnpool1d"},
            {"MAX_UNPOOL_2D", "MaxUnpool2d", "MaxUnpool2d"},
            {"MAX_UNPOOL_3D", "MaxUnpool3d", "MaxUnpool3d"},
            {"ZERO_PAD_1D", "ZeroPad1d", "ZeroPad1d"},
            {"ZERO_PAD_2D", "ZeroPad2d", "ZeroPad2d"},
            {"ZERO_PAD_3D", "ZeroPad3d", "ZeroPad3d"},
            {"CONSTANT_PAD_1D", "ConstantPad1d", "ConstantPad1d"},
            {"CONSTANT_PAD_2D", "ConstantPad2d", "ConstantPad2d"},
            {"CONSTANT_PAD_3D", "ConstantPad3d", "ConstantPad3d"},
            {"REFLECTION_PAD_1D", "ReflectionPad1d", "ReflectionPad1d"},
            {"REFLECTION_PAD_2D", "ReflectionPad2d", "ReflectionPad2d"},
            {"REFLECTION_PAD_3D", "ReflectionPad3d", "ReflectionPad3d"},
            {"REPLICATION_PAD_1D", "ReplicationPad1d", "ReplicationPad1d"},
            {"REPLICATION_PAD_2D", "ReplicationPad2d", "ReplicationPad2d"},
            {"REPLICATION_PAD_3D", "ReplicationPad3d", "ReplicationPad3d"},
            {"RNN", "RNN", "RNN"},
            {"LSTM", "LSTM", "LSTM"},
            {"GRU", "GRU", "GRU"},
            {"RNN_CELL", "RNNCell", "RNNCell"},
            {"LSTM_CELL", "LSTMCell", "LSTMCell"},
            {"GRU_CELL", "GRUCell", "GRUCell"},
            {"MULTIHEAD_ATTENTION", "MultiheadAttention", "MultiheadAttention"},
            {"TRANSFORMER", "Transformer", "Transformer"},
            {"TRANSFORMER_ENCODER", "TransformerEncoder", "TransformerEncoder"},
            {"TRANSFORMER_DECODER", "TransformerDecoder", "TransformerDecoder"},
            {"TRANSFORMER_ENCODER_LAYER", "TransformerEncoderLayer", "TransformerEncoderLayer"},
            {"TRANSFORMER_DECODER_LAYER", "TransformerDecoderLayer", "TransformerDecoderLayer"},
            {"BCELOSS", "BCELoss", "BCELoss"},
            {"BCE_WITH_LOGITS_LOSS", "BCEWithLogitsLoss", "BCEWithLogitsLoss"},
            {"CROSS_ENTROPY_LOSS", "CrossEntropyLoss", "CrossEntropyLoss"},
            {"KLDIV_LOSS", "KLDivLoss", "KLDivLoss"},
            {"L1_LOSS", "L1Loss", "L1Loss"},
            {"MSE_LOSS", "MSELoss", "MSELoss"},
            {"MULTI_LABEL_MARGIN_LOSS", "MultiLabelMarginLoss", "MultiLabelMarginLoss"},
            {"MULTI_LABEL_SOFT_MARGIN_LOSS", "MultiLabelSoftMarginLoss", "MultiLabelSoftMarginLoss"},
            {"MULTI_MARGIN_LOSS", "MultiMarginLoss", "MultiMarginLoss"},
            {"NLL_LOSS", "NLLLoss", "NLLLoss"},
            {"POISSON_NLL_LOSS", "PoissonNLLLoss", "PoissonNLLLoss"},
            {"SMOOTH_L1_LOSS", "SmoothL1Loss", "SmoothL1Loss"},
            {"HUBER_LOSS", "HuberLoss", "HuberLoss"},
            {"MARGIN_RANKING_LOSS", "MarginRankingLoss", "MarginRankingLoss"},
            {"COSINE_EMBEDDING_LOSS", "CosineEmbeddingLoss", "CosineEmbeddingLoss"},
            {"HINGE_EMBEDDING_LOSS", "HingeEmbeddingLoss", "HingeEmbeddingLoss"},
            {"CTC_LOSS", "CTCLoss", "CTCLoss"},
            {"TRIPLET_MARGIN_LOSS", "TripletMarginLoss", "TripletMarginLoss"},
            {"SOFT_MARGIN_LOSS", "SoftMarginLoss", "SoftMarginLoss"},
            {"ADAPTIVE_LOG_SOFTMAX_WITH_LOSS", "AdaptiveLogSoftmaxWithLoss", "AdaptiveLogSoftmaxWithLoss"},
        };
        for (String[] row : table) {
            Class<?> impl = load("org.bytedeco.pytorch.nn.modules." + row[1] + "Impl");
            if (impl == null) continue;
            Class<?> opt = row[2] == null ? null
                    : load("org.bytedeco.pytorch.nn.options." + row[2] + "Options");
            String key = normalize(row[0]);
            out.put(key, new Entry(key, row[0], impl, opt, optionsArity(opt)));
        }
        return out;
    }
}
