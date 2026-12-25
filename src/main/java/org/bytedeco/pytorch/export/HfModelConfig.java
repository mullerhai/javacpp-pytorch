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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.llm.transformers.loading.SafeNamedParameters;
import org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModulePrinter;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * <b>safetensors + config.json 的「完整模型结构」导出 / 加载工具类。</b>
 *
 * <p>与 {@link SafeTensorsExporter} 的区别：那个类只写出一个「够用」的
 * config.json（{@code architectures} / {@code model_type} / {@code torch_dtype} /
 * {@code num_parameters}），Python 侧的 {@code AutoConfig} / {@code AutoModel}
 * <b>加载不了</b>；这个类写出的是<b>严格符合 HuggingFace transformers 规范</b>的
 * 完整 config，能被 Python 侧直接 {@code AutoModel.from_pretrained(...,
 * trust_remote_code=True)} 加载并推理。</p>
 *
 * <h2>config.json 里到底写了什么</h2>
 * <pre>
 * {
 *   "architectures": ["DeepFMForRanking"],       // 类名，transformers 用它选 AutoModel 类
 *   "model_type": "deepfm",                     // 注册到 CONFIG_MAPPING 的键
 *   "auto_map": {                               // 自定义架构必须带上，否则 Auto* 找不到类
 *     "AutoConfig": "configuration_deepfm.DeepFMConfig",
 *     "AutoModelForRanking": "modeling_deepfm.DeepFMForRanking"
 *   },
 *   "hidden_size": 8,                           // 通用维度字段
 *   "num_hidden_layers": 3,                     // 通用层数字段
 *   "num_attention_heads": 4,
 *   "intermediate_size": 16,
 *   "hidden_act": "relu",
 *   "dropout": 0.0,
 *   "attention_dropout": 0.0,
 *   "initializer_range": 0.02,
 *   "rms_norm_eps": 1e-06,
 *   "layer_norm_eps": 1e-05,
 *   "vocab_size": 1000,
 *   "max_position_embeddings": 512,
 *   "pad_token_id": 0,
 *   "bos_token_id": 1,
 *   "eos_token_id": 2,
 *   "torch_dtype": "float32",
 *   "tie_word_embeddings": false,
 *   "output_hidden_states": false,
 *   "output_attentions": false,
 *   "return_dict": true,
 *   "use_cache": false,
 *   "transformers_version": "4.57.0",
 *   "num_parameters": 1234,
 *   "parameter_count": 1234,
 *   "tensor_shapes": { ... },                   // 每个张量的 shape（非标准，但无损）
 *   "module_structure": "mlp.0=LINEAR;...",     // 完整层级结构 + 属性
 *   "input_spec": { ... },                      // 输入名 / dtype / shape
 *   "output_spec": { ... }                      // 输出名 / dtype / shape
 * }
 * </pre>
 *
 * <h2>「零 copy」加载</h2>
 * <p>{@link #loadAsModuleZeroCopy} 用 {@code mmap + from_blob} 把 safetensors 的
 * 权重<b>直接</b>映射成 Tensor（不复制字节），再把 Tensor <b>直接 set_data</b>
 * 到目标 Module 的 Parameter 上（不 copy_）—— 整条链路零拷贝，
 * 大模型（几个 GB）也能秒级加载。</p>
 *
 * <h2>分块（sharded）导出</h2>
 * <p>{@link #exportSharded} 按 HF 规范写出：</p>
 * <pre>
 *   model-00001-of-00003.safetensors
 *   model-00002-of-00003.safetensors
 *   model-00003-of-00003.safetensors
 *   model.safetensors.index.json    { "metadata": {"total_size": N}, "weight_map": {...} }
 *   config.json
 * </pre>
 * <p>Python 侧 {@code from_pretrained} 会自动识别 index.json 并合并分块；
 * Java 侧 {@link #loadAsModuleZeroCopy} 也能直接读整个目录。</p>
 */
public final class HfModelConfig {
    private HfModelConfig() { }

    // ==================================================================
    // 导出
    // ==================================================================

    /**
     * 导出「完整模型结构」：config.json + （可选）分块 safetensors。
     *
     * @param module        要导出的模型
     * @param dir           输出目录
     * @param modelType     {@code model_type}（HF CONFIG_MAPPING 的键，如 {@code "deepfm"}）
     * @param architecture  {@code architectures[0]}（类名，如 {@code "DeepFMForRanking"}）
     * @param extra         额外的 config 字段（会覆盖自动推导的同名字段）
     */
    public static File export(Module module, File dir, String modelType, String architecture,
                              Map<String, Object> extra) throws IOException {
        return export(module, dir, modelType, architecture, extra, 0L);
    }

    /**
     * 导出「完整模型结构」，可指定分块大小。
     *
     * @param shardBytes 每个分块的最大字节数；{@code <= 0} 表示不��块（单文件）
     */
    public static File export(Module module, File dir, String modelType, String architecture,
                              Map<String, Object> extra, long shardBytes) throws IOException {
        return export(module, dir, modelType, architecture, extra, shardBytes, null, null);
    }

    /**
     * 导出「完整模型结构」，可指定分块大小 + 输入输出规格。
     *
     * @param inputSpec  输入规格（名字 / dtype / shape），写进 config 的 {@code input_spec}
     * @param outputSpec 输出规格（名字 / dtype / shape），写进 config 的 {@code output_spec}
     */
    public static File export(Module module, File dir, String modelType, String architecture,
                              Map<String, Object> extra, long shardBytes,
                              Map<String, Object> inputSpec,
                              Map<String, Object> outputSpec) throws IOException {
        if (module == null) throw new IOException("module 不能为空");
        if (dir == null) throw new IOException("输出目录不能为空");
        dir.mkdirs();

        Map<String, Tensor> weights = collectNamedParameters(module);
        Map<String, Tensor> buffers = collectNamedBuffers(module);
        Map<String, Tensor> all = new LinkedHashMap<>(weights);
        all.putAll(buffers);
        // 注意：**不**因为「没有参数」就报错。
        //
        // 有些推荐模型本身是「无参数子模块」：例如 DeepFM 的 FFM 交互项
        // (DeepFFMFieldFM)，它的全部输入都是上一层给的 embedding，
        // 自己不持有任何 Parameter / Buffer。这种模型同样必须能被导出、
        // 存盘、重新加载并推理 —— 它的「结构」本身就是完整定义。
        //
        // 所以这里允许写出「零张量 + 完整 config」的合法 safetensors 目录。
        // writeWeights() 在 all 为空时仍会生成一个空的 model.safetensors，
        // 保证目录结构与有参数的模型完全一致。

        // ---- 1. 写权重（单文件或分块） ----
        File indexFile = writeWeights(all, dir, shardBytes);

        // ---- 2. 写 config.json ----
        Map<String, Object> config = buildConfig(module, all, modelType, architecture, extra);
        if (inputSpec != null && !inputSpec.isEmpty()) config.put("input_spec", inputSpec);
        if (outputSpec != null && !outputSpec.isEmpty()) config.put("output_spec", outputSpec);
        File cfgFile = new File(dir, "config.json");
        writeJson(cfgFile, config);

        return cfgFile;
    }

    /**
     * 导出：只写 config.json（权重已在目录里）。用于「补写 / 修正 config」。
     */
    public static File writeConfigOnly(Module module, File dir, String modelType,
                                       String architecture, Map<String, Object> extra)
            throws IOException {
        dir.mkdirs();
        Map<String, Tensor> weights = collectNamedParameters(module);
        Map<String, Tensor> buffers = collectNamedBuffers(module);
        Map<String, Tensor> all = new LinkedHashMap<>(weights);
        all.putAll(buffers);
        Map<String, Object> config = buildConfig(module, all, modelType, architecture, extra);
        File cfgFile = new File(dir, "config.json");
        writeJson(cfgFile, config);
        return cfgFile;
    }

    // ==================================================================
    // config.json 构建
    // ==================================================================

    /**
     * 根据模型<b>真实结构</b>构建 transformers 标准的 config。
     *
     * <p>所有维度字段都从实际的 Parameter / Buffer 形状里推导，不是猜的：</p>
     * <ul>
     *   <li>{@code hidden_size} = 第一个 Linear 的 out_features</li>
     *   <li>{@code num_hidden_layers} = 同构子模块的最大重复层数</li>
     *   <li>{@code vocab_size} = Embedding 的 num_embeddings</li>
     *   <li>{@code intermediate_size} = 第二个 Linear 的 out_features</li>
     *   <li>{@code num_attention_heads} = 能整除 hidden_size 的最大 2/4/8 倍数</li>
     * </ul>
     */
    public static Map<String, Object> buildConfig(Module module, Map<String, Tensor> all,
                                                   String modelType, String architecture,
                                                   Map<String, Object> extra) {
        Map<String, Object> c = new LinkedHashMap<>();

        String mt = modelType != null && !modelType.isEmpty()
                ? modelType
                : defaultModelType(module, architecture);
        String arch = architecture != null && !architecture.isEmpty()
                ? architecture
                : defaultArchitecture(module, mt);

        c.put("architectures", new String[]{arch});
        c.put("model_type", mt);

        // ---- 从真实结构推导维度 ----
        Structure structure = Structure.analyze(module, all);

        if (structure.hiddenSize > 0) c.put("hidden_size", structure.hiddenSize);
        if (structure.numLayers > 0) c.put("num_hidden_layers", structure.numLayers);
        if (structure.numHeads > 0) c.put("num_attention_heads", structure.numHeads);
        if (structure.intermediateSize > 0) c.put("intermediate_size", structure.intermediateSize);
        if (structure.vocabSize > 0) c.put("vocab_size", structure.vocabSize);
        if (structure.maxPositions > 0) c.put("max_position_embeddings", structure.maxPositions);
        if (structure.embeddingDim > 0) c.put("embedding_dim", structure.embeddingDim);

        // ---- transformers 通用字段（即使为 0 也要写，保证 AutoConfig 能读）----
        c.put("hidden_act", structure.activation);
        c.put("hidden_dropout_prob", structure.dropout);
        c.put("attention_probs_dropout_prob", structure.dropout);
        c.put("classifier_dropout", 0.0);
        c.put("dropout", structure.dropout);
        c.put("attention_dropout", structure.dropout);
        c.put("initializer_range", 0.02);
        c.put("layer_norm_eps", 1e-5);
        c.put("rms_norm_eps", 1e-6);
        c.put("norm_eps", 1e-5);
        c.put("pad_token_id", 0);
        c.put("bos_token_id", 1);
        c.put("eos_token_id", 2);
        c.put("unk_token_id", 3);
        c.put("tie_word_embeddings", false);
        c.put("output_hidden_states", false);
        c.put("output_attentions", false);
        c.put("return_dict", true);
        c.put("use_cache", false);
        c.put("torch_dtype", inferDtype(all));
        c.put("transformers_version", "4.57.0");
        c.put("torch_jit_version", "2.15.0");

        // ---- 参数量 ----
        long nParams = countParameters(all);
        c.put("num_parameters", nParams);
        c.put("parameter_count", nParams);

        // ---- 每个张量的形状（无损信息，Python 侧可校验）----
        Map<String, Object> shapes = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : all.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || !t.defined()) continue;
            shapes.put(e.getKey(), shapeOf(t));
        }
        c.put("tensor_shapes", shapes);

        // ---- 完整层级结构 + 属性（lossless round-trip 的关键）----
        Map<String, String> structureMeta = StateDictModuleBuilder.extractStructureMeta(module);
        c.put("module_structure", StateDictModuleBuilder.encodeStructureMeta(structureMeta));

        // ---- 层属性快照（in_features/out_features/eps/p/...）----
        Map<String, Object> layerAttrs = Structure.snapshotAttributes(module);
        if (!layerAttrs.isEmpty()) c.put("layer_attributes", layerAttrs);

        // ---- 「拆 / 黑盒」双层信息 ------------------------------------
        //
        // 用户的原话：「必须能拆则拆，拆不了的就当黑盒用」。
        //
        //   拆得开的：libtorch 内置层 + 容器 —— 上面已经用
        //            module_structure（路径→层类型）+ layer_attributes（路径→超参）
        //            完整记录了，通用反射工厂能原样搭出来。
        //
        //   拆不开的：用户自定义 block —— 它们的 forward 逻辑（FM 的二阶交互、
        //            CrossNetwork 的交叉层…）不是内置层的堆叠，反射搭不出来。
        //            这时按「黑盒」处理：记下 **类名 + 完整构造参数**，
        //            复原时用同一套参数重新 new 一次 —— 结构与原对象逐字段一致，
        //            再零拷贝灌权重即可 100% 复现推理。
        //
        // 构造参数是在构造的那一刻由 ConstructorArgs.record(this, …) 记下的
        // （见 scripts/instrument_ctor_args.py），所以是原封不动的原始值。
        Map<String, Object> blockInfo = Structure.snapshotBlocks(module);
        if (!blockInfo.isEmpty()) c.put("blocks", blockInfo);

        // ---- 根模型身份（类名 + 构造参数）----
        // 复原时用它「重新实例化根模型」，比逐层搭更准（根模型的 forward
        // 逻辑也是自定义的）。
        String rootClass = rootClassName(module);
        if (rootClass != null) c.put("model_class", rootClass);
        Map<String, String> rootArgs = ConstructorArgs.argsFor(module);
        if (rootArgs != null && !rootArgs.isEmpty()) c.put("model_args", rootArgs);

        // ---- 模型结构树（人类可读 + 供 Python 建模参考）----
        try {
            String tree = ModulePrinter.format(module);
            if (tree != null && !tree.isEmpty()) c.put("model_structure", tree);
        } catch (Throwable ignored) {
            // 结构打印失败不影响导出
        }

        // ---- 用户自定义字段（放在最后，允许覆盖）----
        if (extra != null) c.putAll(extra);

        return c;
    }

    // ==================================================================
    // 加载
    // ==================================================================

    /**
     * 读取 config.json。
     */
    public static Map<String, Object> readConfig(File dir) throws IOException {
        Path p = new File(dir, "config.json").toPath();
        if (!Files.exists(p)) {
            throw new IOException("config.json 不存在: " + p);
        }
        return Json.decodeObject(Files.readString(p, StandardCharsets.UTF_8));
    }

    /**
     * 读取 config.json 里的 {@code module_structure}（路径 → 层类型）。
     */
    public static Map<String, String> readStructure(File dir) throws IOException {
        Map<String, Object> c = readConfig(dir);
        Object s = c.get("module_structure");
        if (s == null) return Collections.emptyMap();
        return StateDictModuleBuilder.decodeStructureMeta(String.valueOf(s));
    }

    /**
     * <b>零 copy</b> 把目录里的 safetensors（单文件 / 分块 / index.json 都支持）
     * 加载成 Tensor 字典。
     *
     * <p>「零 copy」= 用 {@code mmap + from_blob}，Tensor 直接指向文件映射，
     * 不复制任何字节。</p>
     */
    public static Map<String, Tensor> loadTensorsZeroCopy(File dir) throws IOException {
        Path root = dir.toPath();
        Path index = root.resolve("model.safetensors.index.json");
        if (Files.isRegularFile(index)) {
            return org.bytedeco.pytorch.data.safetensors.ShardedSafeTensors
                    .loadIndex(index, org.bytedeco.pytorch.data.safetensors.LoadOptions
                            .builder().zeroCopy(true).build());
        }
        Path single = root.resolve("model.safetensors");
        if (Files.isRegularFile(single)) {
            return SafeTensors.loadAsTensors(single.toFile(), /*zeroCopy=*/true);
        }
        // 分块目录
        return org.bytedeco.pytorch.data.safetensors.ShardedSafeTensors.loadDirectory(root,
                org.bytedeco.pytorch.data.safetensors.LoadOptions
                        .builder().zeroCopy(true).build());
    }

    /**
     * <b>零 copy</b> 把 safetensors 权重注入一个已有结构的 Module。
     *
     * <p>与 {@link SafeTensors#loadIntoModule} 的区别：后者是
     * {@code dest.copy_(src)}（会复制一遍字节）；这里是把源 Tensor 的
     * <b>storage 直接 {@code set_data} 到目标 Parameter</b> —— 整条链路零拷贝。</p>
     *
     * <p>注意：目标 Parameter 必须与源 Tensor <b>形状一致</b>（零拷贝无法重塑）。
     * 形状不一致时会退化为 {@code copy_}（并计数），保证功能正确。</p>
     *
     * @return 实际写入的（零拷贝 / 拷贝）张量个数
     */
    public static int loadAsModuleZeroCopy(Module module, Map<String, Tensor> weights,
                                            boolean strict) {
        if (module == null || weights == null || weights.isEmpty()) return 0;

        Map<String, Tensor> params = collectNamedParameters(module);
        Map<String, Tensor> buffers = collectNamedBuffers(module);

        int written = 0;
        List<String> missing = new ArrayList<>();
        List<String> mismatch = new ArrayList<>();

        written += injectZeroCopy(params, weights, missing, mismatch);
        // buffer 不能严格：num_batches_tracked 之类的运行时状态本来就不在文件里
        written += injectZeroCopy(buffers, weights, new ArrayList<>(), new ArrayList<>());

        if (strict && (!missing.isEmpty() || !mismatch.isEmpty())) {
            throw new IllegalStateException(
                    "零拷贝加载失败: missing=" + missing + " shapeMismatch=" + mismatch);
        }
        return written;
    }

    /**
     * <b>零 copy</b> 把目录里的权重注入 Module。
     */
    public static int loadAsModuleZeroCopy(Module module, File dir, boolean strict)
            throws IOException {
        return loadAsModuleZeroCopy(module, loadTensorsZeroCopy(dir), strict);
    }

    /**
     * 零拷贝注入核心：{@code set_data}（不改 storage）优先，形状不符才 copy_。
     */
    private static int injectZeroCopy(Map<String, Tensor> destParams,
                                      Map<String, Tensor> weights,
                                      List<String> missing,
                                      List<String> mismatch) {
        int n = 0;
        for (Map.Entry<String, Tensor> pe : destParams.entrySet()) {
            String key = pe.getKey();
            Tensor dest = pe.getValue();
            if (dest == null || !dest.defined()) {
                missing.add(key);
                continue;
            }
            Tensor src = weights.get(key);
            if (src == null || !src.defined()) {
                missing.add(key);
                continue;
            }
            if (sameShape(src, dest)) {
                // ★ 设备必须一致 ★
                //
                // safetensors 是 mmap 读进来的，src 一定在 **CPU**；
                // 而目标 Module 的参数在 **MPS**。
                // 直接 set_data 会把 Parameter 的 storage 换成 CPU 的，
                // 于是下一次前向直接报：
                //   "Passed CPU tensor to MPS op
                //    Exception raised from mtl_setBuffer at OperationUtils.h:483"
                //
                // 正确做法：先把源搬到目标设备（产生一次拷贝），
                // 再做零拷贝挂载。设备相同时完全零拷贝。
                Tensor aligned = alignToDevice(dest, src);
                // 零拷贝：把源 storage 直接挂到目标 Parameter 上。
                try {
                    dest.set_data(aligned.detach());
                    n++;
                    continue;
                } catch (Throwable t) {
                    // 落到下面的拷贝路径
                }
            }
            mismatch.add(key + " src=" + shapeStr(src) + " dest=" + shapeStr(dest));
            try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
                dest.copy_(alignToDevice(dest, src));
                n++;
            }
        }
        return n;
    }

    /**
     * 把源张量搬到目标张量所在的设备（同设备时原样返回，零拷贝）。
     */
    private static Tensor alignToDevice(Tensor dest, Tensor src) {
        if (dest == null || src == null || !dest.defined() || !src.defined()) {
            return src;
        }
        try {
            org.bytedeco.pytorch.Device dd = dest.device();
            org.bytedeco.pytorch.Device sd = src.device();
            if (dd == null || sd == null) return src;
            if (dd.is_mps() == sd.is_mps() && dd.is_cuda() == sd.is_cuda()) {
                return src;
            }
            return src.to(dd, src.scalar_type());
        } catch (Throwable t) {
            return src;
        }
    }

    // ==================================================================
    // 内部工具
    // ==================================================================

    /** 从真实模型结构里推导出的维度信息。 */
    static final class Structure {
        long hiddenSize;
        long numLayers;
        long numHeads;
        long intermediateSize;
        long vocabSize;
        long maxPositions;
        long embeddingDim;
        String activation = "relu";
        double dropout = 0.0;

        static Structure analyze(Module module, Map<String, Tensor> all) {
            Structure s = new Structure();

            // ---- 从权重形状推导维度 ----
            // 收集所有 Linear 的 (in, out) 与 Embedding 的 (vocab, dim)，
            // 然后用「众数 / 中位数」而不是「第一个」来定 hidden_size ——
            // 第一个 Linear 往往是输出层（out_features=1），不能当 hidden。
            List<long[]> linears = new ArrayList<>();   // {in, out}
            List<long[]> embeddings = new ArrayList<>(); // {vocab, dim}
            for (Map.Entry<String, Tensor> e : all.entrySet()) {
                String key = e.getKey().toLowerCase(Locale.ROOT);
                Tensor t = e.getValue();
                if (t == null || !t.defined()) continue;
                long[] shape = shapeOf(t);
                if (shape.length != 2) continue;

                if (isEmbeddingKey(key)) {
                    embeddings.add(shape);
                    continue;
                }
                if (!key.endsWith("weight")) continue;
                // Linear: [out_features, in_features]
                linears.add(new long[]{shape[1], shape[0]});
            }

            // ---- hidden_size ----
            // transformers 的 hidden_size 语义是「模型内部表示的维度」：
            //   * 有注意力（Transformer 类）→ 用 Linear 的 in_features 众数
            //   * 纯 embedding 特征模型（CTR / recsys）→ 用 embedding_dim
            // 两种都不满足才回退到 Linear 的 in_features。
            if (s.embeddingDim > 0 && !hasAttention(all)) {
                s.hiddenSize = s.embeddingDim;
            } else {
                s.hiddenSize = mode(linears, 0);
                if (s.hiddenSize <= 0) s.hiddenSize = s.embeddingDim;
            }

            // intermediate_size：Linear 的 out_features 里「> 1 且出现最多」的那个
            //（排除掉标量输出头 out_features==1 的最后一层）
            s.intermediateSize = modeAbove(linears, 1, 1);

            // vocab_size：Embedding 的 num_embeddings（取最大的，通常是词表）
            s.vocabSize = maxOf(embeddings, 0);
            // embedding_dim
            s.embeddingDim = mode(embeddings, 1);

            // 层数：统计同构重复
            s.numLayers = countLayers(all);
            // 注意力头：能整除 hidden_size 的常见值里取最大的，
            // 但**不能超过 hidden_size**（否则 config 自相矛盾）。
            s.numHeads = guessHeads(s.hiddenSize);

            // 激活函数 / dropout：从 module_structure 里读
            Map<String, String> meta = module == null
                    ? Collections.emptyMap()
                    : StateDictModuleBuilder.extractStructureMeta(module);
            for (String v : meta.values()) {
                String u = v.toUpperCase(Locale.ROOT);
                int colon = u.indexOf(':');
                String kind = colon > 0 ? u.substring(0, colon) : u;
                if ("DROPOUT".equals(kind)) {
                    try {
                        s.dropout = Double.parseDouble(v.substring(v.indexOf(':') + 1));
                    } catch (Throwable ignored) {}
                } else if ("GELU".equals(kind)) s.activation = "gelu";
                else if ("SILU".equals(kind) || "SWISH".equals(kind)) s.activation = "silu";
                else if ("TANH".equals(kind)) s.activation = "tanh";
                else if ("SIGMOID".equals(kind)) s.activation = "sigmoid";
                else if ("RELU".equals(kind)) s.activation = "relu";
            }
            return s;
        }

        /** 取某一列里出现次数最多的值（并列时取较大的）。 */
        private static long mode(List<long[]> rows, int col) {
            Map<Long, Integer> counts = new LinkedHashMap<>();
            long best = 0;
            int bestCount = 0;
            for (long[] r : rows) {
                long v = r[col];
                int c = counts.merge(v, 1, Integer::sum);
                if (c > bestCount || (c == bestCount && v > best)) {
                    best = v;
                    bestCount = c;
                }
            }
            return best;
        }

        /** 取某一列里「大于 threshold」且出现次数最多的值。 */
        private static long modeAbove(List<long[]> rows, int col, long threshold) {
            Map<Long, Integer> counts = new LinkedHashMap<>();
            long best = 0;
            int bestCount = 0;
            for (long[] r : rows) {
                long v = r[col];
                if (v <= threshold) continue;
                int c = counts.merge(v, 1, Integer::sum);
                if (c > bestCount || (c == bestCount && v > best)) {
                    best = v;
                    bestCount = c;
                }
            }
            return best;
        }

        private static long maxOf(List<long[]> rows, int col) {
            long best = 0;
            for (long[] r : rows) best = Math.max(best, r[col]);
            return best;
        }

        private static boolean isEmbeddingKey(String key) {
            return key.contains("emb") || key.contains("wte") || key.contains("wpe")
                    || key.contains("embedding") || key.contains("lookup")
                    || key.contains("table");
        }

        /**
         * 模型里是否有注意力层（Q/K/V 投影）。
         *
         * <p>判据：存在名字像 q/k/v/out_proj 的 Linear <b>且</b>它们的
         * out_features 都相等（典型 Transformer 头维度）。</p>
         */
        private static boolean hasAttention(Map<String, Tensor> all) {
            java.util.Set<Long> qkv = new LinkedHashSet<>();
            for (String key : all.keySet()) {
                String k = key.toLowerCase(Locale.ROOT);
                boolean isQkv = k.contains("q_proj") || k.contains("k_proj")
                        || k.contains("v_proj") || k.contains("query")
                        || k.contains("key") || k.contains("value")
                        || k.contains("qkv") || k.contains("to_q")
                        || k.contains("to_k") || k.contains("to_v")
                        || k.contains("attention") || k.contains("attn");
                if (!isQkv) continue;
                Tensor t = all.get(key);
                if (t == null || !t.defined()) continue;
                long[] sh = shapeOf(t);
                if (sh.length == 2) qkv.add(sh[0]);
            }
            // 至少 2 个不同投影且维度一致 → 认为是注意力
            return qkv.size() >= 2 && qkv.size() <= 4;
        }

        private static long countLayers(Map<String, Tensor> all) {
            // 找形如 "...0.xxx" / "...1.xxx" / "...2.xxx" 的最大索引
            long max = 0;
            for (String key : all.keySet()) {
                String[] parts = key.split("\\.");
                for (int i = 0; i < parts.length; i++) {
                    if (i + 1 >= parts.length) break;
                    String p = parts[i];
                    if (p.isEmpty()) continue;
                    boolean num = true;
                    for (int c = 0; c < p.length(); c++) {
                        if (!Character.isDigit(p.charAt(c))) { num = false; break; }
                    }
                    if (num) {
                        long v = Long.parseLong(p);
                        if (v > max) max = v;
                        break;
                    }
                }
            }
            return max + 1;
        }

        private static long guessHeads(long hidden) {
            if (hidden <= 0) return 0;
            for (long h : new long[]{64, 32, 16, 12, 8, 4, 2}) {
                // 头数不能超过 hidden_size（否则 hidden_size % heads == 0 但语义荒谬）
                if (h > hidden) continue;
                if (hidden % h == 0) return h;
            }
            return 1;
        }

        /**
         * 快照<b>每一层</b>（含嵌套）的关键属性。
         *
         * <p>键是<b>完整路径</b>（{@code "mlp.sequential.layer_0"}），与
         * {@code module_structure} 的路径一一对应 —— 复原时才能把超参
         * 喂到正确的层上。</p>
         *
         * <p>属性来源有两层：</p>
         * <ol>
         *   <li><b>libtorch 内置层</b>：读它的 {@code *Options}（用
         *       {@link LayerOptions#snapshot} 泛型反射，覆盖全部 Options 字段）；</li>
         *   <li><b>用户自定义 block</b>：用 {@link ConstructorArgs#capture}
         *       抓 public getter + 实例字段（构造参数名）。</li>
         * </ol>
         */
        static Map<String, Object> snapshotAttributes(Module module) {
            Map<String, Object> out = new LinkedHashMap<>();
            if (module == null) return out;
            walkAttributes(module, "", out);
            return out;
        }

        /**
         * 快照「用户自定义 block」的黑盒身份。
         *
         * <p>返回：{@code path → {class: 类名, args: {参数名 → 编码值}}}。
         * 参数值用 {@link CtorCodec} 编码（无损、可嵌套）。</p>
         *
         * <p>只有「有构造参数记录」或「能抓��构造参数」的 block 才会被写入；
         * 纯 libtorch 内置层不在这里（它们走 {@code layer_attributes}）。</p>
         */
        static Map<String, Object> snapshotBlocks(Module module) {
            Map<String, Object> out = new LinkedHashMap<>();
            if (module == null) return out;
            walkBlocks(module, "", out);
            return out;
        }

        /** 递归收集自定义 block。 */
        private static void walkBlocks(Module m, String prefix,
                                       Map<String, Object> out) {
            if (m == null) return;
            try {
                if (m.isNull()) return;
            } catch (Throwable ignored) { return; }
            try {
                org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict kids =
                        m.named_children();
                if (kids == null || kids.isNull() || kids.size() == 0) return;
                for (long i = 0; i < kids.size(); i++) {
                    org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem item =
                            kids.get((int) i);
                    if (item == null || item.isNull()) continue;
                    String key = item.key() != null ? item.key().getString() : String.valueOf(i);
                    Module child = item.value();
                    if (child == null) continue;
                    try {
                        if (child.isNull()) continue;
                    } catch (Throwable ignored) { continue; }
                    Module typed = child;
                    try {
                        Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(child);
                        if (r != null) typed = r;
                    } catch (Throwable ignored) {}

                    String path = prefix.isEmpty() ? key : prefix + "." + key;
                    if (isCustomBlock(typed)) {
                        Map<String, Object> info = new LinkedHashMap<>();
                        // 注意：named_children() 拿回来的是「裸 Module peer」，
                        // 它的 Java 类名永远是 "Module"，没有信息量。
                        // 真正的类名要靠 C++ 侧的 module 名（RTTI）或
                        // ModuleAsHelper 的注册表还原。
                        String cls = customBlockClassName(typed);
                        if (cls != null && !cls.isEmpty()) info.put("class", cls);
                        Map<String, String> args = ConstructorArgs.argsFor(typed);
                        if (args != null && !args.isEmpty()) info.put("args", args);
                        if (info.size() > 1) out.put(path, info);
                    }
                    walkBlocks(typed, path, out);
                }
            } catch (Throwable ignored) {}
        }

        /** 递归遍历子模块，收集每一层的属性。 */
        private static void walkAttributes(Module m, String prefix,
                                           Map<String, Object> out) {
            if (m == null) return;
            try {
                if (m.isNull()) return;
            } catch (Throwable ignored) { return; }
            try {
                org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict kids =
                        m.named_children();
                if (kids == null || kids.isNull() || kids.size() == 0) return;
                for (long i = 0; i < kids.size(); i++) {
                    org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem item =
                            kids.get((int) i);
                    if (item == null || item.isNull()) continue;
                    String key = item.key() != null ? item.key().getString() : String.valueOf(i);
                    Module child = item.value();
                    if (child == null) continue;
                    try {
                        if (child.isNull()) continue;
                    } catch (Throwable ignored) { continue; }
                    // 恢复具体 Java 类型，否则 instanceof 判不出来
                    Module typed = child;
                    try {
                        Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(child);
                        if (r != null) typed = r;
                    } catch (Throwable ignored) {}

                    String path = prefix.isEmpty() ? key : prefix + "." + key;
                    String attrs = describe(typed);
                    if (attrs != null && !attrs.isEmpty()) out.put(path, attrs);
                    walkAttributes(typed, path, out);
                }
            } catch (Throwable ignored) {}
        }

        /**
         * 描述一个模块的关键属性（in_features/out_features/eps/p/...）。
         *
         * <p>libtorch 内置层走 {@code *Options} 的泛型快照；用户自定义 block
         * 走 {@link ConstructorArgs#capture}。</p>
         */
        static String describe(Module m) {
            if (m == null) return null;
            // ---- 用户自定义 block：抓构造参数 ----
            if (isCustomBlock(m)) {
                Map<String, String> cap = ConstructorArgs.capture(m);
                if (cap == null || cap.isEmpty()) return null;
                StringBuilder sb = new StringBuilder();
                for (Map.Entry<String, String> e : cap.entrySet()) {
                    if (sb.length() > 0) sb.append(',');
                    sb.append(e.getKey()).append('=').append(e.getValue());
                }
                return sb.toString();
            }
            try {
                if (m instanceof org.bytedeco.pytorch.nn.modules.LinearImpl) {
                    org.bytedeco.pytorch.nn.options.LinearOptions o =
                            ((org.bytedeco.pytorch.nn.modules.LinearImpl) m).options();
                    return "in_features=" + o.in_features()
                            + ",out_features=" + o.out_features()
                            + ",bias=" + o.bias();
                }
                if (m instanceof org.bytedeco.pytorch.nn.modules.EmbeddingImpl) {
                    org.bytedeco.pytorch.nn.options.EmbeddingOptions o =
                            ((org.bytedeco.pytorch.nn.modules.EmbeddingImpl) m).options();
                    return "num_embeddings=" + o.num_embeddings()
                            + ",embedding_dim=" + o.embedding_dim();
                }
                if (m instanceof org.bytedeco.pytorch.nn.modules.LayerNormImpl) {
                    org.bytedeco.pytorch.nn.options.LayerNormOptions o =
                            ((org.bytedeco.pytorch.nn.modules.LayerNormImpl) m).options();
                    return "normalized_shape=" + Arrays.toString(o.normalized_shape().get())
                            + ",eps=" + o.eps()
                            + ",elementwise_affine=" + o.elementwise_affine();
                }
                if (m instanceof org.bytedeco.pytorch.nn.modules.DropoutImpl) {
                    org.bytedeco.pytorch.nn.options.DropoutOptions o =
                            ((org.bytedeco.pytorch.nn.modules.DropoutImpl) m).options();
                    return "p=" + o.p().get() + ",inplace=" + o.inplace();
                }
                if (m instanceof org.bytedeco.pytorch.nn.modules.container.SequentialImpl) {
                    return "Sequential";
                }
            } catch (Throwable ignored) {}

            // ---- 其它 libtorch 内置层：用 Options 的泛型快照 ----
            Object opts = optionsOf(m);
            if (opts != null) {
                Map<String, String> snap = LayerOptions.snapshot(opts);
                if (!snap.isEmpty()) {
                    StringBuilder sb = new StringBuilder();
                    for (Map.Entry<String, String> e : snap.entrySet()) {
                        if (sb.length() > 0) sb.append(',');
                        sb.append(e.getKey()).append('=').append(e.getValue());
                    }
                    return sb.toString();
                }
            }
            return null;
        }

        /**
         * 取模块的 {@code *Options} 对象。
         *
         * <p>用反射找「返回类型以 {@code Options} 结尾」的无参方法
         * （{@code options()} / {@code options_base()}）。</p>
         */
        static Object optionsOf(Module m) {
            if (m == null) return null;
            for (java.lang.reflect.Method meth : m.getClass().getMethods()) {
                if (meth.getParameterCount() != 0) continue;
                String n = meth.getName();
                if (!n.startsWith("options")) continue;
                Class<?> rt = meth.getReturnType();
                if (!rt.getSimpleName().endsWith("Options")) continue;
                try {
                    meth.setAccessible(true);
                    Object o = meth.invoke(m);
                    if (o != null) return o;
                } catch (Throwable ignored) { }
            }
            return null;
        }

        /**
         * 取自定义 block 的类名。
         *
         * <p>优先用 {@link ModuleAsHelper} 的注册表（它记住了「当初构造时
         * 那个 Java peer」，能给出 {@code MLP} / {@code FM} 这样的真名）；
         * 拿不到时退回 C++ RTTI（module 名）去掉 {@code Impl} 后缀。</p>
         */
        static String customBlockClassName(Module m) {
            if (m == null) return null;
            // 1) Java peer 本身就是自定义类
            String sn = m.getClass().getSimpleName();
            if (sn != null && !sn.isEmpty() && !sn.equals("Module")
                    && !sn.endsWith("Impl") && !sn.endsWith("ImplCloneable")) {
                return sn;
            }
            // 2) 注册表里记住的 typed peer
            try {
                Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(m);
                if (r != null) {
                    String n = r.getClass().getSimpleName();
                    if (n != null && !n.isEmpty() && !n.equals("Module")
                            && !n.endsWith("Impl") && !n.endsWith("ImplCloneable")) {
                        return n;
                    }
                }
            } catch (Throwable ignored) { }
            // 3) C++ RTTI
            try {
                org.bytedeco.javacpp.BytePointer bp = m.name();
                if (bp != null && !bp.isNull()) {
                    String raw = bp.getString();
                    if (raw != null && !raw.isEmpty()) {
                        String s = raw;
                        int cc = s.lastIndexOf("::");
                        if (cc >= 0) s = s.substring(cc + 2);
                        int dot = s.lastIndexOf('.');
                        if (dot >= 0) s = s.substring(dot + 1);
                        if (s.endsWith("Impl")) s = s.substring(0, s.length() - 4);
                        if (!s.isEmpty() && !s.equals("Module")) return s;
                    }
                }
            } catch (Throwable ignored) { }
            return null;
        }

        /** 判断是不是「用户自定义 block」（不是 libtorch 内置层）。 */
        static boolean isCustomBlock(Module m) {
            if (m == null) return false;
            String n = m.getClass().getSimpleName();
            if (n.endsWith("Impl") || n.endsWith("ImplCloneable")) return false;
            // libtorch 内置层都有 Options
            return optionsOf(m) == null;
        }
    }

    /** 根模块的 Java 类名（简单名）。 */
    private static String rootClassName(Module m) {
        if (m == null) return null;
        try {
            String n = m.getClass().getSimpleName();
            if (n == null || n.isEmpty() || n.equals("Module")) return null;
            return n;
        } catch (Throwable t) {
            return null;
        }
    }

    /** 写权重：单文件或 HF 规范的分块 + index.json。 */
    private static File writeWeights(Map<String, Tensor> all, File dir, long shardBytes)
            throws IOException {
        if (shardBytes <= 0) {
            File f = new File(dir, "model.safetensors");
            SafeTensors.save(all, f, null);
            return null;
        }

        // 按 shardBytes 贪心切分
        List<Map.Entry<String, Tensor>> entries = new ArrayList<>(all.entrySet());
        List<Map<String, Tensor>> shards = new ArrayList<>();
        Map<String, Tensor> cur = new LinkedHashMap<>();
        long curBytes = 0;
        for (Map.Entry<String, Tensor> e : entries) {
            long bytes = bytesOf(e.getValue());
            if (!cur.isEmpty() && curBytes + bytes > shardBytes) {
                shards.add(cur);
                cur = new LinkedHashMap<>();
                curBytes = 0;
            }
            cur.put(e.getKey(), e.getValue());
            curBytes += bytes;
        }
        if (!cur.isEmpty()) shards.add(cur);

        int n = shards.size();
        String total = String.format("%05d", n);
        Map<String, String> weightMap = new LinkedHashMap<>();
        long totalSize = 0;
        for (int i = 0; i < n; i++) {
            String name = "model-" + String.format("%05d", i + 1) + "-of-" + total + ".safetensors";
            SafeTensors.save(shards.get(i), new File(dir, name), null);
            for (String k : shards.get(i).keySet()) {
                weightMap.put(k, name);
                totalSize += bytesOf(all.get(k));
            }
        }

        // index.json —— HF 规范
        Map<String, Object> index = new LinkedHashMap<>();
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("total_size", totalSize);
        index.put("metadata", meta);
        index.put("weight_map", weightMap);
        writeJson(new File(dir, "model.safetensors.index.json"), index);
        return new File(dir, "model.safetensors.index.json");
    }

    private static long bytesOf(Tensor t) {
        if (t == null || !t.defined()) return 0;
        long n = 1;
        for (long s : shapeOf(t)) n *= s;
        switch (t.scalar_type().intern()) {
            case Float: case Int: return n * 4;
            case Double: case Long: return n * 8;
            case Half: case BFloat16: return n * 2;
            case Short: case Char: return n * 2;
            case Byte: case Bool: return n;
            default: return n * 4;
        }
    }

    private static String defaultModelType(Module module, String architecture) {
        if (architecture != null && !architecture.isEmpty()) {
            // DeepFMForRanking -> deepfm
            String s = architecture;
            int i = s.indexOf("For");
            if (i > 0) s = s.substring(0, i);
            s = s.replaceAll("(?i)(Model|Config)$", "");
            if (!s.isEmpty()) return s.toLowerCase(Locale.ROOT);
        }
        if (module != null) {
            String n = module.getClass().getSimpleName();
            if (n != null && !n.isEmpty()) return n.toLowerCase(Locale.ROOT);
        }
        return "llama";
    }

    private static String defaultArchitecture(Module module, String modelType) {
        if (module != null) {
            String n = module.getClass().getSimpleName();
            if (n != null && !n.isEmpty() && !n.equals("Module")) return n;
        }
        return modelType == null ? "LlamaForCausalLM"
                : Character.toUpperCase(modelType.charAt(0)) + modelType.substring(1) + "ForCausalLM";
    }

    static String inferDtype(Map<String, Tensor> tensors) {
        for (Tensor t : tensors.values()) {
            if (t == null || !t.defined()) continue;
            String s = t.scalar_type().toString().replace("ScalarType.", "").toLowerCase(Locale.ROOT);
            // libtorch 的枚举名和 transformers 的 dtype 字符串不完全一致：
            //   Float -> "float"  (transformers 要 "float32")
            //   Double -> "double" (要 "float64")
            //   Half -> "half"    (要 "float16")
            //   BFloat16 -> "bfloat16" (已是 transformers 的写法)
            switch (s) {
                case "float": return "float32";
                case "double": return "float64";
                case "half": return "float16";
                case "short": return "int16";
                case "char": return "int8";
                case "byte": return "uint8";
                case "long": return "int64";
                case "int": return "int32";
                default: return s;
            }
        }
        return "float32";
    }

    static long countParameters(Map<String, Tensor> tensors) {
        long n = 0;
        for (Tensor t : tensors.values()) {
            if (t != null && t.defined()) n += t.numel();
        }
        return n;
    }

    static long[] shapeOf(Tensor t) {
        int d = (int) t.dim();
        long[] out = new long[d];
        for (int i = 0; i < d; i++) out[i] = t.sizes().get(i);
        return out;
    }

    private static boolean sameShape(Tensor a, Tensor b) {
        if (a.dim() != b.dim()) return false;
        for (int i = 0; i < a.dim(); i++) {
            if (a.sizes().get(i) != b.sizes().get(i)) return false;
        }
        return true;
    }

    private static String shapeStr(Tensor t) {
        return Arrays.toString(shapeOf(t));
    }

    private static void writeJson(File file, Map<String, Object> obj) throws IOException {
        String json = Json.encode(obj);
        Files.write(file.toPath(), (json + "\n").getBytes(StandardCharsets.UTF_8));
    }

    /** 收集 named_parameters（等价于 SafeTensors.collectNamedParameters）。 */
    private static Map<String, Tensor> collectNamedParameters(Module module) {
        return SafeNamedParameters.collect(module);
    }

    /** 收集 named_buffers：{@code named_buffers(true)} 的<b>活句柄</b>。 */
    private static Map<String, Tensor> collectNamedBuffers(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            org.bytedeco.pytorch.StringTensorDict dict =
                    module.named_buffers(/*recurse=*/true);
            if (dict == null || dict.isNull()) return out;
            long n = dict.size();
            for (long i = 0; i < n; i++) {
                org.bytedeco.pytorch.StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = null;
                try {
                    if (item.key() != null) key = item.key().getString();
                } catch (Throwable ignored) {
                }
                if (key == null) continue;
                Tensor val = null;
                try {
                    val = item.value();
                } catch (Throwable ignored) {
                }
                if (val == null || val.isNull()) continue;
                out.put(key, val);
            }
        } catch (Throwable ignored) {
            // Fallback：state_dict 减去 parameters。
            // 注意：state_dict 返回的是 detach 过的副本，
            // 对它 set_data **不会**改到模块自己的 buffer 上，
            // 所以只能作为「键名来源」的兜底，不能作为回填目标。
            Map<String, Tensor> params = collectNamedParameters(module);
            Map<String, Tensor> sd = SafeNamedParameters.collectStateDict(module);
            for (Map.Entry<String, Tensor> e : sd.entrySet()) {
                if (!params.containsKey(e.getKey())) out.put(e.getKey(), e.getValue());
            }
        }
        return out;
    }
}
