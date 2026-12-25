/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or as provided by the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.enterprise.EnterpriseModelFormat.Format;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.generation.Generator;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * <b>企业级统一模型句柄</b> —— 一个入口覆盖 <b>6+ 种模型格式</b>，
 * 并把「加载 / 设备 / 推理 / 分词 / 量化」全部打通。
 *
 * <p>支持的格式（由 {@link EnterpriseModelFormat} 内容嗅探决定）：</p>
 * <table border="1">
 *   <caption>格式矩阵</caption>
 *   <tr><th>格式</th><th>承载</th><th>推理方式</th></tr>
 *   <tr><td>SAFETENSORS</td><td>eager {@link Module}</td><td>{@link Module#forward}</td></tr>
 *   <tr><td>PICKLE（原生 .pt/.pth）</td><td>eager {@link Module}</td><td>{@link Module#forward}</td></tr>
 *   <tr><td>GGUF</td><td>eager 或 TorchScript</td><td>{@link Module#forward} / {@link JitModule#forward}</td></tr>
 *   <tr><td>TORCHSCRIPT</td><td>{@link JitModule}</td><td>{@link JitModule#forward}</td></tr>
 *   <tr><td>AOT（.ptm）</td><td>{@link JitModule}</td><td>{@link JitModule#forward}</td></tr>
 *   <tr><td>ONNX</td><td>{@link ONNXSession}</td><td>{@link ONNXSession#run}</td></tr>
 * </table>
 *
 * <p><b>设备策略</b>：加载完成后模型一定在 {@link EnterpriseDevice} 解析出的
 * 目标设备上（CUDA &gt; MPS &gt; CPU），而不是像老代码那样默认留在 CPU。</p>
 *
 * <pre>{@code
 * EnterprisePipeline p = EnterprisePipeline.create();          // auto device
 * EnterpriseModel m = p.load(Path.of("/models/qwen2-7b"));
 * String reply = m.chat(List.of(Map.of("role","user","content","你好")));
 * System.out.println(m.device());   // cuda:0 / mps / cpu
 * }</pre>
 */
public final class EnterpriseModel implements AutoCloseable {

    private final Format format;
    private final Path path;
    private final EnterpriseDevice device;

    private final Module module;
    private final JitModule jitModule;
    private final ONNXSession onnxSession;

    private final FastTokenizer tokenizer;
    private final PretrainedConfig config;
    private final GenerationConfig generationConfig;
    private final ChatTemplate chatTemplate;
    private final WeightLoader.LoadReport loadReport;
    private final Map<String, Object> metadata;

    private volatile boolean closed;

    EnterpriseModel(Format format,
                    Path path,
                    EnterpriseDevice device,
                    Module module,
                    JitModule jitModule,
                    ONNXSession onnxSession,
                    FastTokenizer tokenizer,
                    PretrainedConfig config,
                    GenerationConfig generationConfig,
                    ChatTemplate chatTemplate,
                    WeightLoader.LoadReport loadReport,
                    Map<String, Object> metadata) {
        this.format = Objects.requireNonNull(format, "format");
        this.path = path;
        this.device = Objects.requireNonNull(device, "device");
        this.module = module;
        this.jitModule = jitModule;
        this.onnxSession = onnxSession;
        this.tokenizer = tokenizer;
        this.config = config;
        this.generationConfig = generationConfig == null ? GenerationConfig.greedy() : generationConfig;
        this.chatTemplate = chatTemplate == null ? ChatTemplate.qwen() : chatTemplate;
        this.loadReport = loadReport;
        this.metadata = metadata == null
                ? Collections.emptyMap()
                : Collections.unmodifiableMap(new LinkedHashMap<>(metadata));
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    /** 判定出的模型格式。 */
    public Format format() { return format; }

    /** 模型路径（HF 场景为快照目录）。 */
    public Path path() { return path; }

    /** 设备（{@link EnterpriseDevice}）。 */
    public EnterpriseDevice device() { return device; }

    /** 设备名（"cuda:0" / "mps" / "cpu"）。 */
    public String deviceName() { return device.name(); }

    /** eager 模块（仅 safetensors / pickle / 部分 gguf）。 */
    public Module module() { return module; }

    /** TorchScript / AOT 模块（可能为 null）。 */
    public JitModule jitModule() { return jitModule; }

    /** ONNX 会话（可能为 null）。 */
    public ONNXSession onnxSession() { return onnxSession; }

    /** 分词器（可能为 null —— 例如纯权重容器没有 tokenizer 文件）。 */
    public FastTokenizer tokenizer() { return tokenizer; }

    /** 模型配置（可能为 null）。 */
    public PretrainedConfig config() { return config; }

    /** 默认生成配置。 */
    public GenerationConfig generationConfig() { return generationConfig; }

    /** 对话模板。 */
    public ChatTemplate chatTemplate() { return chatTemplate; }

    /** 权重绑定报告（可能为 null）。 */
    public WeightLoader.LoadReport loadReport() { return loadReport; }

    /** 附加元数据。 */
    public Map<String, Object> metadata() { return metadata; }

    /** 是否可做自回归文本生成（有分词器 + 可执行模型）。 */
    public boolean supportsGeneration() {
        return tokenizer != null && (module != null || jitModule != null);
    }

    /** 是否是量化模型。 */
    public boolean isQuantized() {
        Object q = metadata.get("quantized");
        return Boolean.TRUE.equals(q);
    }

    // ------------------------------------------------------------------
    // 推理
    // ------------------------------------------------------------------

    /**
     * 贪心 / 采样生成（文本入口）。
     *
     * @param prompt       原始提示词
     * @param maxNewTokens 生成 token 上限
     */
    public String generate(String prompt, int maxNewTokens) {
        return generate(prompt, generationConfig.toBuilder().maxNewTokens(maxNewTokens).build());
    }

    /**
     * 生成（完整 {@link GenerationConfig}）。
     */
    public String generate(String prompt, GenerationConfig gen) {
        Objects.requireNonNull(prompt, "prompt");
        if (tokenizer == null) {
            throw new IllegalStateException("该模型没有分词器（缺少 tokenizer.json / vocab.json），无法做文本生成");
        }
        GenerationConfig g = mergeGen(gen);
        int[] promptIds = tokenizer.encode(prompt, true).ids();
        int[] out = generateIds(promptIds, g);
        int promptLen = promptIds.length;
        if (out.length > promptLen) {
            int[] neu = new int[out.length - promptLen];
            System.arraycopy(out, promptLen, neu, 0, neu.length);
            return tokenizer.decode(neu, true);
        }
        return tokenizer.decode(out, true);
    }

    /**
     * 生成 token id（不做解码）。
     */
    public int[] generateIds(int[] promptIds, GenerationConfig gen) {
        Objects.requireNonNull(promptIds, "promptIds");
        GenerationConfig g = mergeGen(gen);
        int maxContext = config != null ? config.maxPositionEmbeddings() : 2048;
        if (module != null) {
            return Generator.generate(module, promptIds, g, maxContext);
        }
        if (jitModule != null) {
            return generateJit(promptIds, g, maxContext);
        }
        throw new UnsupportedOperationException(
                "格式 " + format + " 不支持自回归生成（ONNX 需要走 session.run + 外部采样循环）");
    }

    /** 对话入口（先套 chat template）。 */
    public String chat(List<Map<String, String>> messages) {
        return chat(messages, generationConfig);
    }

    /** 对话入口（完整生成配置）。 */
    public String chat(List<Map<String, String>> messages, GenerationConfig gen) {
        Objects.requireNonNull(messages, "messages");
        String prompt = chatTemplate.apply(messages, /*addGenerationPrompt=*/true);
        GenerationConfig g = mergeGen(gen);
        int[] promptIds = tokenizer.encode(prompt, false).ids();
        int[] out = generateIds(promptIds, g);
        int promptLen = promptIds.length;
        if (out.length > promptLen) {
            int[] neu = new int[out.length - promptLen];
            System.arraycopy(out, promptLen, neu, 0, neu.length);
            return tokenizer.decode(neu, true);
        }
        return tokenizer.decode(out, true);
    }

    /** 单次前向（任意格式的「裸」推理入口）。 */
    public Tensor forward(Tensor input) {
        if (module != null) return module.forward(input);
        if (jitModule != null) {
            IValueVector ivs = new IValueVector();
            try {
                ivs.push_back(new IValue(input));
                IValue out = jitModule.forward(ivs);
                if (out.isTensor()) return out.toTensor();
                if (out.isTuple()) {
                    org.bytedeco.pytorch.c10.Tuple tuple = out.toTuple();
                    org.bytedeco.pytorch.IValueVector items = tuple.elements().asIValueVector();
                    try {
                        for (int i = 0; i < items.size(); i++) {
                            IValue v = items.get(i);
                            if (v.isTensor()) return v.toTensor();
                        }
                    } finally {
                        items.close();
                    }
                }
                throw new IllegalStateException("TorchScript forward 返回值不是张量");
            } finally {
                ivs.close();
            }
        }
        if (onnxSession != null) {
            try {
                return onnxSession.run(input);
            } catch (Exception e) {
                throw new RuntimeException("ONNX 推理失败: " + e.getMessage(), e);
            }
        }
        throw new IllegalStateException("模型没有可执行载体");
    }

    // ------------------------------------------------------------------
    // 内部
    // ------------------------------------------------------------------

    private GenerationConfig mergeGen(GenerationConfig gen) {
        GenerationConfig g = gen == null ? generationConfig : gen;
        if (config != null && (g.eosTokenIds == null || g.eosTokenIds.isEmpty())
                && config.eosTokenId() > 0) {
            g = g.toBuilder().eosTokenId(config.eosTokenId()).build();
        }
        if (g.maxNewTokens <= 0) {
            g = g.toBuilder().maxNewTokens(16).build();
        }
        return g;
    }

    /** TorchScript 自回归生成（贪心 / top-k 采样）。 */
    private int[] generateJit(int[] promptIds, GenerationConfig gen, int maxContext) {
        List<Integer> seq = new ArrayList<>(promptIds.length + gen.maxNewTokens);
        for (int id : promptIds) seq.add(id);
        boolean wasTraining = jitModule.is_training();
        jitModule.eval();
        try {
            for (int step = 0; step < gen.maxNewTokens; step++) {
                int start = Math.max(0, seq.size() - maxContext);
                long[] cur = new long[seq.size() - start];
                for (int i = 0; i < cur.length; i++) cur[i] = seq.get(start + i);
                Tensor ids = org.bytedeco.pytorch.global.torch.tensor(cur).unsqueeze(0);
                Tensor logits = forward(ids);
                Tensor last = logits
                        .slice(1, new LongOptional(logits.size(1) - 1), new LongOptional(logits.size(1)), 1)
                        .squeeze(0).squeeze(0);
                if (gen.temperature > 0 && Math.abs(gen.temperature - 1.0) > 1e-6) {
                    last = last.div(new Scalar(gen.temperature));
                }
                int next;
                if (gen.doSample && gen.temperature > 0 && gen.topK > 0) {
                    last = topKFilter(last, gen.topK);
                    Tensor probs = org.bytedeco.pytorch.global.torch.softmax(last, 0L);
                    next = (int) org.bytedeco.pytorch.global.torch.multinomial(probs, 1L).item_long();
                } else {
                    next = (int) org.bytedeco.pytorch.global.torch.argmax(last).item_long();
                }
                seq.add(next);
                if (gen.eosStop && gen.eosTokenIds != null && gen.eosTokenIds.contains(next)) break;
            }
        } finally {
            if (wasTraining) jitModule.train(true);
        }
        int[] out = new int[seq.size()];
        for (int i = 0; i < seq.size(); i++) out[i] = seq.get(i);
        return out;
    }

    private static Tensor topKFilter(Tensor logits, int k) {
        long v = logits.size(0);
        if (k <= 0 || k >= v) return logits;
        var top = org.bytedeco.pytorch.global.torch.topk(logits, k);
        Tensor values = top.get0();
        float threshold = values
                .slice(0, new LongOptional(values.size(0) - 1), new LongOptional(values.size(0)), 1)
                .squeeze()
                .item_float();
        Tensor negInf = org.bytedeco.pytorch.global.torch.full(new long[]{v}, new Scalar(-1e9f));
        Tensor mask = logits.gt(new Scalar(threshold - 1e-6f)).to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        Tensor ones = org.bytedeco.pytorch.global.torch.full(new long[]{v}, new Scalar(1.0f));
        return logits.mul(mask).add(negInf.mul(ones.sub(mask)));
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        try {
            if (tokenizer != null) tokenizer.close();
        } catch (Throwable ignored) {
        }
        try {
            if (onnxSession != null) onnxSession.close();
        } catch (Throwable ignored) {
        }
    }

    @Override
    public String toString() {
        return "EnterpriseModel{format=" + format
                + ", device=" + device.name()
                + ", path=" + path
                + ", hasTokenizer=" + (tokenizer != null)
                + ", hasModule=" + (module != null)
                + ", hasJit=" + (jitModule != null)
                + ", hasOnnx=" + (onnxSession != null)
                + '}';
    }
}
