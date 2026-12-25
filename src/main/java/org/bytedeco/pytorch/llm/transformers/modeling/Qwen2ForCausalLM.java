/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.LoraLinear;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.generation.Generator;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.cross_entropy;
import static org.bytedeco.pytorch.global.torch.silu;

/**
 * Qwen2 causal LM with <b>HuggingFace-identical parameter names</b>:
 * <pre>
 *   model.embed_tokens.weight
 *   model.layers.{i}.self_attn.{q,k,v,o}_proj.weight[.bias]
 *   model.layers.{i}.mlp.{gate,up,down}_proj.weight
 *   model.layers.{i}.{input,post_attention}_layernorm.weight
 *   model.norm.weight
 *   lm_head.weight
 * </pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class Qwen2ForCausalLM extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final PretrainedConfig config;
    private final Qwen2Model model;
    private final LinearImpl lm_head;
    /** LoRA adapters attached via {@link #attachLora(LoraConfig)}. */
    private final LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();

    public Qwen2ForCausalLM(PretrainedConfig config) {
        super("Qwen2ForCausalLM");
        this.config = Objects.requireNonNull(config, "config");
        this.model = register_module("model", new Qwen2Model(config));
        this.lm_head = register_module("lm_head",
                new LinearImpl(new LinearOptions(config.hiddenSize(), config.vocabSize()).bias(false)));
        if (config.tieWordEmbeddings()) {
            try {
                Tensor dest = lm_head.weight();
                Tensor src = model.embed_tokens.weight();
                if (dest.scalar_type().intern() == src.scalar_type().intern()) {
                    dest.set_(src);
                } else {
                    dest.copy_(src);
                }
            } catch (Throwable ignored) {}
        }
    }

    public static Qwen2ForCausalLM fromConfig(PretrainedConfig config) {
        return new Qwen2ForCausalLM(config);
    }

    public PretrainedConfig config() {
        return config;
    }

    public Qwen2Model model() { return model; }
    public LinearImpl lmHead() { return lm_head; }

    /**
     * 取得 lm_head 线性层（供「只算最后一个位置 logits」的优化路径使用）。
     *
     * <p>对外暴露是为了让推理内核能在过 lm_head <b>之前</b>就把 hidden
     * 砍到 1 个位置 —— 否则会物化 {@code [B, T, V]} 的完整 logits
     * （V=151936 时 batch=32/T=128 就是 1.2 GB）。</p>
     */
    public Module lmHeadModule() { return lm_head; }

    @Override
    public Tensor forward(Tensor inputIds) {
        return lm_head.forward(model.forward(inputIds));
    }

    /**
     * Forward from pre-computed token embeddings {@code [B, T, hidden]}.
     *
     * <p>Multimodal path: the caller has already merged vision features into
     * the embedding sequence, so the token-embedding lookup is skipped.
     */
    public Tensor forwardEmbeddings(Tensor embeddings) {
        return forwardEmbeddings(embeddings, null, null);
    }

    /**
     * Forward from pre-computed token embeddings with an explicit RoPE table.
     *
     * <p>Multimodal path: the caller supplies the {@code cos}/{@code sin} tables
     * (either the standard 1-D tables or the mRoPE tables) so that every decoder
     * layer applies the same position encoding.
     *
     * @param embeddings [B, T, hidden]
     * @param cos        cos table, or {@code null} to derive plain RoPE internally
     * @param sin        sin table, or {@code null} to derive plain RoPE internally
     */
    public Tensor forwardEmbeddings(Tensor embeddings, Tensor cos, Tensor sin) {
        return lm_head.forward(model.forwardEmbeddings(embeddings, cos, sin));
    }

    /** Token embedding lookup (exposed for multimodal splicing). */
    public Tensor embed(Tensor inputIds) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        return model.embed_tokens.forward(ids);
    }

    /**
     * 声明本模型使用的 KV cache 几何（K/V 的 head 数）。
     *
     * <p>传 {@code cfg.numKeyValueHeads()} 可启用 MPS 原生 GQA，
     * 消除每层每步的 {@code repeatKv} 物化拷贝（数值逐位相同）。</p>
     *
     * @param heads KV cache 中 K/V 的 head 数
     */
    public void setKvCacheHeads(int heads) {
        for (Qwen2DecoderLayer layer : model.layers) {
            layer.self_attn.setKvCacheHeads(heads);
        }
    }

    /** Re-tie lm_head ← embed_tokens after weight load when dtype mismatch occurs. */
    public boolean retieWordEmbeddings() {
        if (!config.tieWordEmbeddings() || lm_head == null || model == null) return false;
        try {
            Tensor dest = lm_head.weight();
            Tensor src = model.embed_tokens.weight();
            if (dest == null || src == null || !dest.defined() || !src.defined()) return false;
            try { dest.requires_grad_(false); } catch (Throwable ignored) {}
            try { src.requires_grad_(false); } catch (Throwable ignored) {}
            // set_data rebinds the destination's storage to the source's — this
            // keeps the parameter on the *source's* device (e.g. MPS) and
            // avoids copying 300 MB. copy_ would also copy the data, but a
            // CPU→MPS copy_ of the embedding matrix is slow and doubles the
            // peak memory.
            dest.set_data(src);
            return true;
        } catch (Throwable t) {
            try {
                lm_head.weight().copy_(model.embed_tokens.weight());
                System.out.println("[DEBUG] Qwen2ForCausalLM retie used copy_ fallback: " + t.getMessage());
                return true;
            } catch (Throwable t2) {
                System.out.println("[DEBUG] Qwen2ForCausalLM.retieWordEmbeddings failed: " + t2.getMessage());
                return false;
            }
        }
    }

    public int[] generate(int[] promptIds, int maxNewTokens) {
        return generate(promptIds, GenerationConfig.builder().maxNewTokens(maxNewTokens).build());
    }

    /**
     * Generation with an explicit token budget <b>and</b> a config.
     *
     * <p>The explicit budget wins over {@code gen.maxNewTokens}: callers that
     * know how many tokens they are willing to pay for (server-side request
     * deadlines, batch schedulers) must not be overruled by a config that
     * carries a stale default.</p>
     */
    public int[] generate(int[] promptIds, int maxNewTokens, GenerationConfig gen) {
        GenerationConfig g = gen;
        if (g == null) g = GenerationConfig.greedy();
        if (maxNewTokens > 0 && maxNewTokens != g.maxNewTokens) {
            g = g.toBuilder().maxNewTokens(maxNewTokens).build();
        }
        if (g.eosTokenIds.isEmpty()) {
            g = g.toBuilder().eosTokenId(config.eosTokenId()).build();
        }
        return Generator.generate(this, promptIds, g, config.maxPositionEmbeddings());
    }

    public int[] generate(int[] promptIds, GenerationConfig gen) {
        GenerationConfig g = gen;
        if (g == null) g = GenerationConfig.greedy();
        if (g.eosTokenIds.isEmpty()) {
            g = g.toBuilder().eosTokenId(config.eosTokenId()).build();
        }
        return Generator.generate(this, promptIds, g, config.maxPositionEmbeddings());
    }

    
    /**
     * <b>批量分页注意力 forward</b> —— 连续批处理路径（推理服务专用）。
     *
     * <p>与 {@link #forwardCached} 的区别：</p>
     * <ul>
     *   <li>支持批内各序列<b>不同的历史长度</b>（变长 batch）；</li>
     *   <li>RoPE 位置偏移<b>逐行</b>给定（每行起始位置不同）；</li>
     *   <li>整个 batch 只做一次 forward（而非每序列一次）。</li>
     * </ul>
     *
     * <p>注意：本路径<b>不应用 LoRA 适配器</b>（与 {@code forwardCached} 一致）。
     * 使用未合并的 LoRA 时请调用 {@link #forward(Tensor)}。</p>
     *
     * @param inputIds   [B, T] token ids
     * @param rowOffsets 每个序列的起始位置（= 已缓存 token 数），长度 B
     * @param pastKs     [numLayers] 历史 K（batch 内已 gather 对齐），可为 null
     * @param pastVs     [numLayers] 历史 V，可为 null
     * @return logits + 每层新产生的 K/V
     */
    public CachedForwardResult forwardBatched(Tensor inputIds, long[] rowOffsets,
                                              Tensor[] pastKs, Tensor[] pastVs) {
        if (!loraAdapters.isEmpty()) {
            throw new IllegalStateException(
                    "forwardBatched() cannot be used when unmerged LoRA adapters are active. "
                    + "Call LoraLinear.merge() on all adapters before using this path, "
                    + "or use forward(Tensor) instead.");
        }
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long T = ids.size(1);
        for (int b = 0; b < rowOffsets.length; b++) {
            if (rowOffsets[b] + T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + (rowOffsets[b] + T)
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
        }
        Tensor x = model.embed_tokens.forward(ids);
        CachedForwardResult result = model.forwardBatched(x, rowOffsets, pastKs, pastVs);
        Tensor logits = lm_head.forward(result.hidden());
        return new CachedForwardResult(logits, result.newKs, result.newVs);
    }

    /**
     * 批量分页前向，<b>只算最后一个位置的 logits</b>。
     *
     * <p>与 {@link #forwardBatched} 的唯一区别：先在 hidden 上取最后一列，
     * 再过 {@code lm_head}。避免物化 {@code [B, T, V]} 的完整 logits
     * （V=151936 时是几百 MB 到几 GB），这是大 batch 不 OOM 的关键。</p>
     *
     * @return logits [B,1,V] + 每层 new K/V
     */
    public CachedForwardResult forwardBatchedLast(Tensor inputIds, long[] rowOffsets,
                                                  Tensor[] pastKs, Tensor[] pastVs) {
        if (!loraAdapters.isEmpty()) {
            throw new IllegalStateException(
                    "forwardBatchedLast() cannot be used when unmerged LoRA adapters are active.");
        }
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long T = ids.size(1);
        for (int b = 0; b < rowOffsets.length; b++) {
            if (rowOffsets[b] + T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + (rowOffsets[b] + T)
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
        }
        Tensor x = model.embed_tokens.forward(ids);
        CachedForwardResult result = model.forwardBatched(x, rowOffsets, pastKs, pastVs);
        Tensor hidden = result.hidden();
        Tensor lastHidden = hidden.narrow(1, T - 1, 1);
        Tensor logits = lm_head.forward(lastHidden);
        return new CachedForwardResult(logits, result.newKs, result.newVs);
    }
/**
     * Cache-aware causal LM forward for incremental decode serving.
     *
     * @param inputIds       [B,T] token ids
     * @param positionOffset RoPE start position
     * @param pastKs         [numLayers] past K (any layout accepted by {@link ModelingAttention#forwardCached})
     * @param pastVs         [numLayers] past V
     * @return logits + per-layer new K/V
     */
    public CachedForwardResult forwardCached(Tensor inputIds, long positionOffset,
                                              Tensor[] pastKs, Tensor[] pastVs) {
        if (!loraAdapters.isEmpty()) {
            throw new IllegalStateException(
                    "forwardCached() cannot be used when unmerged LoRA adapters are active. "
                    + "Call LoraLinear.merge() on all adapters before using this path, "
                    + "or use forward(Tensor) instead.");
        }
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long T = ids.size(1);
        if (positionOffset + T > config.maxPositionEmbeddings()) {
            throw new IllegalArgumentException("Sequence length " + (positionOffset + T)
                    + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
        }
        Tensor x = model.embed_tokens.forward(ids);
        CachedForwardResult result = model.forwardCached(x, positionOffset, pastKs, pastVs);
        Tensor logits = lm_head.forward(result.hidden());
        return new CachedForwardResult(logits, result.newKs, result.newVs);
    }

    /**
     * Cache-aware forward，<b>只算最后一个位置的 logits</b>。
     *
     * <p><b>为什么重要</b>：{@code lm_head} 把 hidden [B,T,C] 投影成
     * [B,T,V] 的 logits。V = 151936（Qwen2.5），在 bf16 下就是
     * {@code B × T × 151936 × 2} 字节 —— batch=32、T=128 时是 1.2 GB。
     * 而 prefill 阶段我们<b>只需要最后一个位置</b>的 logits。</p>
     *
     * <p>先在 hidden 上取最后一列（视图，零拷贝），再过 lm_head，
     * 显存占用降到 1/T。这是让大 batch 不 OOM 的关键。</p>
     *
     * @param inputIds       [B,T] token ids
     * @param positionOffset RoPE 起始位置
     * @param pastKs        历史 K（可为 null = 首步）
     * @param pastVs        历史 V（可为 null = 首步）
     * @return logits [B,1,V] + 每层 new K/V
     */
    public CachedForwardResult forwardCachedLast(Tensor inputIds, long positionOffset,
                                                 Tensor[] pastKs, Tensor[] pastVs) {
        if (!loraAdapters.isEmpty()) {
            throw new IllegalStateException(
                    "forwardCachedLast() cannot be used when unmerged LoRA adapters are active.");
        }
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long T = ids.size(1);
        if (positionOffset + T > config.maxPositionEmbeddings()) {
            throw new IllegalArgumentException("Sequence length " + (positionOffset + T)
                    + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
        }
        Tensor x = model.embed_tokens.forward(ids);
        CachedForwardResult result = model.forwardCached(x, positionOffset, pastKs, pastVs);
        Tensor hidden = result.hidden();
        // ★ 只取最后一个位置再过 lm_head —— 避免物化 [B,T,V] 的完整 logits
        Tensor lastHidden = hidden.narrow(1, T - 1, 1);
        Tensor logits = lm_head.forward(lastHidden);
        return new CachedForwardResult(logits, result.newKs, result.newVs);
    }

    // ---- inner model --------------------------------------------------------

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class Qwen2Model extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final EmbeddingImpl embed_tokens;
        public final List<Qwen2DecoderLayer> layers = new ArrayList<>();
        public final RMSNorm norm;
        private final PretrainedConfig config;

        public Qwen2Model(PretrainedConfig config) {
            super("Qwen2Model");
            this.config = config;
            this.embed_tokens = register_module("embed_tokens",
                    new EmbeddingImpl(config.vocabSize(), config.hiddenSize()));
            for (int i = 0; i < config.numHiddenLayers(); i++) {
                layers.add(register_module("layers/" + i, new Qwen2DecoderLayer(config, i)));
            }
            this.norm = register_module("norm", new RMSNorm(config.hiddenSize(), config.rmsNormEps()));
        }

        @Override
        public Tensor forward(Tensor inputIds) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            long T = ids.size(1);
            if (T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + T
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
            Tensor x = embed_tokens.forward(ids);
            for (Qwen2DecoderLayer layer : layers) {
                x = layer.forward(x);
            }
            return norm.forward(x);
        }

        /**
         * Forward from pre-computed token embeddings {@code [B, T, hidden]}.
         *
         * <p>Used by multimodal (VL) models that must splice vision features
         * into the embedding sequence before the decoder stack runs.
         */
        public Tensor forwardEmbeddings(Tensor embeddings) {
            return forwardEmbeddings(embeddings, null, null);
        }

        /**
         * Forward from pre-computed token embeddings with an explicit RoPE table.
         *
         * @param embeddings [B, T, hidden]
         * @param cos        cos table (or {@code null} → plain RoPE)
         * @param sin        sin table (or {@code null} → plain RoPE)
         */
        public Tensor forwardEmbeddings(Tensor embeddings, Tensor cos, Tensor sin) {
            Tensor x = embeddings.dim() == 2 ? embeddings.unsqueeze(0) : embeddings;
            long T = x.size(1);
            if (T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + T
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
            for (Qwen2DecoderLayer layer : layers) {
                x = layer.forwardWithRope(x, cos, sin);
            }
            return norm.forward(x);
        }

        /** Cache-aware model forward. All layers share the same positionOffset. */
        public CachedForwardResult forwardCached(Tensor x, long positionOffset,
                                                  Tensor[] pastKs, Tensor[] pastVs) {
            Tensor[] newKs = new Tensor[config.numHiddenLayers()];
            Tensor[] newVs = new Tensor[config.numHiddenLayers()];
            for (int i = 0; i < layers.size(); i++) {
                Tensor[] out = layers.get(i).forwardCached(x, positionOffset,
                        pastKs != null ? pastKs[i] : null,
                        pastVs != null ? pastVs[i] : null);
                x = out[0];
                newKs[i] = out[1];
                newVs[i] = out[2];
            }
            x = norm.forward(x);
            return new CachedForwardResult(x, newKs, newVs);
        }

        /**
         * <b>mRoPE + KV cache</b> 的模型级前向。
         *
         * <p>多模态推理专用的缓存感知路径：RoPE 用 3 轴位置表（视觉 token
         * 在空间网格上有自己的坐标），同时复用历史 K/V。</p>
         *
         * @param embeddings [B, T, hidden] 已经 splice 好视觉特征的 embedding
         * @param cos        [3, B, T, headDim] mRoPE cos 表
         * @param sin        [3, B, T, headDim] mRoPE sin 表
         * @param pastKs     每层的历史 K，长度 = numHiddenLayers，可为 null
         * @param pastVs     每层的历史 V
         * @return {hidden [B,T,C], newKs[], newVs[]}
         */
        public CachedForwardResult forwardCachedWithMrope(Tensor embeddings, Tensor cos, Tensor sin,
                                                           Tensor[] pastKs, Tensor[] pastVs) {
            return forwardCachedWithMrope(embeddings, cos, sin, pastKs, pastVs, null, null);
        }

        /**
         * <b>mRoPE + KV cache</b> 的模型级前向，支持<b>批内变长历史</b>。
         *
         * <p>连续批处理路径：批内每个请求的历史长度不同，注意力 mask 必须
         * 逐行构建。{@code pastLens[i]} 是第 i 行的历史长度（= 该行已缓存的
         * token 数）；传 {@code null} 表示所有行等长（单序列语义）。</p>
         *
         * @param pastLens 每行的历史长度，可为 null
         * @param rowLens  每行的有效 token 数（右 padding 必须屏蔽），可为 null
         */
        public CachedForwardResult forwardCachedWithMrope(Tensor embeddings, Tensor cos, Tensor sin,
                                                           Tensor[] pastKs, Tensor[] pastVs,
                                                           long[] pastLens, int[] rowLens) {
            Tensor x = embeddings.dim() == 2 ? embeddings.unsqueeze(0) : embeddings;
            Tensor[] newKs = new Tensor[config.numHiddenLayers()];
            Tensor[] newVs = new Tensor[config.numHiddenLayers()];
            for (int i = 0; i < layers.size(); i++) {
                Tensor[] out = layers.get(i).forwardWithMropeCache(x, cos, sin,
                        pastKs != null ? pastKs[i] : null,
                        pastVs != null ? pastVs[i] : null,
                        pastLens, rowLens);
                x = out[0];
                newKs[i] = out[1];
                newVs[i] = out[2];
            }
            x = norm.forward(x);
            return new CachedForwardResult(x, newKs, newVs);
        }

        /**
         * <b>批量分页注意力 forward</b> —— 连续批处理路径。
         *
         * <p>与 {@link #forwardCached} 的区别：支持批内各序列<b>不同的历史长度</b>，
         * RoPE 位置偏移<b>逐行</b>给定，一次调用处理整个 batch。</p>
         *
         * @param x          [B, T, C] 输入 hidden states
         * @param rowOffsets 每个序列的起始位置（= 已缓存 token 数），长度 B
         * @param pastKs     [numLayers] 每个序列的历史 K（batch 内已 gather 对齐），可为 null
         * @param pastVs     [numLayers] 每个序列的历史 V，可为 null
         * @return logits/hidden + 每层新产生的 K/V
         */
        public CachedForwardResult forwardBatched(Tensor x, long[] rowOffsets,
                                                  Tensor[] pastKs, Tensor[] pastVs) {
            Tensor[] newKs = new Tensor[config.numHiddenLayers()];
            Tensor[] newVs = new Tensor[config.numHiddenLayers()];
            for (int i = 0; i < layers.size(); i++) {
                Tensor[] out = layers.get(i).forwardBatched(x, rowOffsets,
                        pastKs != null ? pastKs[i] : null,
                        pastVs != null ? pastVs[i] : null);
                x = out[0];
                newKs[i] = out[1];
                newVs[i] = out[2];
            }
            x = norm.forward(x);
            return new CachedForwardResult(x, newKs, newVs);
        }
    }

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class Qwen2DecoderLayer extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final RMSNorm input_layernorm;
        public final ModelingAttention self_attn;
        public final RMSNorm post_attention_layernorm;
        public final ModelingMlp.SwiGLU mlp;
        private final LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();

        /**
         * Whether the attached adapters contribute to the forward pass.
         *
         * <p>This is the switch that separates the <b>policy</b> from the
         * <b>reference policy</b>. When it is {@code false}, the layer
         * computes the base model — the model the policy started from.
         * The KL-anchored losses (DPO, KTO, ASFT) depend on the two being
         * genuinely different; running the reference <i>with</i> the adapter
         * would make the margin identically zero and the loss constant.</p>
         */
        private volatile boolean adaptersEnabled = true;

        /** Whether the adapters contribute to the forward. */
        public boolean adaptersEnabled() { return adaptersEnabled; }

        /** Enables or disables the adapter contribution. */
        public void setAdaptersEnabled(boolean enabled) {
            this.adaptersEnabled = enabled;
        }

        public Qwen2DecoderLayer(PretrainedConfig cfg, int layerIdx) {
            super("Qwen2DecoderLayer" + layerIdx);
            this.input_layernorm = register_module("input_layernorm",
                    new RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            // Qwen3-VL / Qwen3 use attention_bias=false (no q/k/v bias);
            // Qwen2-VL / Qwen2.5-VL use attention_bias=true.
            int cfgHeadDim = cfg.headDim() > 0 ? cfg.headDim() : (int) (cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads()));
            double eps = cfg.rmsNormEps() > 0 ? cfg.rmsNormEps() : 1e-6;
            this.self_attn = register_module("self_attn",
                    new ModelingAttention(cfg.hiddenSize(), cfg.numAttentionHeads(),
                            cfg.numKeyValueHeads(), cfgHeadDim, cfg.ropeTheta(), true,
                            cfg.attentionBias(), false, eps));
            this.post_attention_layernorm = register_module("post_attention_layernorm",
                    new RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            this.mlp = register_module("mlp",
                    new ModelingMlp.SwiGLU(cfg.hiddenSize(), cfg.intermediateSize()));
        }

        @Override
        public Tensor forward(Tensor x) {
            return forwardWithRope(x, null, null);
        }

        /**
         * Forward with an optional pre-computed RoPE table.
         *
         * @param x   [B, T, C]
         * @param cos cos table (or {@code null} → plain RoPE inside the attention)
         * @param sin sin table (or {@code null} → plain RoPE inside the attention)
         */
        public Tensor forwardWithRope(Tensor x, Tensor cos, Tensor sin) {
            Tensor h = input_layernorm.forward(x);
            long B = h.size(0);
            long T = h.size(1);
            int nHeads = self_attn.nHeads();
            int nKv = self_attn.nKvHeads();
            int hd = self_attn.headDim();
            Tensor q = applyProj(self_attn.q_proj, "q_proj", h).view(B, T, nHeads, hd);
            Tensor k = applyProj(self_attn.k_proj, "k_proj", h).view(B, T, nKv, hd);
            Tensor v = applyProj(self_attn.v_proj, "v_proj", h).view(B, T, nKv, hd);
            Tensor attnInner = (cos != null && cos.defined())
                    ? self_attn.attendFromQKVWithCosSin(q, k, v, cos, sin)
                    : self_attn.attendFromQKV(q, k, v);
            Tensor o = applyProj(self_attn.o_proj, "o_proj", attnInner);
            x = x.add(o);
            Tensor mh = post_attention_layernorm.forward(x);
            Tensor gate = applyProj(mlp.gate_proj, "gate_proj", mh);
            Tensor up   = applyProj(mlp.up_proj,   "up_proj",   mh);
            Tensor down = applyProj(mlp.down_proj, "down_proj", silu(gate).mul(up));
            return x.add(down);
        }

        private Tensor applyProj(LinearImpl base, String targetKey, Tensor input) {
            LoraLinear lora = loraAdapters.get(targetKey);
            // ★ The adapter only contributes when the layer is in "policy"
            //   mode. In "reference" mode the base projection is used, which
            //   is what makes the reference policy the model the policy
            //   started from.
            if (lora != null && adaptersEnabled) {
                return lora.forward(input);
            }
            return base.forward(input);
        }

        /**
         * mRoPE + KV cache 的层前向。
         *
         * @param x      [B, T, C]
         * @param cos    [3, B, T, headDim] mRoPE cos 表
         * @param sin    [3, B, T, headDim] mRoPE sin 表
         * @param pastK  [B, H, P, D] 已缓存（已旋转）的 K，可为 null
         * @param pastV  [B, H, P, D] 已缓存的 V，可为 null
         * @return {output [B,T,C], newK [B,H,T,D], newV [B,H,T,D]}
         */
        public Tensor[] forwardWithMropeCache(Tensor x, Tensor cos, Tensor sin,
                                               Tensor pastK, Tensor pastV) {
            return forwardWithMropeCache(x, cos, sin, pastK, pastV, null, null);
        }

        /**
         * mRoPE + KV cache 的层前向，支持<b>批内变长历史</b>。
         *
         * @param x      [B, T, C]
         * @param cos    [3, B, T, headDim] mRoPE cos 表
         * @param sin    [3, B, T, headDim] mRoPE sin 表
         * @param pastK  [B, H, P, D] 已缓存（已旋转）的 K，可为 null
         * @param pastV  [B, H, P, D] 已缓存的 V，可为 null
         * @param pastLens 每行的历史长度，可为 null（等长时）
         * @param rowLens  每行的有效 token 数，可为 null
         * @return {output [B,T,C], newK [B,H,T,D], newV [B,H,T,D]}
         */
        public Tensor[] forwardWithMropeCache(Tensor x, Tensor cos, Tensor sin,
                                               Tensor pastK, Tensor pastV,
                                               long[] pastLens, int[] rowLens) {
            Tensor h = input_layernorm.forward(x);
            // NOTE: `forwardCachedWithMrope` already applies o_proj — applying
            // it a second time here would square the projection and silently
            // destroy the model's output (a very hard bug to spot, because
            // the shapes still match).
            Tensor[] attOut = self_attn.forwardCachedWithMrope(h, cos, sin, pastK, pastV,
                    pastLens, rowLens);
            Tensor out = x.add(attOut[0]);
            out = out.add(mlp.forward(post_attention_layernorm.forward(out)));
            return new Tensor[]{out, attOut[1], attOut[2]};
        }

        /** Register an externally created LoRA adapter on this decoder layer. */
        public void registerLoraAdapter(String name, LoraLinear adapter) {
            loraAdapters.put(name, adapter);
        }

        public LoraLinear attachLora(String name, LoraConfig cfg) {
            if (name == null || cfg == null) return null;
            LinearImpl base = null;
            switch (name) {
                case "q_proj":  base = self_attn.q_proj; break;
                case "k_proj":  base = self_attn.k_proj; break;
                case "v_proj":  base = self_attn.v_proj; break;
                case "o_proj":  base = self_attn.o_proj; break;
                case "gate_proj": base = mlp.gate_proj; break;
                case "up_proj":  base = mlp.up_proj; break;
                case "down_proj": base = mlp.down_proj; break;
                default: return null;
            }
            LoraLinear adapter = LoraLinear.borrowBase(base, cfg);
            loraAdapters.put(name, adapter);
            return adapter;
        }

        public Map<String, LoraLinear> loraAdapters() {
            return java.util.Collections.unmodifiableMap(loraAdapters);
        }

        
        /**
         * 批量分页注意力层的 cache-aware forward。
         *
         * @param x          [B, T, C]
         * @param rowOffsets 每个序列的起始位置（= 已缓存 token 数），长度 B
         * @return {out [B,T,C], newK [B,H,T,D], newV [B,H,T,D]}
         */
        public Tensor[] forwardBatched(Tensor x, long[] rowOffsets, Tensor pastK, Tensor pastV) {
            Tensor h = input_layernorm.forward(x);
            Tensor[] attOut = self_attn.forwardBatched(h, rowOffsets, pastK, pastV);
            Tensor out = x.add(attOut[0]);
            out = out.add(mlp.forward(post_attention_layernorm.forward(out)));
            return new Tensor[]{out, attOut[1], attOut[2]};
        }
/** Cache-aware layer forward. {out [B,T,C], newK, newV}. */
        public Tensor[] forwardCached(Tensor x, long positionOffset, Tensor pastK, Tensor pastV) {
            Tensor h = input_layernorm.forward(x);
            Tensor[] attOut = self_attn.forwardCached(h, positionOffset, pastK, pastV);
            Tensor out = x.add(attOut[0]);
            out = out.add(mlp.forward(post_attention_layernorm.forward(out)));
            return new Tensor[]{out, attOut[1], attOut[2]};
        }
    }

    // ---------------------------------------------------------------------
    // PEFT integration: attachLora, quantizableLinears, namedLinears
    // ---------------------------------------------------------------------

    public LinkedHashMap<String, LinearImpl> namedLinears() {
        LinkedHashMap<String, LinearImpl> m = new LinkedHashMap<>();
        for (int i = 0; i < model.layers.size(); i++) {
            Qwen2DecoderLayer layer = model.layers.get(i);
            String p = "model.layers." + i;
            m.put(p + ".self_attn.q_proj", layer.self_attn.q_proj);
            m.put(p + ".self_attn.k_proj", layer.self_attn.k_proj);
            m.put(p + ".self_attn.v_proj", layer.self_attn.v_proj);
            m.put(p + ".self_attn.o_proj", layer.self_attn.o_proj);
            m.put(p + ".mlp.gate_proj", layer.mlp.gate_proj);
            m.put(p + ".mlp.up_proj", layer.mlp.up_proj);
            m.put(p + ".mlp.down_proj", layer.mlp.down_proj);
        }
        return m;
    }

    public LinkedHashMap<String, LinearImpl> quantizableLinears() {
        return namedLinears();
    }

    public Map<String, LoraLinear> loraAdapters() {
        return java.util.Collections.unmodifiableMap(loraAdapters);
    }

    public boolean hasLora() {
        return !loraAdapters.isEmpty();
    }

    /**
     * Attach LoRA to every matching linear in every decoder layer. Same contract
     * as {@link LlamaForCausalLM#attachLora(LoraConfig)}: the live adapter stored
     * on the layer is the same object tracked here for save/load.
     */
    public List<LoraLinear> attachLora(LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        List<LoraLinear> adapters = new ArrayList<>();
        Map<String, LinearImpl> named = namedLinears();
        for (int i = 0; i < model.layers.size(); i++) {
            Qwen2DecoderLayer layer = model.layers.get(i);
            for (Map.Entry<String, LinearImpl> e : named.entrySet()) {
                String fullName = e.getKey();
                if (org.bytedeco.pytorch.llm.peft.PeftModelHelper.parseLayerIndex(fullName) != i) continue;
                if (config.isExcluded(fullName)
                        || config.isExcluded(org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName))) {
                    continue;
                }
                if (!config.shouldTransformLayer(fullName, i)) continue;
                boolean hit = config.isAllLinear()
                        || org.bytedeco.pytorch.llm.peft.PeftModelHelper.matchesTarget(fullName, config);
                if (!hit) continue;
                String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName);
                LoraLinear adapter = layer.attachLora(leaf, config);
                if (adapter != null) {
                    loraAdapters.put(fullName, adapter);
                    adapters.add(adapter);
                }
            }
        }
        return adapters;
    }

    public LoraLinear attachLora(String name, LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        Objects.requireNonNull(name, "name");
        LinearImpl lin = namedLinears().get(name);
        if (lin == null) return null;
        LlamaForCausalLM.ParsedLayerName parsed = LlamaForCausalLM.parseLayerLinearName(name);
        if (parsed != null && parsed.layerIdx >= 0 && parsed.layerIdx < model.layers.size()) {
            LoraLinear adapter = model.layers.get(parsed.layerIdx).attachLora(parsed.leaf, config);
            if (adapter != null) {
                loraAdapters.put(name, adapter);
            }
            return adapter;
        }
        LoraLinear adapter = LoraLinear.borrowBase(lin, config);
        loraAdapters.put(name, adapter);
        return adapter;
    }

    /**
     * Freeze every parameter returned by {@link #parameters()}. LoRA A/B created
     * via {@link LoraLinear#borrowBase} are not children of this module, so they
     * stay trainable.
     */
    public void freezeBaseModelParameters() {
        TensorVector params = parameters();
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            if (p != null && p.defined()) p.set_requires_grad(false);
        }
    }

    /**
     * Whether the attached adapters contribute to the forward pass.
     *
     * <p>Mirrors {@link org.bytedeco.pytorch.llm.transformers.CausalLM#adaptersEnabled()}.
     * The KL-anchored losses need the reference policy to be the model the
     * policy started from — i.e. the base model without the adapter.</p>
     */
    public boolean adaptersEnabled() {
        for (Qwen2DecoderLayer layer : model.layers) {
            if (layer.adaptersEnabled()) return true;
        }
        return true;
    }

    /**
     * Enables or disables the adapter contribution of <b>every</b> layer.
     */
    public void setAdaptersEnabled(boolean enabled) {
        for (Qwen2DecoderLayer layer : model.layers) {
            layer.setAdaptersEnabled(enabled);
        }
    }

    /**
     * The final hidden states {@code [B, T, C]} — the LM head is deliberately
     * not applied, because an embedding or a value head must not see the
     * vocabulary projection.
     */
    public Tensor hiddenStates(Tensor inputIds) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        return model.forward(ids);
    }
}
