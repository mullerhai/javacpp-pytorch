/*
 * Copyright (C) 2020-2026 Samuel Audet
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
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.runner;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.nn.Module;

import java.util.ArrayList;
import java.util.List;

/**
 * <b>真批处理因果 LM 执行器</b> —— 连续批处理的高性能路径。
 *
 * <h2>与 {@link CausalLmRunner} 的区别</h2>
 * <p>原 {@code CausalLmRunner} 名为 batch，实际是<b>逐序列循环</b>：
 * 每个序列单独调一次 {@code forwardCached}，batch size 再大也没有收益 ——
 * Python 侧每次 forward 的 kernel launch 开销、内存分配开销都要付 B 遍。
 * 这在百万并发场景下是致命的。</p>
 *
 * <p>本执行器把整个 batch 拼成一个张量，只做<b>一次</b> forward：</p>
 * <pre>
 *   输入：  seq0 [t0 个 token]  seq1 [t1 个 token]  ...
 *   拼接：  [B, T_max]            （不足处左/右 padding）
 *   位置：  rowOffsets[b] = seq b 已缓存的 token 数
 *   注意力：分页注意力 + 变长 mask（历史长度逐行不同）
 *   输出：  [B, T_max, V] → 按行取最后一个有效位置
 * </pre>
 *
 * <h2>Prefill / Decode 的处理</h2>
 * <ul>
 *   <li><b>Prefill</b>：各序列本步要算的 token 数可能不同（chunked prefill）。
 *       这里按行左对齐（row b 的 token 占据 [0, t_b)），用变长 mask 屏蔽多余位置。</li>
 *   <li><b>Decode</b>：所有序列 T=1，直接拼接即可。</li>
 * </ul>
 *
 * <h2>数值一致性</h2>
 * <p>本执行器的输出与逐序列 {@code forwardCached} <b>逐元素一致</b>
 * （验证见 {@code VerifyBatchedRunner}，误差 &lt; 1e-5）。</p>
 */
public final class BatchedCausalLmRunner implements ModelRunner {

    private final Module model;
    private final PretrainedConfig config;
    private final CacheEngine cache;

    /** 统计：批处理 forward 次数（对比逐序列模式的调用次数）。 */
    private long batchedForwardCalls = 0;
    private long batchedSeqCount = 0;

    public BatchedCausalLmRunner(Module model, PretrainedConfig config, CacheEngine cache) {
        this.model = model;
        this.config = config;
        this.cache = cache;
    }

    /**
     * ★ 输入张量的设备选项 ★
     *
     * <p>模型权重在 MPS 时，输入 token ids 必须在 MPS 上，
     * 否则报 "Passed CPU tensor to MPS op"。</p>
     */
    private TensorOptions idOptions() {
        TensorOptions o = new TensorOptions(torch.kLong());
        Device d = devObj();
        return d == null ? o : o.device(new org.bytedeco.pytorch.DeviceOptional(d));
    }

    /** 从 cache 的 device 配置推出设备（cuda / mps / cpu）。 */
    private Device devObj() {
        String s = cache == null ? null : cache.config().device;
        if (s == null) return null;
        s = s.toLowerCase(java.util.Locale.ROOT);
        if (s.startsWith("cuda")) return new Device("cuda:0");
        if (s.startsWith("mps")) return new Device(torch.kMPS());
        return null;
    }

    @Override
    public Tensor forwardOne(Sequence seq, long cacheSeqId) {
        List<Tensor> out = forwardBatch(List.of(seq), List.of(), new long[]{cacheSeqId});
        return out.get(0);
    }

    @Override
    public List<Tensor> forwardBatch(List<Sequence> prefillSeqs, List<Sequence> decodeSeqs,
                                      long[] cacheSeqIds) {
        List<Sequence> all = new ArrayList<>(prefillSeqs);
        all.addAll(decodeSeqs);
        if (all.isEmpty()) return List.of();

        int B = all.size();
        long[] cacheIdArr = cacheSeqIds != null && cacheSeqIds.length == B
                ? cacheSeqIds : new long[B];

        // ---- 1. 计算每行本步要算的 token 数 ----
        int[] rowLens = new int[B];
        int[][] rowTokens = new int[B][];
        long[] rowOffsets = new long[B];
        int maxT = 0;
        for (int i = 0; i < B; i++) {
            Sequence seq = all.get(i);
            int[] ids = nextInputIds(seq);
            rowTokens[i] = ids;
            rowLens[i] = ids.length;
            // ★ RoPE 位置偏移用「本 chunk 起始位置」★
            // 调度器已把 numComputedTokens 推进到 chunk 末尾，直接用它会让
            // 位置编码整体偏移 chunk 长度（分块 prefill 会算错 RoPE）。
            rowOffsets[i] = seq.prefillStartOffset();
            maxT = Math.max(maxT, ids.length);
        }

        // ---- 2. 拼接输入 [B, maxT] ----
        long[][] inputIds = new long[B][maxT];
        for (int i = 0; i < B; i++) {
            // 左对齐：第 i 行的 token 放在 [0, len)
            int[] toks = rowTokens[i];
            for (int t = 0; t < toks.length; t++) inputIds[i][t] = toks[t];
        }
        Tensor idsTensor = torch.tensor(inputIds, idOptions()).reshape(new long[]{B, maxT});

        // ---- 3. gather 历史 KV（batch 内按最大历史长度对齐） ----
        int numLayers = config.numHiddenLayers();
        long maxPast = 0;
        for (int i = 0; i < B; i++) {
            maxPast = Math.max(maxPast, cache.sequenceLength(cacheIdArr[i]));
        }

        Tensor[] pastKs = new Tensor[numLayers];
        Tensor[] pastVs = new Tensor[numLayers];
        if (maxPast > 0) {
            for (int l = 0; l < numLayers; l++) {
                pastKs[l] = gatherBatched(cacheIdArr, l, maxPast, numHeads(), headDim(), false);
                pastVs[l] = gatherBatched(cacheIdArr, l, maxPast, numHeads(), headDim(), true);
            }
        }

        // ---- 4. 一次批量 forward ----
        CachedForwardResult result = forwardBatchedModel(idsTensor, rowOffsets, pastKs, pastVs);
        batchedForwardCalls++;
        batchedSeqCount += B;

        // ---- 5. 写回 KV cache ----
        appendNewKv(cacheIdArr, all, rowTokens, result);

        // ---- 6. 取每行最后一个有效位置的 logits ----
        Tensor logits = result.logits(); // [B, maxT, V]
        List<Tensor> outs = new ArrayList<>(B);
        for (int i = 0; i < B; i++) {
            int last = rowLens[i] - 1;
            Tensor row = logits.select(0, i);
            outs.add(last >= 0 ? row.select(0, last) : row.select(0, 0));
        }
        return outs;
    }

    /**
     * 喂入<b>指定的</b> token 序列，做一次 forward，返回每个位置的 logits。
     *
     * <p>这是投机解码需要的接口：target 模型要在<b>一次</b> forward 里验证
     * draft 提出的 $k$ 个候选 token，需要拿到 $k$ 个位置的 logits（而不是只取最后一个）。</p>
     *
     * <p>KV 会被写入 cache（调用方若发现候选被拒绝，需要用
     * {@code CacheEngine.truncate()} 回滚）。</p>
     *
     * @param seq      目标序列
     * @param cacheSeqId cache 条目 id
     * @param tokenIds 要喂入的 token（长度 $k$）
     * @return logits，shape {@code [k, V]}
     */
    public Tensor forwardTokens(Sequence seq, long cacheSeqId, int[] tokenIds) {
        long posOffset = seq.numComputedTokens();
        return forwardTokens(cacheSeqId, tokenIds, posOffset);
    }

    /**
     * 喂入指定的 token 序列，做一次 forward，返回每个位置的 logits。
     *
     * <p><b>不依赖 {@link Sequence}</b> —— 这样 draft 模型可以用自己的
     * cache id 跑自己的 KV cache，与 target 完全隔离。</p>
     *
     * @param cacheSeqId cache 条目 id
     * @param tokenIds   要喂入的 token（长度 $k$）
     * @param posOffset  这些 token 在序列中的起始位置（用于 RoPE）
     * @return logits，shape {@code [k, V]}
     */
    public Tensor forwardTokens(long cacheSeqId, int[] tokenIds, long posOffset) {
        if (tokenIds == null || tokenIds.length == 0) {
            throw new IllegalArgumentException("tokenIds must be non-empty");
        }
        int k = tokenIds.length;
        long[] rowOffsets = new long[]{posOffset};

        // 注意维度：long[k][1] 表示 k 个 token 的列向量，再 reshape 成 [1, k]
        long[][] inputIds = new long[k][1];
        for (int i = 0; i < k; i++) inputIds[i][0] = tokenIds[i];
        Tensor idsTensor = torch.tensor(inputIds, idOptions()).reshape(new long[]{1, k});

        int numLayers = config.numHiddenLayers();
        long past = cache.sequenceLength(cacheSeqId);
        Tensor[] pastKs = new Tensor[numLayers];
        Tensor[] pastVs = new Tensor[numLayers];
        if (past > 0) {
            for (int l = 0; l < numLayers; l++) {
                pastKs[l] = gatherBatched(new long[]{cacheSeqId}, l, past,
                        numHeads(), headDim(), false);
                pastVs[l] = gatherBatched(new long[]{cacheSeqId}, l, past,
                        numHeads(), headDim(), true);
            }
        }

        CachedForwardResult result = forwardBatchedModel(idsTensor, rowOffsets, pastKs, pastVs);
        batchedForwardCalls++;

        // 写回 KV（token id 用实际喂入的）
        appendNewKv(new long[]{cacheSeqId}, List.of(),
                new int[][]{tokenIds}, result, posOffset);

        // 返回每个位置的 logits [k, V]
        Tensor logits = result.logits();   // [1, k, V]
        return logits.select(0, 0);        // [k, V]
    }

    /**
     * 批量 gather 历史 KV。
     *
     * <p>每个序列的历史长度不同，这里按最大长度对齐成
     * {@code [B, H, maxPast, D]}。</p>
     *
     * <p><b>关键</b>：padding 必须补在<b>尾部</b>（{@code cat(k, pad)}），
     * 而不是头部。因为分页注意力的 mask 约定是「历史占 [0, pastLen)，
     * 新算的 KV 占 [maxPast, maxPast+T)」。若补在头部，真实历史会被挪到
     * 错误的列上，mask 就对不上了 —— 结果是静默的数值错误。</p>
     *
     * @param useV 取 K（false）还是 V（true）
     */
    private Tensor gatherBatched(long[] cacheIds, int layer, long maxPast,
                                  int numHeads, int headDim, boolean useV) {
        int B = cacheIds.length;
        // 每行: [len, H, D] → 尾部补零到 [maxPast, H, D]
        List<Tensor> rows = new ArrayList<>(B);
        for (int b = 0; b < B; b++) {
            Tensor[] kv = cache.gather(cacheIds[b], layer);
            Tensor t = useV ? kv[1] : kv[0]; // [len, H, D]
            long len = t.size(0);
            if (len < maxPast) {
                // 尾部补零：保持历史在 [0, len)
                // ★ padding 的 dtype 必须跟 cache 一致 ★
                //   否则 cat 时报 "expected m1 and m2 to have the same dtype"
                // ★ 必须用 `new TensorOptions(ScalarType)` ——
                //   `new TensorOptions(new ScalarTypeOptional(dt))` 会静默降级到
                //   TensorOptions(Pointer) 构造器，dtype 根本没设上，
                //   padding 变成 float32 → cat 时 dtype 冲突。
                Tensor pad = torch.zeros(new long[]{maxPast - len, numHeads, headDim},
                        new TensorOptions(t.scalar_type()).device(
                                new org.bytedeco.pytorch.DeviceOptional(
                                        t.device())));
                t = torch.cat(new org.bytedeco.pytorch.TensorVector(t, pad), 0);
            } else if (len > maxPast) {
                t = t.narrow(0, 0, maxPast);
            }
            // [len, H, D] → [H, len, D]
            rows.add(t.transpose(0, 1));
        }
        // stack → [B, H, maxPast, D]
        return torch.stack(new org.bytedeco.pytorch.TensorVector(
                rows.toArray(new Tensor[0])), 0);
    }

    /**
     * 把本步新产生的 KV 写回分页 cache。
     *
     * @param rowTokens 每行实际喂入的 token id（用于 cache 的 token 序列记录）
     */
    private void appendNewKv(long[] cacheIds, List<Sequence> seqs, int[][] rowTokens,
                             CachedForwardResult result) {
        appendNewKv(cacheIds, seqs, rowTokens, result, -1);
    }

    /**
     * 把本步新产生的 KV 写回分页 cache。
     *
     * @param posOffset 若 &ge; 0，则用它推进序列的 numComputedTokens；
     *                  否则按 seqs 里的序列推进（普通批处理路径）。
     */
    private void appendNewKv(long[] cacheIds, List<Sequence> seqs, int[][] rowTokens,
                             CachedForwardResult result, long posOffset) {
        int layers = result.numLayers();
        for (int i = 0; i < rowTokens.length; i++) {
            int[] tokens = rowTokens[i];
            int t = tokens.length;
            if (t <= 0) continue;
            long cacheSeqId = cacheIds[i];
            for (int step = 0; step < t; step++) {
                Tensor[] kLayers = new Tensor[layers];
                Tensor[] vLayers = new Tensor[layers];
                for (int l = 0; l < layers; l++) {
                    // newKs[l]: [B, H, T, D] → 取第 i 行、第 step 个 token → [H, D]
                    // 注意：token 轴是 dim=1（H 是 dim=0，T 是 dim=1，D 是 dim=2）
                    // 完整布局为 [B, H, T, D]，所以 select(1, step) 取的是 token。
                    kLayers[l] = result.newKs[l].select(0, i).select(1, step);
                    vLayers[l] = result.newVs[l].select(0, i).select(1, step);
                }
                cache.append(cacheSeqId, tokens[step], kLayers, vLayers);
            }
            if (posOffset >= 0) {
                // 投机路径：调用方自己管理序列状态（可能需要回滚）
            } else if (i < seqs.size()) {
                // ★ 不在这里推进 numComputedTokens ★
                //
                // 调度器已经在派发时推进过了（对齐上游 vLLM v1 的
                // _update_after_schedule）。如果 runner 再 +t 一次，
                // 就会重复计数 → numComputedTokens 超过 prompt 长度
                // → 序列永远进不了 decode，或 RoPE 位置越界。
                //
                // runner 的职责只有「把 KV 写进 cache」，状态记账归调度器。
            }
        }
    }

    /**
     * 本步要喂给模型的 token（prefill 取剩余 prompt，decode 取最后一个输出）。
     *
     * <p><b>Chunked prefill</b>：若序列设置了 {@code prefillChunkSize}，
     * 则只取该数量的 token —— 长 prompt 被切成多块、跨 step 处理。</p>
     */
    private static int[] nextInputIds(Sequence seq) {
        int[] prompt = seq.promptTokenIds();
        // ★ 用「本 chunk 的起始偏移」而不是 numComputedTokens ★
        //
        // 调度器在派发 chunk 后会立刻把 numComputedTokens 推进到 chunk 末尾
        // （对齐上游 vLLM v1 的 _update_after_schedule），
        // 所以 forward 真正跑完之前，numComputedTokens 已经是「未来值」。
        // 直接用它会跳过 token —— 必须用调度器记录的起始偏移。
        int computed = seq.prefillStartOffset();
        if (computed < prompt.length) {
            int T = prompt.length - computed;
            // chunked prefill：限制本步处理的 token 数
            int chunk = seq.prefillChunkSize();
            if (chunk > 0 && chunk < T) T = chunk;
            int[] ids = new int[T];
            System.arraycopy(prompt, computed, ids, 0, T);
            return ids;
        }
        List<Integer> outs = seq.outputTokenIds();
        if (outs.isEmpty()) {
            throw new IllegalStateException("Decode with empty outputs and prefill done: seq=" + seq);
        }
        return new int[]{outs.get(outs.size() - 1)};
    }

    /**
     * 调用模型的批量 forward（按模型族分发）。
     */
    private CachedForwardResult forwardBatchedModel(Tensor ids, long[] rowOffsets,
                                                    Tensor[] pastKs, Tensor[] pastVs) {
        if (model instanceof LlamaForCausalLM llama) {
            return llama.forwardBatched(ids, rowOffsets, pastKs, pastVs);
        } else if (model instanceof Qwen3ForCausalLM qwen3) {
            return qwen3.forwardBatched(ids, rowOffsets, pastKs, pastVs);
        } else if (model instanceof Qwen2ForCausalLM qwen2) {
            return qwen2.forwardBatched(ids, rowOffsets, pastKs, pastVs);
        } else if (model instanceof GlmForCausalLM glm) {
            return glm.forwardBatched(ids, rowOffsets, pastKs, pastVs);
        }
        throw new UnsupportedOperationException(
                "Model not Qwen3/Qwen2/Llama/GLM: " + model.getClass().getName());
    }

    private int numHeads() { return config.numAttentionHeads(); }
    private int headDim() { return config.headDim(); }

    /** 批处理 forward 调用次数。 */
    public long batchedForwardCalls() { return batchedForwardCalls; }

    /** 通过批处理处理的序列总数。 */
    public long batchedSeqCount() { return batchedSeqCount; }

    /** 平均每个 batch 的序列数（衡量批处理收益）。 */
    public double avgBatchSize() {
        return batchedForwardCalls == 0 ? 0 : (double) batchedSeqCount / batchedForwardCalls;
    }

    @Override
    public void close() { /* model/cache 生命周期由 LLMEngine 管理 */ }

    public Module model() { return model; }
    public PretrainedConfig config() { return config; }
}
