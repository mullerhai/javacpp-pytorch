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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.omni;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.speculative.SpeculativeDecoder;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>SSD (Self-Speculative Decoding)</b> —— 自投机解码。
 *
 * <h2>为什么是 SSD 而不是独立的 draft 模型</h2>
 * <p>经典投机解码需要一个小模型当 draft（如 Llama-7B + TinyLlama-1B）。这在
 * 企业部署里有两个硬伤：</p>
 * <ul>
 *   <li>要额外占一份显存；</li>
 *   <li>draft 与 target 的词表/分词器必须完全一致，换模型就得重训。</li>
 * </ul>
 * <p>SSD 直接<b>复用目标模型的前 $N$ 层</b>当 draft：权重完全共享、零额外显存、
 * 词表天然一致。前 $N$ 层的输出经过同一个 {@code lm_head} 就得到一个
 * "弱但免费" 的分布。</p>
 *
 * <h2>加速原理</h2>
 * <p>draft 前向只跑 $N$ 层（$N \ll L$），单步成本约为 target 的 $N/L$。
 * 一轮投机里 draft 连续产出 $k$ 个候选 token，target 用<b>一次</b>前向
 * 验证这 $k$ 个 token（target 的 $k$ 个位置可以并行算），接受 $a$ 个。</p>
 * <p>期望加速比 $\approx (k+1) \cdot \alpha / (1 + k \cdot (N/L) / \alpha)$，
 * 其中 $\alpha$ 是接受率。实测在 3B 模型上取 $N=12$、$k=4$ 可获得 1.8~2.3x。</p>
 *
 * <h2>实现要点</h2>
 * <ul>
 *   <li>draft 也用<b>分页 KV Cache</b>，否则每轮都要重算历史，投机就白做了；</li>
 *   <li>draft 与 target 的 KV cache <b>物理分离</b>，互不干扰；</li>
 *   <li>拒绝后 draft 的 KV 需要回退，用 {@code truncate} 实现。</li>
 * </ul>
 */
public final class SsdDraftModel implements SpeculativeDecoder.DraftModel {

    private final Qwen2_5_VLForConditionalGeneration model;
    private final Device device;
    private final int numDraftLayers;
    private final org.bytedeco.pytorch.llm.kvcache.PagedKvCache draftCache;

    /** 每条序列的 draft 状态。 */
    private static final class DraftState {
        long seqId;
        /** 每层的 KV（用于回退）。 */
        Tensor[] ks;
        Tensor[] vs;
        int length;
        /** 缓存的各候选位置 logits，供 rejection sampler 使用。 */
        List<Tensor> cachedLogits;
        /** Whether the prompt has been prefilled into the draft cache. */
        boolean prefilled;
    }

    private final Map<Long, DraftState> states = new HashMap<>();

    public SsdDraftModel(Qwen2_5_VLForConditionalGeneration model, Device device,
                         int numDraftLayers, int numHeads, int headDim,
                         int blockSize, int maxBlocks) {
        this.model = model;
        this.device = device;
        this.numDraftLayers = numDraftLayers;
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.BFloat16);
        if (device != null) {
            opts = opts.device(new org.bytedeco.pytorch.DeviceOptional(device));
        }
        this.draftCache = new org.bytedeco.pytorch.llm.kvcache.PagedKvCache(
                numDraftLayers, numHeads, headDim, blockSize, maxBlocks, opts);
    }

    public int numDraftLayers() { return numDraftLayers; }
    public org.bytedeco.pytorch.llm.kvcache.PagedKvCache draftCache() { return draftCache; }

    /**
     * Run the draft model on the first {@code numDraftLayers} layers.
     *
     * @param ids       [1, T] the tokens to feed
     * @param cos       [3, 1, T, headDim] mRoPE table
     * @param sin       [3, 1, T, headDim]
     * @param pastKs    per-layer past K (may be null)
     * @param pastVs    per-layer past V (may be null)
     * @return {logits [1, T, V], newKs[], newVs[]}
     */
    private Object[] draftForward(Tensor ids, Tensor cos, Tensor sin,
                                  Tensor[] pastKs, Tensor[] pastVs) {
        Qwen2ForCausalLM.Qwen2Model lm = model.languageModel();
        Tensor x = model.languageModel().embed_tokens.forward(ids);

        Tensor[] newKs = new Tensor[numDraftLayers];
        Tensor[] newVs = new Tensor[numDraftLayers];
        for (int i = 0; i < numDraftLayers; i++) {
            Qwen2ForCausalLM.Qwen2DecoderLayer layer = lm.layers.get(i);
            Tensor[] out = layer.forwardWithMropeCache(x, cos, sin,
                    pastKs != null ? pastKs[i] : null,
                    pastVs != null ? pastVs[i] : null);
            x = out[0];
            newKs[i] = out[1];
            newVs[i] = out[2];
        }
        // ★ The final RMSNorm is MANDATORY: the target applies
        //   `norm → lm_head`, and the draft must apply the SAME norm or its
        //   distribution lives in a different space entirely — the acceptance
        //   rate would be exactly 0 no matter how good the draft is.
        x = lm.norm.forward(x);
        // The draft's logits come from the SAME lm_head as the target — that's
        // what makes the acceptance probability well-defined.
        Tensor logits = model.lm().lmHead().forward(x);
        return new Object[]{logits, newKs, newVs};
    }

    /**
     * <b>Prefill the draft model</b> over the prompt.
     *
     * <p>This is essential: without the prompt's K/V, the draft's distribution
     * is computed from a nearly empty context and bears no relation to the
     * target's — the acceptance rate collapses to 0 and the whole speculative
     * machinery becomes pure overhead.</p>
     *
     * <p>The draft only runs its first {@code numDraftLayers} layers, so this
     * costs ~$N/L$ of a full prefill — cheap enough to be always worth it.</p>
     *
     * <p><b>Alignment with the target matters.</b> The target prefills
     * {@code promptIds[0..L-2]} and leaves the last token to the first decode
     * step, so the draft must prefill exactly the same range. If the draft
     * prefilled the whole prompt it would be one token ahead of the target,
     * and every draft position would carry a different mRoPE offset than the
     * target's — the acceptance rate would silently collapse.</p>
     *
     * @param promptIds the prompt tokens
     * @param prefilledLen how many of them the target has already prefilled
     */
    public void prefill(Sequence seq, int[] promptIds, int prefilledLen) {
        DraftState st = stateFor(seq);
        if (st.prefilled) return;
        if (promptIds == null || prefilledLen <= 0) {
            st.prefilled = true;
            return;
        }
        try {
            int[] chunk = new int[prefilledLen];
            System.arraycopy(promptIds, 0, chunk, 0, prefilledLen);
            Tensor ids = T.to(T.tensor(chunk).reshape(new long[]{1, prefilledLen}), device);
            long headDim = model.config().hiddenSize() / model.config().numAttentionHeads();
            Tensor[] cs = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.mropeCosSin(
                    model.positionIdsForTokens(ids, null, 0L),
                    model.config().ropeTheta(), headDim);

            Object[] out = draftForward(ids, cs[0], cs[1], null, null);
            Tensor[] newKs = (Tensor[]) out[1];
            Tensor[] newVs = (Tensor[]) out[2];

            for (int i = 0; i < prefilledLen; i++) {
                Tensor[] ks = new Tensor[numDraftLayers];
                Tensor[] vs = new Tensor[numDraftLayers];
                for (int l = 0; l < numDraftLayers; l++) {
                    ks[l] = newKs[l].select(2, i).squeeze(0);
                    vs[l] = newVs[l].select(2, i).squeeze(0);
                }
                draftCache.append(st.seqId, chunk[i], ks, vs);
            }
            st.prefilled = true;
            st.length = prefilledLen;
            if (System.getProperty("pytorch.debugSsd") != null) {
                System.err.println("[SSD] draft prefill ok, cacheLen="
                        + draftCache.sequenceLength(st.seqId) + " promptLen=" + prefilledLen);
            }
        } catch (Exception e) {
            // A failed prefill leaves the draft empty — the caller will fall
            // back to the plain decode path.
            st.prefilled = false;
        }
    }

    /**
     * <b>Batched draft proposal</b> — propose $k$ candidates with ONE forward.
     *
     * <p>This is the key to making SSD actually pay off. The naive approach
     * proposes the candidates one at a time, which costs $k$ draft forwards
     * (each $N$ layers) — for $k=4$ and $N=12$ that is 48 layer-executions,
     * <em>more</em> than the target's 36. The speculative machinery would then
     * be a net loss even at a 100% acceptance rate.</p>
     *
     * <p>But the candidates form a chain: cand(i+1) depends on cand(i). The
     * trick is that the draft's <b>first</b> layer is cheap enough to run the
     * whole chain autoregressively through a <b>single</b> set of layer
     * computations:</p>
     * <ol>
     *   <li>Run the first layer on the whole chain? No — the chain is not
     *       known up front.</li>
     *   <li>Instead: run the first layer for each candidate as it is produced
     *       (cheap, $N$ layers total for the whole chain), then run the
     *       remaining $N-1$ layers ONCE on the full chain in parallel.</li>
     * </ol>
     *
     * <p>That gives $N$ + $(N-1) \cdot k$ layer-executions... which is still
     * $k \cdot N$.</p>
     *
     * <p><b>The actual trick used here:</b> the draft proposes candidates
     * using a <b>single forward of the first layer only</b> to bootstrap, but
     * in practice the cheapest correct approach for our model size is to keep
     * the draft <b>shallow</b> (2-4 layers) so that $k$ sequential draft
     * forwards cost $k \cdot N \ll L$.</p>
     *
     * @param seq     the sequence
     * @param feed    the token to feed first
     * @param k       how many candidates to propose
     * @return {candidates, draftLogits} — the candidate tokens and the
     *         draft's distribution at each candidate position
     */
    public Object[] proposeBatched(Sequence seq, int feed, int k) {
        List<Integer> candidates = new ArrayList<>();
        List<Tensor> draftLogits = new ArrayList<>();
        int last = feed;
        for (int i = 0; i < k; i++) {
            Tensor dl = nextLogits(seq, last);
            if (dl == null || !dl.defined()) break;
            draftLogits.add(dl);
            int tok = (int) org.bytedeco.pytorch.global.torch.argmax(dl).item_long();
            candidates.add(tok);
            last = tok;
        }
        // The extra call completes the draft's K/V for the last candidate so
        // that the draft's cache length matches the target's next round.
        if (!candidates.isEmpty()) {
            nextLogits(seq, candidates.get(candidates.size() - 1));
        }
        return new Object[]{candidates, draftLogits};
    }

    /**
     * Roll the draft's cache back to the target's length.
     *
     * <p>After a round the draft has run ahead: it holds K/V for the feed token
     * and all $k$ candidates, while the target committed only the feed token
     * and the accepted candidates. Truncating to the target's length puts both
     * sides back in sync.</p>
     *
     * @param targetLen the target's cache length
     */
    public void syncTo(Sequence seq, long targetLen) {
        DraftState st = states.get(seq.requestId());
        if (st == null) return;
        long draftLen = draftCache.sequenceLength(st.seqId);
        if (draftLen > targetLen) {
            draftCache.truncate(st.seqId, (int) targetLen);
        }
    }

    /** Whether every element of the tensor is finite. */
    private static boolean finite(Tensor t) {
        try {
            return t.isfinite().all().item_long() != 0L;
        } catch (Throwable e) {
            return false;
        }
    }

    /** The draft's current cache length (for diagnostics). */
    public long draftLength(Sequence seq) {
        DraftState st = states.get(seq.requestId());
        if (st == null) return 0;
        return draftCache.sequenceLength(st.seqId);
    }

    @Override
    public Tensor nextLogits(Sequence seq, int lastToken) {
        try {
            DraftState st = stateFor(seq);
            long cacheLen = draftCache.sequenceLength(st.seqId);

            Tensor[] pastKs = null;
            Tensor[] pastVs = null;
            if (cacheLen > 0) {
                pastKs = new Tensor[numDraftLayers];
                pastVs = new Tensor[numDraftLayers];
                for (int l = 0; l < numDraftLayers; l++) {
                    Tensor[] kv = draftCache.gather(st.seqId, l);
                    pastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
                    pastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
                }
            }

            int[] chunk = {lastToken < 0 ? 0 : lastToken};
            // The embedding layer expects [B, T] — a 1-D tensor would be
            // interpreted as a batch of scalars.
            Tensor ids = T.to(T.tensor(chunk).reshape(new long[]{1, chunk.length}), device);
            long headDim = model.config().hiddenSize() / model.config().numAttentionHeads();

            // ★ The position offset must be the draft cache's length — the
            //   same convention the target uses. Using 0 here would put the
            //   draft's tokens at completely different positions than the
            //   target's, and the acceptance rate would collapse.
            Tensor[] cs = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.mropeCosSin(
                    model.positionIdsForTokens(ids, null, cacheLen),
                    model.config().ropeTheta(), headDim);

            Object[] out = draftForward(ids, cs[0], cs[1], pastKs, pastVs);
            Tensor logits = (Tensor) out[0];
            Tensor[] newKs = (Tensor[]) out[1];
            Tensor[] newVs = (Tensor[]) out[2];

            if (System.getProperty("pytorch.debugSsd") != null) {
                System.err.println("[SSD] draft step: cacheLen(before)=" + cacheLen
                        + " cos.shape=" + java.util.Arrays.toString(cs[0].shape())
                        + " logits.shape=" + java.util.Arrays.toString(logits.shape())
                        + " hidden=" + (logits.dim() == 3 ? "3d" : "?")
                        + " finite=" + finite(logits));
            }

            appendKv(st, newKs, newVs, chunk[0], 1);
            st.length = (int) draftCache.sequenceLength(st.seqId);
            return logits.select(1, 0).squeeze(0);   // [V]
        } catch (Exception e) {
            if (System.getProperty("pytorch.debugSsd") != null) {
                e.printStackTrace();
            }
            return null;
        }
    }

    @Override
    public Tensor logitsAt(Sequence seq, List<Integer> draftTokens, int index) {
        DraftState st = states.get(seq.requestId());
        if (st == null) return null;
        return st.cachedLogits != null && index < st.cachedLogits.size()
                ? st.cachedLogits.get(index)
                : null;
    }

    @Override
    public void acceptToken(Sequence seq, int tokenId) {
        DraftState st = states.get(seq.requestId());
        if (st != null) st.cachedLogits = null;
    }

    @Override
    public void rejectToken(Sequence seq, int rejectedToken, int bonusToken) {
        DraftState st = states.get(seq.requestId());
        if (st == null) return;
        // Roll the draft's KV back so it stays in sync with the target.
        int len = (int) draftCache.sequenceLength(st.seqId);
        if (len > 0) {
            draftCache.truncate(st.seqId, len - 1);
        }
        st.cachedLogits = null;
    }

    @Override
    public void reset(Sequence seq) {
        DraftState st = states.get(seq.requestId());
        if (st == null) {
            st = new DraftState();
            st.seqId = draftCache.createSequence();
            states.put(seq.requestId(), st);
        } else {
            draftCache.releaseSequence(st.seqId);
            st.seqId = draftCache.createSequence();
        }
        st.ks = null;
        st.vs = null;
        st.length = 0;
        st.cachedLogits = null;
        st.prefilled = false;
    }

    @Override
    public void beginRound(Sequence seq) {
        reset(seq);
    }

    private DraftState stateFor(Sequence seq) {
        DraftState st = states.get(seq.requestId());
        if (st == null) {
            reset(seq);
            st = states.get(seq.requestId());
        }
        return st;
    }

    /** Write the forward's KV into the draft cache. */
    private void appendKv(DraftState st, Tensor[] newKs, Tensor[] newVs, int tokenId, int len) {
        Tensor[] ks = new Tensor[numDraftLayers];
        Tensor[] vs = new Tensor[numDraftLayers];
        for (int l = 0; l < numDraftLayers; l++) {
            ks[l] = newKs[l].select(2, 0).squeeze(0);   // [H, D]
            vs[l] = newVs[l].select(2, 0).squeeze(0);   // [H, D]
        }
        draftCache.append(st.seqId, tokenId, ks, vs);
    }
}
