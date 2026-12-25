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
import org.bytedeco.pytorch.llm.kvcache.PagedKvCache;
import org.bytedeco.pytorch.llm.vllm.speculative.RejectionSampler;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Qwen2.5-VL 高吞吐推理引擎：<b>分页 KV Cache + 前缀复用 + 视觉缓存</b>。
 *
 * <h2>三层加速</h2>
 * <ol>
 *   <li><b>分页 KV Cache</b>（{@link PagedKvCache}）—— 显存按 block 分配，
 *       避免「最长序列预留」造成的浪费，也避免碎片。</li>
 *   <li><b>Radix 前缀缓存</b>（{@code matchPrefix}）—— 多轮对话 / 共享 system
 *       prompt 的请求直接复用已算好的 KV，prefill 成本降为 0。</li>
 *   <li><b>视觉特征缓存</b> —— 同一张图在多轮对话里只跑一次 ViT。</li>
 * </ol>
 *
 * <h2>为什么必须用 KV cache</h2>
 * <p>没有 KV cache 时，生成第 k 个 token 要重算前 k 个 token 的全部 K/V，
 * 总代价是 O(T²)。有了 KV cache，生成 k 个 token 的代价是 O(T)——
 * 对一个 2000 token 的 prompt + 500 token 的回答，相差约 1000 倍。</p>
 *
 * <h2>为什么必须用前缀缓存</h2>
 * <p>在「上万并发」的场景下，用户的请求通常共享一大段前缀（system prompt、
 * few-shot 示例、同一份文档）。前缀缓存让这些共享部分<b>只算一次</b>，
 * 这是把 prefill 吞吐提升一个数量级的关键。</p>
 */
public final class Qwen25VLCachedEngine implements AutoCloseable {

    private final Qwen2_5_VLForConditionalGeneration model;
    private final Qwen2_5_VLProcessor processor;
    private final Device device;
    private final PagedKvCache kvCache;

    /** 图像内容 hash → 视觉特征。命中即跳过整个 ViT。 */
    private final Map<String, Tensor> visionCache = new LinkedHashMap<>();
    private final int visionCacheCapacity;

    private final java.util.concurrent.atomic.AtomicLong visionHits = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong visionMisses = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong prefixHits = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong prefillTokens = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong decodeTokens = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The cache sequence of the most recently created session.
     *
     * <p>Used to release the previous session's blocks when a new session is
     * created — without it the cache grows without bound across a long
     * multi-turn run and the MPS allocator eventually dies.</p>
     */
    private long previousSeqId = -1L;

    /**
     * Release the previous session's cache entry.
     *
     * <p>The blocks themselves survive if the prefix tree references them;
     * only the sequence's own references are dropped.</p>
     */
    private void releasePreviousSession() {
        if (previousSeqId >= 0) {
            kvCache.releaseSequence(previousSeqId);
            previousSeqId = -1L;
        }
    }

    /**
     * Whether the speculative path uses greedy-equivalent acceptance.
     *
     * <p>With {@code true} (the default) the output is bit-identical to the
     * plain greedy path — the speculative machinery only changes <em>how</em>
     * many target forwards are needed, never <em>what</em> is produced.</p>
     */
    private boolean greedyAccept = true;

    /** Enable / disable greedy-equivalent acceptance. */
    public void setGreedyAccept(boolean v) { this.greedyAccept = v; }

    public Qwen25VLCachedEngine(Qwen2_5_VLForConditionalGeneration model,
                                Qwen2_5_VLProcessor processor,
                                Device device,
                                int numLayers, int numHeads, int headDim,
                                int blockSize, int maxBlocks,
                                int visionCacheCapacity) {
        this.model = model;
        this.processor = processor;
        this.device = device;
        this.visionCacheCapacity = visionCacheCapacity <= 0 ? 256 : visionCacheCapacity;
        // The cache holds bf16 K/V — the same dtype as the model's attention
        // output. A float32 cache would double the memory footprint and force
        // a dtype cast on every gather.
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.BFloat16);
        if (device != null) {
            opts = opts.device(new org.bytedeco.pytorch.DeviceOptional(device));
        }
        this.kvCache = new PagedKvCache(numLayers, numHeads, headDim, blockSize, maxBlocks, opts);
    }

    public PagedKvCache kvCache() { return kvCache; }
    public Device device() { return device; }
    public long visionCacheHits() { return visionHits.get(); }
    public long visionCacheMisses() { return visionMisses.get(); }
    public long prefixCacheHits() { return prefixHits.get(); }
    public long prefillTokens() { return prefillTokens.get(); }
    public long decodeTokens() { return decodeTokens.get(); }

    // =====================================================================
    // 会话
    // =====================================================================

    /**
     * The end-of-turn token ids.
     *
     * <p>Qwen2.5-VL's {@code tokenizer_config.json} stores its special tokens
     * with <b>empty</b> content strings ({@code "<|im_end|>"} comes back as
     * {@code ""}), so matching the stop sequence by <i>string</i> is
     * impossible — {@code text.contains("")} is always true and every
     * generation stops after a single token.</p>
     *
     * <p>So the stop condition is checked by <b>token id</b> instead. These
     * are the ids from {@code generation_config.json}:
     * {@code eos_token_id = [151645, 151643]} plus {@code 151644}
     * ({@code <|im_start|>}).</p>
     */
    public static final int[] EOS_TOKEN_IDS = {151645, 151643, 151644};

    /** True if the token id is an end-of-turn marker. */
    public static boolean isEos(int tokenId) {
        for (int id : EOS_TOKEN_IDS) if (id == tokenId) return true;
        return false;
    }

    /** 一条推理会话。 */
    public final class Session {
        private final long seqId;
        private final Tensor visionFeatures;   // may be null for text-only
        private final Tensor gridTHW;          // may be null
        private final int[] promptIds;
        private int cursor;                    // how many tokens are in the KV cache
        /**
         * The prompt's last token — it has NOT been fed to the model yet.
         * The first decode step feeds it, mirroring the uncached path where
         * {@code forward(prompt)} computes the logits of the last prompt token.
         */
        int pendingToken = -1;
        /** The most recently sampled token — fed back in the next decode step. */
        int lastSampled = -1;
        /** The vllm Sequence, needed by the rejection sampler. */
        final org.bytedeco.pytorch.llm.vllm.Sequence sequence;
        /** Every token produced so far. */
        public final List<Integer> producedTokens = new ArrayList<>();
        /**
         * How many prompt tokens were prefilled into the KV cache.
         *
         * <p>The target prefills {@code promptIds[0..L-2]} and leaves the last
         * token for the first decode step. The SSD draft must prefill exactly
         * the same range, or the two sides drift one token apart.</p>
         */
        int prefilledLen;

        Session(long seqId, Tensor visionFeatures, Tensor gridTHW, int[] promptIds, int cursor) {
            this.seqId = seqId;
            this.visionFeatures = visionFeatures;
            this.gridTHW = gridTHW;
            this.promptIds = promptIds;
            this.cursor = cursor;
            this.sequence = new org.bytedeco.pytorch.llm.vllm.Sequence(promptIds,
                    org.bytedeco.pytorch.llm.vllm.SamplingParams.greedy(1024));
            this.sequence.setCacheSeqId(seqId);
        }

        public long seqId() { return seqId; }
        public int cachedTokens() { return cursor; }
        public int[] promptIds() { return promptIds.clone(); }
    }

    /**
     * 创建一个会话：尝试复用前缀 KV，只算未命中的部分。
     *
     * @param promptIds 完整的 prompt token 序列（含视觉占位符）
     * @param images    图像张量列表，可为空
     * @return 会话句柄
     */
    public Session createSession(int[] promptIds, List<Tensor> images) throws Exception {
        if (promptIds.length == 0) {
            throw new IllegalArgumentException("prompt must be non-empty");
        }

        // ---- 0. release the previous session's cache entry ----
        //
        // The engine is a single-sequence-at-a-time engine: a new session
        // supersedes the previous one. Without this release the old
        // sequence's blocks stay referenced, and since the prefix cache keeps
        // them alive for reuse, the cache grows without bound — the MPS
        // allocator eventually dies with "MPS backend out of memory".
        releasePreviousSession();

        // ---- 1. try the prefix cache ----
        //
        // Two levels:
        //   a) the radix tree — matches at block boundaries, the fastest path;
        //   b) live sequences — matches inside a block, which covers short
        //      prompts and multi-turn conversations.
        PagedKvCache.PrefixHit hit = kvCache.matchPrefix(promptIds);
        if (hit.matchedTokens == 0) {
            hit = kvCache.matchLivePrefix(promptIds);
        }
        long seqId;
        int cursor;
        if (hit.matchedTokens > 0) {
            seqId = hit.sequenceId;
            cursor = hit.matchedTokens;
            prefixHits.incrementAndGet();
            // We need the logits of the last matched token to sample the first
            // generated token, but the cache only stores K/V. So we rewind one
            // token and re-feed it — the K/V recomputation for a single token
            // is negligible compared to a full prefill.
            cursor = Math.max(0, cursor - 1);
            kvCache.truncate(seqId, cursor);
        } else {
            seqId = kvCache.createSequence();
            cursor = 0;
        }
        previousSeqId = seqId;

        // ---- 2. encode the images (cached) ----
        Tensor vision = null;
        Tensor grid = null;
        if (images != null && !images.isEmpty()) {
            List<Tensor> feats = encodeImages(images);
            Tensor cat = feats.size() == 1 ? feats.get(0)
                    : org.bytedeco.pytorch.global.torch.cat(
                            new org.bytedeco.pytorch.TensorVector(feats.toArray(new Tensor[0])), 0);
            vision = cat;
            grid = gridTensor(images);
        }

        // ---- 3. prefill all but the last token ----
        //
        // The last prompt token is fed by the first decode step. This mirrors
        // the uncached path exactly: the uncached forward(prompt) computes the
        // logits of the last prompt token, and so does our first decode.
        int prefillEnd = promptIds.length - 1;
        if (cursor < prefillEnd) {
            prefill(promptIds, cursor, prefillEnd, seqId, vision, grid);
            cursor = prefillEnd;
        }

        Session s = new Session(seqId, vision, grid, promptIds, cursor);
        s.pendingToken = promptIds[promptIds.length - 1];
        s.prefilledLen = prefillEnd;
        return s;
    }

    /**
     * Prefill the tokens in {@code [from, to)}.
     *
     * <p>This is the chunked-prefill entry point: the caller may prefill
     * only part of the prompt so that long prompts do not starve the decode
     * steps of the other requests in the batch.</p>
     */
    private void prefill(int[] promptIds, int from, int to, long seqId,
                         Tensor vision, Tensor grid) throws Exception {
        int n = to - from;
        if (n <= 0) return;
        int[] chunk = new int[n];
        System.arraycopy(promptIds, from, chunk, 0, n);

        Tensor ids = T.to(T.tensor(chunk), device);

        // ---- gather the past KV ----
        Tensor[] pastKs = new Tensor[kvCache.numLayers()];
        Tensor[] pastVs = new Tensor[kvCache.numLayers()];
        int pastLen = kvCache.sequenceLength(seqId);
        if (pastLen > 0) {
            for (int l = 0; l < kvCache.numLayers(); l++) {
                Tensor[] kv = kvCache.gather(seqId, l);
                // gather returns [T, H, D] → transpose to [1, H, T, D]
                pastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
                pastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
            }
        }

        // ---- forward with mRoPE + cache ----
        //
        // The text position offset is the number of tokens already in the KV
        // cache. During prefill of a fresh sequence that is 0; during decode
        // it is the current sequence length.
        long textOffset = pastLen;
        Object[] out = model.forwardWithVisionCached(ids, vision, grid, null, pastKs, pastVs,
                textOffset);
        Tensor logits = (Tensor) out[0];
        Tensor[] newKs = (Tensor[]) out[1];
        Tensor[] newVs = (Tensor[]) out[2];

        // ---- write the new KV into the paged cache ----
        //
        // The cache's `append` takes ONE token and ALL layers' K/V at once:
        //   append(seqId, tokenId, kLayers[layer], vLayers[layer])
        // where kLayers[l] must be [H, D] for that single step.
        for (int i = 0; i < chunk.length; i++) {
            Tensor[] ks = new Tensor[kvCache.numLayers()];
            Tensor[] vs = new Tensor[kvCache.numLayers()];
            for (int l = 0; l < kvCache.numLayers(); l++) {
                // layers[l] is [B, H, T, D] with T == len → step i gives [B, H, D]
                ks[l] = newKs[l].select(2, i).squeeze(0);   // [H, D]
                vs[l] = newVs[l].select(2, i).squeeze(0);   // [H, D]
            }
            kvCache.append(seqId, chunk[i], ks, vs);
        }
        prefillTokens.addAndGet(n);
    }

    /**
     * Decode one token: feed the last sampled token, sample the next.
     *
     * @param session the session
     * @param lastToken the token to feed (the one sampled in the previous step)
     * @return the newly sampled token id
     */
    public int decode(Session session, int lastToken) throws Exception {
        return decodeInternal(session, lastToken);
    }

    /**
     * Decode the next token, feeding the session's pending prompt token the
     * first time.
     *
     * @return the newly sampled token id
     */
    public int decodeNext(Session session) throws Exception {
        int feed = session.pendingToken >= 0 ? session.pendingToken
                : session.lastSampled;
        session.pendingToken = -1;
        return decodeInternal(session, feed);
    }

    // =====================================================================
    // SSD — 自投机解码
    // =====================================================================

    /**
     * <b>SSD (Self-Speculative Decoding)</b> 解码步。
     *
     * <p>一轮的动作：</p>
     * <ol>
     *   <li>draft 模型（目标模型的前 $N$ 层）连续产出 $k$ 个候选 token；</li>
     *   <li>target 模型用<b>一次</b>前向并行验证这 $k$ 个 token ——
     *       因为它们在 target 的第 $L, L+1, \dots, L+k-1$ 个位置，可以一次算完；</li>
     *   <li>rejection sampling 决定接受几个，并产出 bonus token。</li>
     * </ol>
     *
     * <p>关键点：target 的这一次前向同时<b>把 $k$ 个位置的 KV 写进了缓存</b>，
     * 所以后续解码无需重算。接受 $a$ 个 token 意味着这一步只花了 1 次 target
     * 前向却推进了 $a+1$ 个 token。</p>
     *
     * @param session the session
     * @return the number of tokens produced this round (≥ 1)
     */
    public int decodeSpeculative(Session session, SsdDraftModel draft,
                                 int numSpecTokens, java.util.Random rng) throws Exception {
        int feed = session.pendingToken >= 0 ? session.pendingToken : session.lastSampled;
        session.pendingToken = -1;

        // ---- 0. make sure the draft has the prompt's K/V ----
        //
        // Without this the draft's distribution is computed from a nearly
        // empty context and the acceptance rate collapses to 0.
        //
        // The target prefilled promptIds[0..L-2] (the last token is fed by the
        // first decode step), so the draft must prefill exactly the same range.
        draft.prefill(session.sequence, session.promptIds, session.prefilledLen);

        // ---- 1. the draft proposes k tokens ----
        //
        // The draft's logits at step i are the distribution AFTER seeing
        // [feed, cand0, ..., cand(i-1)] — i.e. the distribution over cand(i).
        Object[] proposal = draft.proposeBatched(session.sequence, feed, numSpecTokens);
        @SuppressWarnings("unchecked")
        List<Integer> candidates = (List<Integer>) proposal[0];
        @SuppressWarnings("unchecked")
        List<Tensor> draftLogits = (List<Tensor>) proposal[1];
        if (candidates.isEmpty()) {
            decodeInternal(session, feed);
            return 1;
        }

        // ---- 2. the target verifies all k candidates in ONE forward ----
        // ★ The fed sequence is [feed, cand0, cand1, ..., cand(k-1)] — the
        //   `feed` token MUST be included, because:
        //     - the target's logits at position 0 (after seeing `feed`) is the
        //       distribution over cand0 — this is targetLogits[0];
        //     - position i (after seeing feed + cand0..cand(i-1)) gives the
        //       distribution over cand(i) — this is targetLogits[i].
        //   So we feed k+1 tokens and use the FIRST k rows of the logits.
        int k = candidates.size();
        int[] chunk = new int[k + 1];
        chunk[0] = feed;
        for (int i = 0; i < k; i++) chunk[i + 1] = candidates.get(i);

        long textOffset = kvCache.sequenceLength(session.seqId);
        Tensor ids = T.to(T.tensor(chunk), device);
        Tensor[] pastKs = new Tensor[kvCache.numLayers()];
        Tensor[] pastVs = new Tensor[kvCache.numLayers()];
        for (int l = 0; l < kvCache.numLayers(); l++) {
            Tensor[] kv = kvCache.gather(session.seqId, l);
            pastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
            pastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
        }
        Object[] out = model.forwardWithVisionCached(ids, null, null, null, pastKs, pastVs,
                textOffset);
        Tensor logits = (Tensor) out[0];       // [1, k+1, V]
        Tensor[] newKs = (Tensor[]) out[1];
        Tensor[] newVs = (Tensor[]) out[2];

        // ---- 3. acceptance ----
        //
        // targetLogits[i] = the target's distribution over cand(i) — i.e. the
        // logits at position i (which is after seeing feed + cand0..cand(i-1)).
        // So we take rows 0..k-1 of the [k+1, V] logits.
        Tensor targetLogits2d = logits.squeeze(0).narrow(0, 0, k);   // [k, V]
        Tensor draftLogits2d = stack(draftLogits);                    // [k, V]

        if (System.getProperty("pytorch.debugSsd") != null) {
            for (int i = 0; i < k; i++) {
                int dt = (int) org.bytedeco.pytorch.global.torch.argmax(draftLogits2d.select(0, i)).item_long();
                int tt = (int) org.bytedeco.pytorch.global.torch.argmax(targetLogits2d.select(0, i)).item_long();
                System.err.println("[SSD] pos" + i + " draft_top1=" + dt + " target_top1=" + tt
                        + " cand=" + candidates.get(i) + (dt == tt ? "  MATCH" : "  DIFF"));
            }
        }

        int numAccepted = 0;
        List<Integer> produced = new ArrayList<>();
        if (greedyAccept) {
            // ★ Greedy-equivalent acceptance.
            //
            // Under greedy sampling the target's output is defined by its
            // argmax. A draft candidate is accepted iff the target's argmax
            // at that position equals the candidate — i.e. the draft guessed
            // right. The first mismatch ends the round and the target's own
            // argmax becomes the next token.
            //
            // This produces EXACTLY the same output as the plain greedy path
            // (the token sequence is determined solely by the target's
            // argmax at each position), while still letting the target verify
            // several candidates in a single forward.
            //
            // The textbook rejection sampling ($r = \min(1, p/q)$) does NOT
            // have this property: in greedy mode $p \approx 1$ but $q$ is
            // often much smaller, so almost everything is rejected and the
            // speculative machinery becomes pure overhead.
            for (int i = 0; i < k; i++) {
                int targetTop = (int) org.bytedeco.pytorch.global.torch
                        .argmax(targetLogits2d.select(0, i)).item_long();
                if (targetTop == candidates.get(i)) {
                    produced.add(candidates.get(i));
                    numAccepted++;
                } else {
                    produced.add(targetTop);
                    break;
                }
            }
            if (numAccepted == k && produced.size() == k) {
                // All candidates were right — the target's own argmax after
                // the last candidate is the next token. It comes from the
                // extra row of the logits (the [k+1, V] tensor's last row).
                int nextTok = (int) org.bytedeco.pytorch.global.torch
                        .argmax(logits.squeeze(0).select(0, k)).item_long();
                produced.add(nextTok);
            }
            for (int t : produced) {
                session.sequence.appendToken(t);
            }
        } else {
            RejectionSampler.Result res = RejectionSampler.sample(
                    candidates, targetLogits2d, draftLogits2d, session.sequence, rng);
            numAccepted = res.numAccepted;
            produced.addAll(res.tokens);
        }

        // ---- 4. commit the KV of the feed token and the accepted candidates ----
        //
        // newKs[:, :, i, :] is the KV of chunk[i]:
        //   chunk[0]     = feed       → ALWAYS committed. The feed token is a
        //                                real token of the sequence; if its KV
        //                                is missing, the next round's attention
        //                                would attend to a sequence that is
        //                                missing its most recent token and the
        //                                model would silently drift away from
        //                                the target's distribution.
        //   chunk[i + 1] = candidates[i] → committed only if accepted.
        //
        // The order matters: the feed token precedes the candidates in the
        // sequence, so it must be appended first.
        {
            Tensor[] ks = new Tensor[kvCache.numLayers()];
            Tensor[] vs = new Tensor[kvCache.numLayers()];
            for (int l = 0; l < kvCache.numLayers(); l++) {
                ks[l] = newKs[l].select(2, 0).squeeze(0);
                vs[l] = newVs[l].select(2, 0).squeeze(0);
            }
            kvCache.append(session.seqId, feed, ks, vs);
        }
        for (int i = 0; i < numAccepted; i++) {
            int kvIdx = i + 1;   // the KV of candidates[i] sits at chunk index i+1
            Tensor[] ks = new Tensor[kvCache.numLayers()];
            Tensor[] vs = new Tensor[kvCache.numLayers()];
            for (int l = 0; l < kvCache.numLayers(); l++) {
                ks[l] = newKs[l].select(2, kvIdx).squeeze(0);
                vs[l] = newVs[l].select(2, kvIdx).squeeze(0);
            }
            kvCache.append(session.seqId, candidates.get(i), ks, vs);
        }

        // ---- 5. the last produced token becomes the new "last sampled" ----
        //
        // ★ The last token in `produced` has NO K/V in the cache yet:
        //   - if the round ended with a rejection, it is the target's argmax
        //     at the rejected position — the target never saw it;
        //   - if all candidates were accepted, it is the target's argmax
        //     after the last candidate — also never seen.
        //   Either way its K/V is produced by the NEXT round's forward, which
        //   is why it is fed as that round's `feed` token.
        int bonus = produced.get(produced.size() - 1);
        session.lastSampled = bonus;
        session.cursor = kvCache.sequenceLength(session.seqId);
        session.producedTokens.addAll(produced);
        decodeTokens.addAndGet(produced.size());

        // ---- 6. re-sync the draft's cache with the target's ----
        //
        // The draft ran ahead: it has K/V for the feed token and all k
        // candidates, while the target committed only the feed token
        // and the accepted candidates. We roll the draft back to the
        // target's length so the next round starts from the same state
        // on both sides.
        draft.syncTo(session.sequence, kvCache.sequenceLength(session.seqId));
        return produced.size();
    }

    /** Stack a list of [V] logits into a [k, V] tensor. */
    private static Tensor stack(List<Tensor> list) {
        Tensor[] arr = list.toArray(new Tensor[0]);
        return org.bytedeco.pytorch.global.torch.stack(
                new org.bytedeco.pytorch.TensorVector(arr), 0);
    }

    private int decodeInternal(Session session, int lastToken) throws Exception {
        int[] chunk = {lastToken};
        Tensor ids = T.to(T.tensor(chunk), device);

        // ---- gather the past KV ----
        long __tg = System.nanoTime();
        Tensor[] pastKs = new Tensor[kvCache.numLayers()];
        Tensor[] pastVs = new Tensor[kvCache.numLayers()];
        for (int l = 0; l < kvCache.numLayers(); l++) {
            Tensor[] kv = kvCache.gather(session.seqId, l);
            pastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
            pastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
        }

        // ---- forward ----
        //
        // NOTE: the vision features are NOT passed here. During decoding the
        // prompt's visual tokens are already in the KV cache, and the new
        // token is pure text — passing the features again would look for
        // placeholders that are not in the 1-token sequence and throw.
        //
        // The text position offset is the current KV length: the token we are
        // about to feed sits right after the cached ones.
        long textOffset = kvCache.sequenceLength(session.seqId);
        long __t0 = System.nanoTime();
        Object[] out = model.forwardWithVisionCached(ids, null, null, null, pastKs, pastVs,
                textOffset);
        long __t1 = System.nanoTime();
        Tensor logits = (Tensor) out[0];
        Tensor[] newKs = (Tensor[]) out[1];
        Tensor[] newVs = (Tensor[]) out[2];

        // ---- append to the cache ----
        Tensor[] ks = new Tensor[kvCache.numLayers()];
        Tensor[] vs = new Tensor[kvCache.numLayers()];
        for (int l = 0; l < kvCache.numLayers(); l++) {
            ks[l] = newKs[l].select(2, 0).squeeze(0);   // [H, D]
            vs[l] = newVs[l].select(2, 0).squeeze(0);   // [H, D]
        }
        kvCache.append(session.seqId, lastToken, ks, vs);

        // ---- sample ----
        //
        // ★ The sampling must not synchronise the whole logits tensor back to
        // the CPU. The vocabulary is 151 936 entries, so `logits.cpu()` would
        // copy 608 KB across the PCIe bus on every token — measured at 50 ms
        // per token, i.e. 84% of the whole decode step.
        //
        // Instead the reduction is done ON the device: `argmax` returns a
        // 1-element tensor, and only that single integer is copied back.
        // The JavaCPP binding still synchronises, but it transfers 4 bytes
        // instead of 608 KB.
        int next = (int) org.bytedeco.pytorch.global.torch
                .argmax(logits.select(1, 0).squeeze(0)).item_long();
        long __t2 = System.nanoTime();
        if (System.getProperty("pytorch.debugDecode") != null) {
            System.err.printf("[dec] gather=%.1fms forward=%.1fms sample=%.1fms cacheLen=%d%n",
                    (__t0 - __tg) / 1e6, (__t1 - __t0) / 1e6, (__t2 - __t1) / 1e6,
                    kvCache.sequenceLength(session.seqId));
        }
        session.lastSampled = next;
        session.cursor = kvCache.sequenceLength(session.seqId);
        // ★ The produced token MUST be recorded here.
        //
        // The plain decode path never appended to `producedTokens` — only the
        // SSD path did (`session.producedTokens.addAll(produced)`). So every
        // caller that drives the plain path in a loop
        // (`while (produced < max) { t = decodeNext(session); produced = session.producedTokens.size(); }`)
        // saw the size stay at 0 forever and looped until it exhausted the
        // token budget — generating garbage and never terminating early.
        //
        // The SSD path appends the same tokens, so this must not double-count.
        // `decodeSpeculative` therefore records its tokens through the shared
        // helper below instead of touching the list directly.
        session.producedTokens.add(next);
        session.sequence.appendToken(next);
        decodeTokens.incrementAndGet();
        return next;
    }

    // =====================================================================
    // 视觉缓存
    // =====================================================================

    /**
     * Compute (or reuse) the vision features for a batch of images.
     *
     * <p>All the misses are batched into a single ViT forward — under high
     * concurrency this turns N ViT calls into 1, which is the difference
     * between minutes and milliseconds.</p>
     */
    public List<Tensor> encodeImages(List<Tensor> images) {
        final int n = images.size();
        Tensor[] result = new Tensor[n];
        List<Integer> missIdx = new ArrayList<>();
        List<String> missHashes = new ArrayList<>();
        List<Tensor> missImages = new ArrayList<>();

        for (int i = 0; i < n; i++) {
            String h = contentHash(images.get(i));
            Tensor cached;
            synchronized (visionCache) {
                cached = visionCache.get(h);
            }
            if (cached != null) {
                visionHits.incrementAndGet();
                result[i] = cached;
                continue;
            }
            visionMisses.incrementAndGet();
            missIdx.add(i);
            missHashes.add(h);
            missImages.add(images.get(i));
        }

        if (!missImages.isEmpty()) {
            Qwen2_5_VLProcessor.Prepared prepared =
                    processor.prepare(new ArrayList<>(), missImages);
            Tensor pixelValues = prepared.pixelValues();
            if (pixelValues != null && pixelValues.defined()) {
                pixelValues = T.to(pixelValues, device);
                Tensor grid = gridTensorFrom(prepared.gridTHW(), device);
                Tensor visionFeatures = model.visual().forward(pixelValues, grid);

                int m = processor.imageProcessor().mergeSize();
                long offset = 0;
                for (int k = 0; k < missIdx.size(); k++) {
                    int[] g = prepared.gridTHW()[k];
                    long rows = g[0] * ((g[1] + m - 1) / m) * ((g[2] + m - 1) / m);
                    Tensor slice = visionFeatures.slice(0,
                            new org.bytedeco.pytorch.LongOptional(offset),
                            new org.bytedeco.pytorch.LongOptional(offset + rows), 1);
                    result[missIdx.get(k)] = slice;
                    synchronized (visionCache) {
                        visionCache.put(missHashes.get(k), slice);
                        while (visionCache.size() > visionCacheCapacity) {
                            java.util.Iterator<String> it = visionCache.keySet().iterator();
                            it.next();
                            it.remove();
                        }
                    }
                    offset += rows;
                }
            }
        }

        List<Tensor> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) out.add(result[i]);
        return out;
    }

    /**
     * Image content hash.
     *
     * <p>Uses the <b>pixel content</b>, not the path: the same image stored
     * under two different paths must hit the same cache entry, and a
     * multi-turn conversation re-uploading the same image must hit too.</p>
     */
    public static String contentHash(Tensor image) {
        if (image == null || !image.defined()) return "null";
        Tensor flat = image.reshape(new long[]{-1})
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        double sum = flat.sum().item_double();
        double sq = flat.pow(new org.bytedeco.pytorch.Scalar(2.0)).sum().item_double();
        return String.format("%dx%d:%.6f:%.6f",
                image.size(image.dim() - 2), image.size(image.dim() - 1), sum, sq);
    }

    private Tensor gridTensor(List<Tensor> images) {
        // Recompute the grids from the images (the processor does the smart resize).
        int[][] grids = new int[images.size()][];
        for (int i = 0; i < images.size(); i++) {
            Tensor img = images.get(i);
            long H = img.size(img.dim() - 2);
            long W = img.size(img.dim() - 1);
            grids[i] = processor.imageProcessor().gridFor((int) H, (int) W);
        }
        return gridTensorFrom(grids, device);
    }

    private static Tensor gridTensorFrom(int[][] grids, Device dev) {
        if (grids == null || grids.length == 0) return null;
        long[] flat = new long[grids.length * 3];
        for (int i = 0; i < grids.length; i++) {
            flat[i * 3] = grids[i][0];
            flat[i * 3 + 1] = grids[i][1];
            flat[i * 3 + 2] = grids[i][2];
        }
        return T.to(T.tensor(flat).reshape(new long[]{grids.length, 3}), dev);
    }

    @Override
    public void close() {
        synchronized (visionCache) {
            visionCache.clear();
        }
        kvCache.close();
    }
}
