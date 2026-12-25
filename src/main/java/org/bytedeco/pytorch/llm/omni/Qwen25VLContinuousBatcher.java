package org.bytedeco.pytorch.llm.omni;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.kvcache.PagedKvCache;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.SequenceStatus;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>连续批处理 (continuous batching)</b> engine for Qwen2.5-VL.
 *
 * <h2>为什么需要它</h2>
 * <p>A static batch (all requests finish together) wastes most of the GPU:
 * a short request waits for the longest one. Continuous batching instead
 * admits a new request as soon as a slot frees up, so the batch size
 * adapts to the actual load. At 10k+ concurrent requests this is the
 * difference between 10% and 90% GPU utilisation.</p>
 *
 * <h2>变长注意力</h2>
 * <p>In a continuous batch the sequences have <b>different lengths</b>. The
 * attention therefore needs a per-row causal mask and a per-row RoPE offset.
 * {@link org.bytedeco.pytorch.llm.attention.PagedAttention} already
 * implements exactly that: {@code buildMask} vectorises the variable-length
 * mask, and the attention layer forwards {@code pastLens} down to it.</p>
 *
 * <h2>前缀缓存</h2>
 * <p>The scheduler's {@link Scheduler.PrefixCacheLookup} hook is wired to the
 * paged cache's radix tree, so a request that shares a prefix with an
 * in-flight request skips the shared part entirely.</p>
 */
public final class Qwen25VLContinuousBatcher implements AutoCloseable {

    private final Qwen2_5_VLForConditionalGeneration model;
    private final Qwen2_5_VLProcessor processor;
    private final Device device;
    private final PagedKvCache kvCache;
    private final Scheduler scheduler;
    private final Qwen25VLMultimodalEngine visionEngine;

    /** Per-request state: the vision features and the grid. */
    private static final class Req {
        Tensor visionFeatures;
        Tensor gridTHW;
    }

    private final Map<Long, Req> requests = new HashMap<>();

    /** Cumulative metrics. */
    private long totalPrefillTokens = 0;
    private long totalDecodeTokens = 0;
    private long totalSteps = 0;

    public Qwen25VLContinuousBatcher(Qwen2_5_VLForConditionalGeneration model,
                                     Qwen2_5_VLProcessor processor, Device device,
                                     int numLayers, int numHeads, int headDim,
                                     int blockSize, int maxBlocks, Scheduler scheduler) {
        this.model = model;
        this.processor = processor;
        this.device = device;
        this.scheduler = scheduler;
        this.visionEngine = new Qwen25VLMultimodalEngine(model, processor, device, 0);
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.BFloat16);
        if (device != null) {
            opts = opts.device(new org.bytedeco.pytorch.DeviceOptional(device));
        }
        this.kvCache = new PagedKvCache(numLayers, numHeads, headDim, blockSize, maxBlocks, opts);
    }

    public PagedKvCache kvCache() { return kvCache; }
    public Scheduler scheduler() { return scheduler; }
    public long totalPrefillTokens() { return totalPrefillTokens; }
    public long totalDecodeTokens() { return totalDecodeTokens; }
    public long totalSteps() { return totalSteps; }

    /**
     * Submit a request.
     *
     * @param seq        the sequence (its prompt tokens must be set)
     * @param images     the images for this request (may be empty)
     * @return the cache sequence id
     */
    public long submit(Sequence seq, List<Tensor> images) throws Exception {
        long cacheSeqId = kvCache.createSequence();
        seq.setCacheSeqId(cacheSeqId);

        Req r = new Req();
        if (images != null && !images.isEmpty()) {
            java.util.List<Tensor> feats = visionEngine.encodeImages(images);
            if (!feats.isEmpty()) {
                r.visionFeatures = feats.size() == 1 ? feats.get(0)
                        : org.bytedeco.pytorch.global.torch.cat(
                                new org.bytedeco.pytorch.TensorVector(
                                        feats.toArray(new Tensor[0])), 0);
            }
            Qwen2_5_VLProcessor.Prepared prepared = processor.prepare(
                    new java.util.ArrayList<>(), images);
            r.gridTHW = Qwen25VLMultimodalEngine.gridTensor(prepared.gridTHW(), device);
        }
        requests.put(seq.requestId(), r);

        // ---- try the prefix cache ----
        //
        // NOTE: the scheduler also performs a prefix lookup of its own (via
        // `PrefixCacheLookup`). We must NOT set `numComputedTokens` here as
        // well, or the two mechanisms would double-count the same prefix
        // and the sequence would skip tokens.
        //
        // The radix tree only matches at *block* boundaries, so for the short
        // prompts of a typical request it usually misses. The live-sequence
        // matcher (`matchLivePrefix`) covers the in-block case and is what
        // makes multi-turn conversations fast.
        int[] ids = seq.promptTokenIds();
        PagedKvCache.PrefixHit hit = kvCache.matchPrefix(ids);
        if (hit.matchedTokens == 0) {
            hit = kvCache.matchLivePrefix(ids);
        }
        if (hit.matchedTokens > 0) {
            kvCache.releaseSequence(cacheSeqId);
            cacheSeqId = hit.sequenceId;
            seq.setCacheSeqId(cacheSeqId);
            seq.setPrefixHitTokens(hit.matchedTokens);
            // ★ The KV cache already holds `hit.matchedTokens` tokens for this
            //   sequence, so `numComputedTokens` MUST reflect that — otherwise
            //   the scheduler would prefill the prompt from scratch and the
            //   cached K/V would be prepended to a duplicate prefix.
            seq.setNumComputedTokens(hit.matchedTokens);
        }
        scheduler.add(seq);
        return cacheSeqId;
    }

    /**
     * Run one continuous-batching step.
     *
     * <p>Prefill and decode requests are batched together: the prefill rows
     * contribute their prompt tokens, the decode rows contribute one token.
     * All rows go through a single forward — that is the whole point.</p>
     *
     * @return the number of sequences advanced
     */
    public int step() throws Exception {
        // ---- 1. ask the scheduler what to do this step ----
        //
        // The scheduler owns the admission policy (FCFS / priority), the
        // token budget, the chunked-prefill accounting and the finished-list
        // bookkeeping. Calling it — instead of reading `running()` directly —
        // is what makes this a *continuous* batcher: a request that finishes
        // frees its slot immediately and a waiting request joins the very
        // next step.
        org.bytedeco.pytorch.llm.vllm.scheduler.SchedulerOutput sched =
                scheduler.schedule();
        List<Sequence> prefill = sched.prefillSeqs;
        List<Sequence> decode = sched.decodeSeqs;
        if (prefill.isEmpty() && decode.isEmpty()) return 0;

        // ---- 2. build the padded batch ----
        List<Sequence> all = new ArrayList<>(prefill);
        all.addAll(decode);
        int B = all.size();

        int[] rowLens = new int[B];
        long[] rowOffsets = new long[B];
        long[] pastLens = new long[B];
        boolean[] isPrefillRow = new boolean[B];
        long[][] inputIds = new long[B][];
        int maxT = 1;

        for (int i = 0; i < B; i++) {
            Sequence s = all.get(i);
            // ★ Whether a row is a prefill row or a decode row MUST be decided
            //   by which list the scheduler put it in — NOT by
            //   `isPrefillDone()`.
            //
            //   The scheduler advances `numComputedTokens` *inside*
            //   `schedule()` (upstream vLLM v1 does the same in
            //   `_update_after_schedule`), so by the time we look at the
            //   sequence, `isPrefillDone()` is already true for a prefill row
            //   whose chunk completed the prompt. Using it would misclassify
            //   the final prefill chunk as a decode step.
            boolean prefillRow = prefill.contains(s);
            isPrefillRow[i] = prefillRow;
            int[] toks;
            int start;
            if (prefillRow) {
                // A prefill row contributes the next chunk of the prompt.
                //
                // ★ The chunk's start offset lives in `prefillStartOffset`
                //   (the scheduler advanced `numComputedTokens` past it).
                start = s.prefillStartOffset();
                int end = Math.min(s.promptLen(), start + s.prefillChunkSize());
                toks = new int[Math.max(0, end - start)];
                if (toks.length == 0) {
                    int last = Math.max(0, s.promptLen() - 1);
                    toks = new int[]{s.promptTokenIds()[last]};
                    start = last;
                } else {
                    System.arraycopy(s.promptTokenIds(), start, toks, 0, toks.length);
                }
            } else {
                // A decode row contributes exactly one token: the last token
                // that was sampled in the previous step.
                toks = new int[]{s.lastOutputToken()};
                start = -1;   // resolved below from the KV cache
            }
            rowLens[i] = toks.length;
            // ★ The RoPE offset of a prefill row is the chunk's start offset
            //   — the number of prompt tokens that were computed *before*
            //   this chunk.
            //
            //   The scheduler advances `numComputedTokens` to the end of the
            //   chunk inside `schedule()` (upstream vLLM v1 does the same in
            //   `_update_after_schedule`), so `numComputedTokens` is already
            //   the *end* of the chunk. Using it here would shift every
            //   position of the chunk forward by its own length — the model
            //   would attend to the wrong positions and generate garbage.
            if (prefillRow) {
                rowOffsets[i] = start;
            }
            long[] row = new long[toks.length];
            for (int t = 0; t < toks.length; t++) row[t] = toks[t];
            inputIds[i] = row;
            maxT = Math.max(maxT, toks.length);
        }

        // ---- 3. the padded token matrix ----
        long[][] padded = new long[B][maxT];
        for (int i = 0; i < B; i++) {
            System.arraycopy(inputIds[i], 0, padded[i], 0, inputIds[i].length);
        }

        // ---- 4. the vision features for the rows that have them ----
        // Only the prefill rows can contain vision placeholders; the decode
        // rows are pure text.
        Tensor batchVision = null;
        Tensor batchGrid = null;
        {
            java.util.List<Tensor> vis = new ArrayList<>();
            java.util.List<int[]> grids = new ArrayList<>();
            for (int i = 0; i < B; i++) {
                Sequence s = all.get(i);
                Req r = requests.get(s.requestId());
                if (r != null && r.visionFeatures != null && !s.isPrefillDone()) {
                    vis.add(r.visionFeatures);
                    Tensor g = r.gridTHW;
                    int[] gg = new int[3];
                    if (g != null && g.defined()) {
                        // The grid is tiny — a CPU read-back is cheap.
                        long[] vals = T.toLongArray(g.reshape(new long[]{-1}).cpu());
                        for (int k = 0; k < 3 && k < vals.length; k++) gg[k] = (int) vals[k];
                    }
                    grids.add(gg);
                }
            }
            if (!vis.isEmpty()) {
                if (vis.size() == 1) {
                    batchVision = vis.get(0);
                } else {
                    batchVision = org.bytedeco.pytorch.global.torch.cat(
                            new org.bytedeco.pytorch.TensorVector(
                                    vis.toArray(new Tensor[0])), 0);
                }
                long[] flat = new long[grids.size() * 3];
                for (int i = 0; i < grids.size(); i++) {
                    flat[i * 3] = grids.get(i)[0];
                    flat[i * 3 + 1] = grids.get(i)[1];
                    flat[i * 3 + 2] = grids.get(i)[2];
                }
                batchGrid = T.to(T.tensor(flat).reshape(new long[]{grids.size(), 3}), device);
            }
        }

        // ---- 5. gather the past KV, padded to the max history ----
        int numLayers = kvCache.numLayers();
        long[] cacheIds = new long[B];
        long maxPast = 0;
        for (int i = 0; i < B; i++) {
            cacheIds[i] = all.get(i).cacheSeqId();
            long len = kvCache.sequenceLength(cacheIds[i]);
            pastLens[i] = len;
            maxPast = Math.max(maxPast, len);
            // The RoPE offset of a row is the number of tokens already cached.
            //
            // For a decode row that is simply the cache length (the token being
            // fed sits right after the cached ones).
            //
            // For a prefill row it is the chunk's start offset — the number of
            // prompt tokens that were computed *before* this chunk. The
            // scheduler already advanced `numComputedTokens` past the chunk,
            // so using that would shift every position by the chunk length.
            if (!isPrefillRow[i]) {
                rowOffsets[i] = len;
            }
        }
        Tensor[] pastKs = new Tensor[numLayers];
        Tensor[] pastVs = new Tensor[numLayers];
        if (maxPast > 0) {
            for (int l = 0; l < numLayers; l++) {
                pastKs[l] = gatherBatched(cacheIds, l, maxPast, 0);
                pastVs[l] = gatherBatched(cacheIds, l, maxPast, 1);
            }
        }

        // ---- 6. the batched forward ----
        Tensor idsTensor = T.to(
                org.bytedeco.pytorch.global.torch.tensor(padded).reshape(new long[]{B, maxT}),
                device);
        // Only the last position of each row is needed for the sampling.
        int[] rowLastPos = new int[B];
        for (int i = 0; i < B; i++) rowLastPos[i] = rowLens[i] - 1;
        Object[] out = model.forwardBatchWithVision(idsTensor, batchVision, batchGrid,
                rowOffsets, pastKs, pastVs, pastLens, rowLastPos);
        Tensor logits = (Tensor) out[0];      // [B, V]
        Tensor[] newKs = (Tensor[]) out[1];
        Tensor[] newVs = (Tensor[]) out[2];

        // ---- 7. write the KV back and sample ----
        for (int i = 0; i < B; i++) {
            Sequence s = all.get(i);
            int len = rowLens[i];
            for (int t = 0; t < len; t++) {
                Tensor[] ks = new Tensor[numLayers];
                Tensor[] vs = new Tensor[numLayers];
                for (int l = 0; l < numLayers; l++) {
                    // newKs[l] is [B, H, T, D].
                    //   select(0, i) → [H, T, D]   (the batch row)
                    //   select(1, t) → [H, D]      (the token within the row)
                    //
                    // ★ The second select must be on dim **1**, not dim 2.
                    //   After the first select the tensor is 3-D, so dim 2 is
                    //   the head dimension — selecting it produced a [H, T]
                    //   slice, which then failed to copy into the cache's
                    //   [H, D] slot with "the size of tensor a (128) must
                    //   match the size of tensor b (10)".
                    ks[l] = newKs[l].select(0, i).select(1, t);
                    vs[l] = newVs[l].select(0, i).select(1, t);
                }
                kvCache.append(cacheIds[i], (int) padded[i][t], ks, vs);
            }

            // ★ Sample ONLY when this row's chunk COMPLETED the prompt.
            //
            // The prefill row feeds the prompt's tokens; the logits at the
            // last position predict the token that follows the prompt — i.e.
            // the model's FIRST generated token.
            //
            // During a *chunked* prefill the prompt is not complete yet, so
            // there is nothing to sample: the "next token" would be a
            // continuation of the prompt, not a generated token. Sampling it
            // and appending it to the output would inject garbage into the
            // answer and feed it back on the next decode step as if it were
            // the model's own continuation.
            if (isPrefillRow[i]) {
                totalPrefillTokens += len;
                // The scheduler already advanced `numComputedTokens` to the end
                // of this chunk, so there is nothing to advance here — doing
                // it again would double-count and desynchronise the prefill
                // accounting (the sequence would think it had computed more
                // tokens than the KV cache actually holds).
                s.resetPrefillChunk();

                // Did this chunk finish the prompt?
                boolean promptComplete = s.numComputedTokens() >= s.promptLen();
                if (!promptComplete) {
                    // More chunks to come — no sampling yet.
                    continue;
                }
                // The prompt is fully prefilled → the logits at the last
                // position give the first generated token.
                Tensor row = logits.select(0, i);
                int next = (int) org.bytedeco.pytorch.global.torch.argmax(row).item_long();
                s.appendToken(next);
                totalDecodeTokens++;
                if (s.numOutputTokens() >= s.samplingParams().maxTokens) {
                    s.markFinished("length");
                    scheduler.abort(s);
                    kvCache.releaseSequence(cacheIds[i]);
                    requests.remove(s.requestId());
                }
                continue;
            }

            // ---- sample (decode row) ----
            Tensor row = logits.select(0, i);
            int next = (int) org.bytedeco.pytorch.global.torch.argmax(row).item_long();
            s.appendToken(next);
            totalDecodeTokens++;

            // ---- the finish condition ----
            if (s.numOutputTokens() >= s.samplingParams().maxTokens) {
                s.markFinished("length");
                scheduler.abort(s);
                kvCache.releaseSequence(cacheIds[i]);
                requests.remove(s.requestId());
            }
        }
        totalSteps++;
        return B;
    }

    /**
     * Gather the K/V of several sequences into one padded tensor.
     *
     * @return [B, H, maxPast, D]
     */
    private Tensor gatherBatched(long[] cacheIds, int layer, long maxPast) {
        return gatherBatched(cacheIds, layer, maxPast, 0);
    }

    /**
     * Gather the K/V of several sequences into one padded tensor.
     *
     * @param which 0 = K, 1 = V
     * @return [B, H, maxPast, D]
     */
    private Tensor gatherBatched(long[] cacheIds, int layer, long maxPast, int which) {
        int B = cacheIds.length;
        int H = kvCache.numHeads();
        int D = kvCache.headDim();
        List<Tensor> rows = new ArrayList<>();
        for (long id : cacheIds) {
            long len = kvCache.sequenceLength(id);
            if (len == 0) {
                rows.add(org.bytedeco.pytorch.global.torch.zeros(
                        new long[]{H, maxPast, D},
                        new org.bytedeco.pytorch.TensorOptions()
                                .device(new org.bytedeco.pytorch.DeviceOptional(device))
                                .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                        org.bytedeco.pytorch.global.torch.ScalarType.BFloat16))));
                continue;
            }
            Tensor[] kv = kvCache.gather(id, layer);
            // ★ `kv[0]` is the key and `kv[1]` is the value. The caller needs
            //   both, so the index is parameterised — hard-coding `kv[0]`
            //   made the *value* tensor carry the *key* data, which silently
            //   corrupted every decode step (the attention read K in place
            //   of V and produced garbage tokens).
            Tensor k = which == 0 ? kv[0] : kv[1];    // [len, H, D]
            // Pad to maxPast on the right — the attention mask hides the padding.
            Tensor pad = org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{maxPast - len, H, D},
                    new org.bytedeco.pytorch.TensorOptions()
                            .device(new org.bytedeco.pytorch.DeviceOptional(device))
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.BFloat16)));
            Tensor padded = org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(k, pad), 0);   // [maxPast, H, D]
            rows.add(padded.permute(1, 0, 2).unsqueeze(0));            // [1, H, maxPast, D]
        }
        Tensor stacked = org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(rows.toArray(new Tensor[0])), 0);
        return stacked;
    }

    @Override
    public void close() {
        kvCache.close();
    }
}
