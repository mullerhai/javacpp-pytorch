/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Cache for reference-model log-probabilities.
 *
 * <p>In DPO-style training the frozen reference model is evaluated on every
 * chosen/rejected pair, on every step. At 100B parameters the reference model
 * is as large as the policy, so holding it in memory doubles the footprint — and
 * for 1T-parameter runs it simply does not fit next to the optimizer state.
 *
 * <p>Two strategies are supported:
 * <ul>
 *   <li><b>Precompute</b> — the reference log-probs are computed once for the
 *       whole dataset and cached on disk. This is the default in TRL
 *       ({@code precompute_ref_log_probs}) and is the only viable option at
 *       trillion-parameter scale.</li>
 *   <li><b>Shared in-memory model</b> — one reference {@link Module} instance
 *       shared by every trainer in the process, so N trainers need one copy of
 *       the reference model instead of N.</li>
 * </ul>
 *
 * <p>The cache is keyed by the content hash of the input ids so that repeated
 * pairs across epochs are computed only once.
 */
public final class ReferenceModelCache implements AutoCloseable {

    /** Strategy for resolving reference log-probs. */
    public enum Mode {
        /** Compute on the fly from a resident reference model. */
        LIVE,
        /** Read from a precomputed in-memory map (dataset pre-pass). */
        PRECOMPUTED
    }

    private final Mode mode;
    private final Module liveReference;
    private final Map<String, Tensor> precomputed = new LinkedHashMap<>();
    private final int maxEntries;

    private long hits;
    private long misses;

    private ReferenceModelCache(Mode mode, Module liveReference, int maxEntries) {
        this.mode = mode;
        this.liveReference = liveReference;
        this.maxEntries = maxEntries;
    }

    /** A cache backed by a resident reference model. */
    public static ReferenceModelCache live(Module reference) {
        return new ReferenceModelCache(Mode.LIVE, reference, 0);
    }

    /** A cache that only serves precomputed values. */
    public static ReferenceModelCache precomputed() {
        return new ReferenceModelCache(Mode.PRECOMPUTED, null, Integer.MAX_VALUE);
    }

    /**
     * A cache that serves precomputed values when present and falls back to the
     * resident model otherwise. This is the recommended default: it degrades
     * gracefully when only part of the dataset has been precomputed.
     */
    public static ReferenceModelCache hybrid(Module reference, int maxEntries) {
        ReferenceModelCache c = new ReferenceModelCache(Mode.PRECOMPUTED, reference, maxEntries);
        return c;
    }

    public Mode mode() { return mode; }
    public Module liveReference() { return liveReference; }
    public long hits() { return hits; }
    public long misses() { return misses; }
    public int size() { return precomputed.size(); }

    /**
     * Stable key for a token-id tensor.
     *
     * <p>Hashes the raw bytes of the ids plus the attention mask so that two
     * identical pairs collide but a different mask does not.
     */
    public static String key(Tensor ids, Tensor mask) {
        StringBuilder sb = new StringBuilder();
        sb.append(ids.numel()).append(':');
        sb.append(hashIds(ids));
        if (mask != null && mask.defined()) {
            sb.append('|').append(hashIds(mask));
        }
        return sb.toString();
    }

    private static long hashIds(Tensor t) {
        try {
            // Round-trip through a contiguous float view would lose precision for
            // large ids, so hash the raw int64 values instead.
            long h = 1125899906842597L;
            long[] sizes = t.sizes().vec().get();
            long n = t.numel();
            for (long i = 0; i < n; i++) {
                long v = t.reshape(-1).select(0, (int) i).item_long();
                h = 31 * h + v;
            }
            return h ^ (sizes.length * 31L);
        } catch (Throwable ignored) {
            return 0L;
        }
    }

    /** Store a precomputed reference log-prob tensor. */
    public void put(String key, Tensor logps) {
        if (mode == Mode.LIVE) return;
        if (maxEntries != Integer.MAX_VALUE && precomputed.size() >= maxEntries) {
            // Simple FIFO eviction: drop the oldest entry.
            String oldest = precomputed.keySet().iterator().next();
            Tensor t = precomputed.remove(oldest);
            PreferenceKernel.closeQuietly(t);
        }
        precomputed.put(key, logps);
    }

    /** Look up a precomputed value; {@code null} when absent. */
    public Tensor get(String key) {
        Tensor t = precomputed.get(key);
        if (t != null) hits++;
        else misses++;
        return t;
    }

    /** Whether a value is cached. */
    public boolean contains(String key) {
        return precomputed.containsKey(key);
    }

    /**
     * Resolve the reference sequence log-probs for one branch.
     *
     * @param ids        token ids
     * @param mask       attention mask (may be null)
     * @param labels     label ids (may be null, then ids are used)
     * @param lengthNorm use mean instead of sum
     * @return the log-prob tensor, or {@code null} when unavailable
     */
    public Tensor resolve(Tensor ids, Tensor mask, Tensor labels, boolean lengthNorm) {
        if (mode == Mode.LIVE) {
            if (liveReference == null) return null;
            return liveSequenceLogps(liveReference, ids, mask,
                    labels != null ? labels : ids, lengthNorm);
        }
        String k = key(ids, mask);
        Tensor cached = get(k);
        if (cached != null) return cached;
        if (liveReference != null) {
            return liveSequenceLogps(liveReference, ids, mask,
                    labels != null ? labels : ids, lengthNorm);
        }
        return null;
    }

    /** Compute sequence log-probs from a resident model, with gradients off. */
    public static Tensor liveSequenceLogps(Module reference, Tensor ids, Tensor mask,
                                           Tensor labels, boolean lengthNorm) {
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            Tensor logits = reference.forward(ids);
            Tensor lp = lengthNorm
                    ? org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceMeanLogProbs(logits, labels, mask)
                    : org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceLogProbs(logits, labels, mask);
            return lp.detach();
        }
    }

    /**
     * Precompute the reference log-probs for a whole dataset.
     *
     * <p>This is the entry point that makes 100B-scale DPO feasible: the
     * reference model is loaded once, evaluated over the dataset, and then
     * released. The training loop never needs it again.
     *
     * @param reference  the frozen reference model
     * @param batches    the dataset batches; each must carry {@code chosen_input_ids}
     *                   and {@code rejected_input_ids}
     * @param lengthNorm use mean instead of sum
     * @return the populated cache
     */
    public static ReferenceModelCache precompute(Module reference,
                                                  Iterable<Map<String, Tensor>> batches,
                                                  boolean lengthNorm) {
        ReferenceModelCache cache = new ReferenceModelCache(Mode.PRECOMPUTED, null, Integer.MAX_VALUE);
        for (Map<String, Tensor> batch : batches) {
            Tensor cIds = batch.get("chosen_input_ids");
            Tensor rIds = batch.get("rejected_input_ids");
            if (cIds == null || rIds == null) continue;
            Tensor cMask = batch.get("chosen_attention_mask");
            Tensor rMask = batch.get("rejected_attention_mask");
            Tensor cLabels = batch.get("chosen_labels");
            Tensor rLabels = batch.get("rejected_labels");

            Tensor cLp = liveSequenceLogps(reference, cIds, cMask,
                    cLabels != null ? cLabels : cIds, lengthNorm);
            Tensor rLp = liveSequenceLogps(reference, rIds, rMask,
                    rLabels != null ? rLabels : rIds, lengthNorm);

            cache.put(key(cIds, cMask), cLp);
            cache.put(key(rIds, rMask), rLp);
        }
        return cache;
    }

    @Override
    public void close() {
        for (Tensor t : precomputed.values()) {
            PreferenceKernel.closeQuietly(t);
        }
        precomputed.clear();
    }

    @Override
    public String toString() {
        return "ReferenceModelCache{mode=" + mode + ", entries=" + precomputed.size()
                + ", hits=" + hits + ", misses=" + misses + '}';
    }
}
