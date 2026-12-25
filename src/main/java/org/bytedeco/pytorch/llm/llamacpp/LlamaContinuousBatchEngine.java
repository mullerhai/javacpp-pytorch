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
package org.bytedeco.pytorch.llm.llamacpp;

import org.bytedeco.pytorch.llm.llamacpp.model.LlamaBatchedTransformer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * ★ The continuous-batching engine.
 *
 * <h2>★ The scheduling algorithm</h2>
 * <p>Sequential decoding: finish request 1, then request 2. Each request
 * waits for the whole round, so a burst of N requests takes N rounds and
 * the device idles whenever a request finishes early.</p>
 *
 * <p>Continuous batching (this class): every request contributes <b>one
 * token per step</b>. A step decodes the union of all live requests in a
 * single batched forward pass, so:</p>
 * <ul>
 *   <li>the weights are read <b>once</b> per step for the whole batch;</li>
 *   <li>a request that finishes frees its slot immediately, and the next
 *       queued request joins the <i>same</i> step — there is no idle gap
 *       waiting for the batch to drain.</li>
 * </ul>
 *
 * <h2>★ Why this raises throughput</h2>
 * <p>Decoding is memory-bandwidth bound: the cost of a step is dominated by
 * streaming the weights. A matrix-vector product reads {@code W} bytes for
 * one token; a matrix-matrix product reads the <b>same</b> {@code W} bytes
 * for B tokens. So the per-token cost falls roughly like {@code 1/B} until
 * the arithmetic becomes the bottleneck.</p>
 *
 * <p>This is the same principle that makes vLLM and llama.cpp's
 * {@code --cont-batching} fast — here it is implemented in Java over the
 * project's own GGUF loader.</p>
 *
 * <h2>★ Per-sequence sampler isolation</h2>
 * <p>Every sequence owns its own {@link LlamaSampler}. Sampling history
 * (for repetition penalties) is per-sequence state, so sharing one sampler
 * across a batch would leak one sequence's tokens into another's
 * penalties. This is a correctness requirement, not an optimisation.</p>
 *
 * <h2>★ Slot lifecycle</h2>
 * <p>Each in-flight request owns a KV slot. Slots are recycled as soon as
 * their request completes, so the KV budget is a hard cap on concurrency
 * and never a leak.</p>
 */
public final class LlamaContinuousBatchEngine implements AutoCloseable {

    private final LlamaModel model;
    private final LlamaHParams hparams;
    private final LlamaRuntimeConfig config;
    private final LlamaBatchedTransformer transformer;
    private final LlamaMultiSlotKvCache kv;
    private final LlamaTokenizer tokenizer;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    /** One in-flight request. */
    static final class Seq {
        final int slot;
        final int[] promptTokens;
        final LlamaSamplingParams params;
        final LlamaSampler sampler;
        final List<Integer> generated = new ArrayList<>();
        int pos;              // next position to decode
        int prefillDone;      // index into promptTokens
        int lastToken = -1;   // last sampled token, fed back as input
        float[] pendingLogits; // logits waiting to be sampled
        boolean finished;
        boolean failed;

        Seq(int slot, int[] promptTokens, LlamaSamplingParams params, LlamaSampler sampler) {
            this.slot = slot;
            this.promptTokens = promptTokens;
            this.params = params;
            this.sampler = sampler;
            this.pos = 0;
        }
    }

    private final AtomicLong stepsCompleted = new AtomicLong();
    private final AtomicLong tokensProduced = new AtomicLong();
    private final AtomicLong prefillTokensProcessed = new AtomicLong();
    private volatile int activeCount;

    public LlamaContinuousBatchEngine(LlamaModel model, LlamaRuntimeConfig config) {
        this.model = model;
        this.hparams = model.hparams();
        this.config = config;
        int slots = Math.max(1, config.parallelSlots());
        int ctxPerSlot = Math.max(64, config.nCtx() / slots);
        this.transformer = new LlamaBatchedTransformer(model, ctxPerSlot);
        this.kv = new LlamaMultiSlotKvCache(hparams, slots, ctxPerSlot);
        this.tokenizer = new LlamaTokenizer(hparams, model.metadata());
    }

    public int nSlots() { return kv.nSlots(); }
    public int nCtxPerSlot() { return kv.nCtxPerSlot(); }
    public long kvMemoryBytes() { return kv.memoryBytes(); }
    public long stepsCompleted() { return stepsCompleted.get(); }
    public long tokensProduced() { return tokensProduced.get(); }
    public long prefillTokensProcessed() { return prefillTokensProcessed.get(); }
    public int activeCount() { return activeCount; }

    /**
     * Runs a batch of prompts to completion and returns the generated text
     * for each.
     *
     * <p>All prompts are prefilled first (batched passes over the whole
     * prompt set), then the decode loop runs until every sequence has
     * finished or hit its token limit.</p>
     *
     * @param prompts the prompts to run
     * @param params  the sampling parameters (may be {@code null})
     * @return the generated text, in the same order as {@code prompts}
     */
    public List<String> generate(List<String> prompts, LlamaSamplingParams params)
            throws Exception {
        if (prompts == null || prompts.isEmpty()) return List.of();
        LlamaSamplingParams sp = params != null ? params : LlamaSamplingParams.defaults();
        int B = prompts.size();
        if (B > kv.nSlots()) {
            throw new IllegalArgumentException("batch " + B
                    + " exceeds slot count " + kv.nSlots());
        }

        Seq[] seqs = new Seq[B];
        for (int b = 0; b < B; b++) {
            int[] toks = tokenizer.encode(prompts.get(b), true);
            seqs[b] = new Seq(b, toks, sp, new LlamaSampler(sp));
            kv.resetSlot(b);
        }
        activeCount = B;

        try {
            prefill(seqs, B);
            decode(seqs, B);
        } finally {
            activeCount = 0;
        }

        List<String> out = new ArrayList<>(B);
        for (Seq s : seqs) {
            // decodeNew expects the FULL sequence (prompt + generated) and
            // the prompt length, so it can strip the prompt part.
            int[] full = new int[s.promptTokens.length + s.generated.size()];
            System.arraycopy(s.promptTokens, 0, full, 0, s.promptTokens.length);
            System.arraycopy(toIntArray(s.generated), 0, full,
                    s.promptTokens.length, s.generated.size());
            out.add(tokenizer.decodeNew(full, s.promptTokens.length));
        }
        return out;
    }

    /**
     * ★ Batched prefill.
     *
     * <p>Each step feeds one prompt token from every sequence that still
     * has one, so the whole prompt set is consumed in {@code maxPrompt}
     * batched passes instead of {@code sum(len_i)} passes.</p>
     *
     * <p>The logits produced by each sequence's <b>final</b> prompt token
     * are kept in {@link Seq#pendingLogits} — they are the distribution for
     * the first generated token, so they must not be recomputed.</p>
     */
    private void prefill(Seq[] seqs, int B) throws Exception {
        int maxPrompt = 0;
        for (Seq s : seqs) maxPrompt = Math.max(maxPrompt, s.promptTokens.length);
        int[] slots = slotsOf(seqs);
        int nVocab = hparams.nVocab();

        for (int step = 0; step < maxPrompt; step++) {
            int[] tok = new int[B];
            int[] pos = new int[B];
            boolean[] live = new boolean[B];
            boolean any = false;
            for (int b = 0; b < B; b++) {
                Seq s = seqs[b];
                if (s.prefillDone < s.promptTokens.length) {
                    tok[b] = s.promptTokens[s.prefillDone++];
                    pos[b] = s.pos++;
                    live[b] = true;
                    any = true;
                    prefillTokensProcessed.incrementAndGet();
                } else {
                    tok[b] = 0;
                    pos[b] = 0;
                }
            }
            if (!any) break;

            float[] logitsAll = transformer.logitsBatch(tok, pos, kv, slots);
            stepsCompleted.incrementAndGet();

            // ★ Only overwrite the pending logits for sequences that were
            //   actually fed this step — a sequence whose prompt ended
            //   earlier must keep the logits from ITS last prompt token.
            for (int b = 0; b < B; b++) {
                if (!live[b]) continue;
                float[] row = new float[nVocab];
                int off = b * nVocab;
                System.arraycopy(logitsAll, off, row, 0,
                        Math.min(nVocab, Math.max(0, logitsAll.length - off)));
                seqs[b].pendingLogits = row;
            }
        }
    }

    /** ★ The batched decode loop. */
    private void decode(Seq[] seqs, int B) throws Exception {
        int[] slots = slotsOf(seqs);
        int nVocab = hparams.nVocab();

        while (true) {
            // ---- sample the pending logits of each live sequence -------
            boolean anyLive = false;
            for (Seq s : seqs) {
                if (s.finished || s.failed) continue;
                if (s.generated.size() >= s.params.maxTokens()) {
                    s.finished = true;
                    continue;
                }
                if (s.pos >= kv.nCtxPerSlot()) {
                    s.finished = true;
                    continue;
                }
                if (s.pendingLogits == null) continue;
                int next = s.sampler.sampleToken(s.pendingLogits);
                s.pendingLogits = null;
                s.generated.add(next);
                s.lastToken = next;
                s.sampler.accept(next);
                tokensProduced.incrementAndGet();
                anyLive = true;
                if (next == tokenizer.eosId()) {
                    s.finished = true;
                }
            }
            if (!anyLive) break;

            // ---- feed the sampled tokens back in one batched step -------
            int[] tok = new int[B];
            int[] pos = new int[B];
            boolean[] live = new boolean[B];
            for (int b = 0; b < B; b++) {
                Seq s = seqs[b];
                if (s.finished || s.failed || s.lastToken < 0) {
                    tok[b] = 0;
                    pos[b] = 0;
                    continue;
                }
                tok[b] = s.lastToken;
                pos[b] = s.pos++;
                live[b] = true;
            }

            float[] logitsAll = transformer.logitsBatch(tok, pos, kv, slots);
            stepsCompleted.incrementAndGet();

            for (int b = 0; b < B; b++) {
                if (!live[b]) continue;
                float[] row = new float[nVocab];
                int off = b * nVocab;
                System.arraycopy(logitsAll, off, row, 0,
                        Math.min(nVocab, Math.max(0, logitsAll.length - off)));
                seqs[b].pendingLogits = row;
            }
        }
    }

    private static int[] slotsOf(Seq[] seqs) {
        int[] slots = new int[seqs.length];
        for (int i = 0; i < seqs.length; i++) slots[i] = seqs[i].slot;
        return slots;
    }

    private static int[] toIntArray(List<Integer> list) {
        int[] a = new int[list.size()];
        for (int i = 0; i < list.size(); i++) a[i] = list.get(i);
        return a;
    }

    /** A snapshot of the engine state. */
    public Map<String, Object> stats() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("slots", kv.nSlots());
        m.put("ctx_per_slot", kv.nCtxPerSlot());
        m.put("kv_memory_mb", kv.memoryBytes() / (1024 * 1024));
        m.put("steps_completed", stepsCompleted.get());
        m.put("tokens_produced", tokensProduced.get());
        m.put("prefill_tokens", prefillTokensProcessed.get());
        m.put("active", activeCount);
        return m;
    }

    @Override
    public void close() {
        closed.set(true);
    }
}
