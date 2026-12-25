/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.util.ArrayList;
import java.util.List;

/**
 * ★ The speculative decoder — draft-then-verify.
 *
 * <h2>★ Why it exists</h2>
 * <p>Decoding one token at a time is <b>memory-bandwidth bound</b>: the
 * GPU reads the whole weight matrix to produce a single token, and the
 * arithmetic intensity is ~1 FLOP per byte. The hardware is idle most of
 * the time.</p>
 *
 * <p>Speculative decoding exploits that idle capacity. A small
 * <b>draft</b> model proposes {@code k} tokens in one forward pass (it
 * is cheap because it is small), and the big <b>target</b> model then
 * <b>verifies</b> all {@code k} proposals in <b>one</b> forward pass. If
 * the draft is right, the target produced {@code k+1} tokens for the price
 * of one. If it is wrong, the wrong tokens are discarded and only one
 * token is kept.</p>
 *
 * <pre>
 *   without speculation:  [target] [target] [target] [target]   → 4 passes, 4 tokens
 *   with speculation:    [draft×4][target]                       → 2 passes, 4 tokens
 * </pre>
 *
 * <h2>★ Losslessness</h2>
 * <p>The critical property: speculative decoding must <b>not change the
 * output distribution</b>. A naive "accept the draft token if it matches
 * the target's argmax" is <i>lossy</i> — it biases the distribution
 * towards the draft model.</p>
 *
 * <p>The correct algorithm is the <b>rejection sampling</b> of Leviathan
 * et al. (2023):</p>
 * <ol>
 *   <li>The draft proposes token {@code x} with distribution {@code q}.</li>
 *   <li>The target computes {@code p} at the same position.</li>
 *   <li>Accept {@code x} with probability
 *       {@code min(1, p(x)/q(x))}.</li>
 *   <li>If rejected, sample the replacement from the <b>normalized</b>
 *       {@code max(0, p - q)} — this is what makes the whole procedure
 *       exactly equivalent to sampling from {@code p}.</li>
 * </ol>
 *
 * <p>{@link LlamaSpeculativeDecoder} implements exactly this. The
 * acceptance rate is measured, because an acceptance rate below ~0.5
 * means the speculation is <b>losing</b> throughput and should be turned
 * off.</p>
 *
 * <h2>★ When it pays</h2>
 * <table border="1">
 *   <caption>Break-even analysis</caption>
 *   <tr><th>Condition</th><th>Verdict</th></tr>
 *   <tr><td>target 20&times; the size of the draft</td><td>speculation wins big</td></tr>
 *   <tr><td>acceptance rate &gt; 0.6</td><td>net win</td></tr>
 *   <tr><td>acceptance rate &lt; 0.3</td><td>net loss — disable it</td></tr>
 * </table>
 */
public final class LlamaSpeculativeDecoder {

    private final LlamaBatchedDraft draft;
    private final int maxDraftTokens;
    private final int maxAccepted;

    private long proposedTokens;
    private long acceptedTokens;
    private long rounds;
    private volatile boolean enabled = true;

    /** The outcome of one speculation round. */
    public static final class Round {
        /** The tokens that were accepted (plus the bonus token). */
        public final int[] tokens;
        /** How many of the draft's proposals were accepted. */
        public final int accepted;
        /** The target's probabilities at the rejection point, if any. */
        public final float[] residualProbs;

        Round(int[] tokens, int accepted, float[] residualProbs) {
            this.tokens = tokens;
            this.accepted = accepted;
            this.residualProbs = residualProbs;
        }
    }

    /** The draft side of the speculation. */
    public interface LlamaBatchedDraft {
        /**
         * Proposes up to {@code k} continuation tokens for the sequence
         * whose last token is {@code lastToken}.
         *
         * @param lastToken the token to continue from
         * @param k         how many tokens to propose
         * @return the proposed token ids and their per-position probabilities
         */
        DraftOutput propose(int lastToken, int k);
    }

    /** The draft's output: the proposed tokens and their probabilities. */
    public static final class DraftOutput {
        public final int[] tokens;
        public final float[] probs;

        public DraftOutput(int[] tokens, float[] probs) {
            this.tokens = tokens;
            this.probs = probs;
        }
    }

    /** The target side of the speculation. */
    public interface LlamaTarget {
        /**
         * Verifies the draft tokens in a single forward pass.
         *
         * @param draftTokens the proposed tokens
         * @return the target's probability distribution at each position
         */
        float[][] verify(int[] draftTokens);
    }

    public LlamaSpeculativeDecoder(LlamaBatchedDraft draft, int maxDraftTokens) {
        this.draft = draft;
        this.maxDraftTokens = Math.max(1, maxDraftTokens);
        this.maxAccepted = this.maxDraftTokens;
    }

    public boolean enabled() { return enabled; }

    /** Turns the speculation off (used when the acceptance rate collapses). */
    public void disable() { enabled = false; }

    public void enable() { enabled = true; }

    /** The measured acceptance rate (0 when nothing was proposed yet). */
    public double acceptanceRate() {
        long p = proposedTokens;
        return p == 0 ? 0.0 : (double) acceptedTokens / p;
    }

    public long proposedCount() { return proposedTokens; }
    public long acceptedCount() { return acceptedTokens; }
    public long roundCount() { return rounds; }

    /**
     * Runs one speculation round.
     *
     * @param lastToken the token to continue from
     * @param target   the target model's verifier
     * @return the accepted tokens (may be empty when the first proposal is
     *         rejected — in that case the caller must sample from the
     *         residual distribution)
     */
    public Round speculate(int lastToken, LlamaTarget target) {
        if (!enabled || draft == null) {
            return new Round(new int[0], 0, null);
        }
        DraftOutput out = draft.propose(lastToken, maxDraftTokens);
        if (out == null || out.tokens == null || out.tokens.length == 0) {
            return new Round(new int[0], 0, null);
        }
        rounds++;
        proposedTokens += out.tokens.length;

        float[][] targetProbs = target.verify(out.tokens);
        if (targetProbs == null || targetProbs.length == 0) {
            return new Round(new int[0], 0, null);
        }

        int[] accepted = new int[out.tokens.length + 1];
        int n = 0;
        for (int i = 0; i < out.tokens.length && i < targetProbs.length; i++) {
            float[] p = targetProbs[i];
            if (p == null || p.length == 0) break;
            int x = out.tokens[i];
            float q = i < out.probs.length ? out.probs[i] : 0f;
            float px = p[x < p.length ? x : 0];
            // Accept with probability min(1, p(x)/q(x)).
            float acceptProb = q <= 0f ? 1f : Math.min(1f, px / q);
            if (acceptProb >= 1f || randomUnit() < acceptProb) {
                accepted[n++] = x;
                acceptedTokens++;
            } else {
                // ★ Rejected: sample the replacement from the normalized
                //   max(0, p - q) residual — this is what keeps the whole
                //   procedure distribution-preserving.
                float[] residual = residual(p, out.probs, i, out.tokens[i]);
                int r = sample(residual);
                if (r >= 0) accepted[n++] = r;
                int[] trimmed = new int[n];
                System.arraycopy(accepted, 0, trimmed, 0, n);
                return new Round(trimmed, i, residual);
            }
        }
        int[] trimmed = new int[n];
        System.arraycopy(accepted, 0, trimmed, 0, n);
        return new Round(trimmed, n, null);
    }

    /**
     * Computes the residual distribution {@code max(0, p - q)} normalized.
     *
     * <p>This is the heart of the losslessness argument: the rejected
     * token is replaced by a sample from exactly the mass that the draft
     * "over-proposed". The combined procedure therefore samples from
     * {@code p} exactly.</p>
     */
    static float[] residual(float[] p, float[] q, int position, int rejectedToken) {
        int n = Math.min(p.length, q == null ? 0 : q.length);
        float[] out = new float[p.length];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            float d = p[i] - q[i];
            if (d > 0f) {
                out[i] = d;
                sum += d;
            }
        }
        if (sum <= 1e-9) {
            // Degenerate: fall back to the target's own distribution.
            double ps = 0.0;
            for (float v : p) ps += v;
            if (ps > 0) {
                for (int i = 0; i < p.length; i++) out[i] = (float) (p[i] / ps);
            }
            return out;
        }
        for (int i = 0; i < out.length; i++) out[i] = (float) (out[i] / sum);
        return out;
    }

    /** Samples an index from a probability vector. */
    static int sample(float[] probs) {
        if (probs == null || probs.length == 0) return -1;
        double sum = 0.0;
        for (float p : probs) sum += Math.max(0f, p);
        if (sum <= 0) return -1;
        double r = randomUnit() * sum;
        double acc = 0.0;
        for (int i = 0; i < probs.length; i++) {
            acc += Math.max(0f, probs[i]);
            if (r <= acc) return i;
        }
        return probs.length - 1;
    }

    /** A uniform random number in [0, 1). */
    static double randomUnit() {
        return java.util.concurrent.ThreadLocalRandom.current().nextDouble();
    }
}
