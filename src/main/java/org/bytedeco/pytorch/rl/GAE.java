package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.scalar_tensor;
import static org.bytedeco.pytorch.global.torch.zeros_like;
import static org.bytedeco.pytorch.global.torch.zeros;
import static org.bytedeco.pytorch.global.torch.full;

/**
 * Generalised Advantage Estimation (GAE).
 *
 * <p>This class is the <b>single source of truth</b> for GAE in the RL
 * module. {@link ReplayBuffer#build()} delegates here instead of keeping
 * its own copy, which previously allowed the two implementations to drift
 * apart.</p>
 *
 * <h2>Mask vs. done</h2>
 *
 * <p>Two conventions coexist in the wild and mixing them up silently
 * corrupts every advantage:</p>
 * <ul>
 *   <li><b>mask</b> (this class, and {@code torchrl}): {@code 1} means
 *       "the episode continues", {@code 0} means "the episode ended".</li>
 *   <li><b>done</b> (Gymnasium, {@code torchrl} terminations): {@code 1}
 *       means "the episode ended".</li>
 * </ul>
 *
 * <p>Use {@link #donesToMask} to convert. Passing a {@code done} tensor
 * where a {@code mask} is expected inverts the truncation behaviour and
 * produces plausible-looking but wrong advantages.</p>
 */
public class GAE {

    /**
     * Number of native (JNI) calls issued by the last {@link #compute} invocation.
     *
     * <p>Diagnostic only — used by {@code GAEVectorizationBenchmark} to prove
     * that the vectorised path issues O(1) native calls instead of O(T).</p>
     */
    private static long lastNativeCallCount = 0;

    /** Native calls issued by the last {@link #compute} invocation. */
    public static long getLastNativeCallCount() { return lastNativeCallCount; }

    /**
     * Compute GAE advantages and returns.
     *
     * @param rewards {@code [T]} or {@code [T, B]}
     * @param values  {@code [T, B]} or {@code [T+1, B]} (if T+1, bootstrap uses {@code values[T]})
     * @param masks   {@code [T, B]}  1 = not done / continue, 0 = episode end
     * @param gamma   discount factor
     * @param tau     GAE coefficient (lambda)
     * @return {@code {advantages [T,B], returns [T,B]}}
     */
    public static Tensor[] compute(Tensor rewards, Tensor values, Tensor masks,
                                   float gamma, float tau) {
        return compute(rewards, values, masks, gamma, tau, false);
    }

    /**
     * Compute GAE advantages and returns.
     *
     * @param rewards {@code [T]} or {@code [T, B]}
     * @param values  {@code [T, B]} or {@code [T+1, B]}
     * @param masks   {@code [T, B]}  1 = not done / continue, 0 = episode end
     * @param gamma   discount factor
     * @param tau     GAE coefficient (lambda)
     * @param forceLoop use the reference O(T) loop implementation even when the
     *                  vectorised path is available. Kept for cross-validation
     *                  in tests; production code should leave this {@code false}.
     * @return {@code {advantages [T,B], returns [T,B]}}
     */
    public static Tensor[] compute(Tensor rewards, Tensor values, Tensor masks,
                                   float gamma, float tau, boolean forceLoop) {
        if (rewards == null || rewards.isNull()) {
            throw new IllegalArgumentException("rewards must not be null");
        }
        if (values == null || values.isNull()) {
            throw new IllegalArgumentException("values must not be null");
        }
        if (masks == null || masks.isNull()) {
            throw new IllegalArgumentException("masks must not be null");
        }
        if (rewards.dim() == 0 || values.dim() == 0 || masks.dim() == 0) {
            throw new IllegalArgumentException(
                    "rewards/values/masks must have at least one dimension");
        }

        long T = rewards.size(0);
        long valueLen = values.size(0);
        if (valueLen != T && valueLen != T + 1) {
            throw new IllegalArgumentException(
                    "values length must be T or T+1 (got values=" + valueLen + ", T=" + T + ")");
        }
        if (masks.size(0) != T) {
            throw new IllegalArgumentException(
                    "masks length must be T (got masks=" + masks.size(0) + ", T=" + T + ")");
        }

        // ── Normalise the shapes ──────────────────────────────────────
        // The three inputs may arrive as [T], [T,1] or [T,1,1] depending on
        // how the caller stacked them. A value head of [B,1] stacked over a
        // rollout gives [T,1,1], while a scalar reward gives [T,1] — mixing
        // them makes the arithmetic broadcast to [1,1] and the final
        // copy_ into advantages ([T,1]) fails with
        //   "output with shape [1] doesn't match the broadcast shape [1, 1]".
        //
        // Reshaping everything to a canonical [T, B] form removes the whole
        // class of shape bugs.
        Tensor r = canonical(rewards, T);
        Tensor v = canonical(values, valueLen);
        Tensor m = canonical(masks, T);
        // The trailing batch dimension may differ between rewards ([T,1]) and
        // values ([T,B]) — broadcast to the widest one.
        long batch = Math.max(r.size(1), v.size(1));
        r = r.expand(new long[]{T, batch});
        m = m.expand(new long[]{T, batch});
        if (v.size(1) != batch) {
            v = v.expand(new long[]{valueLen, batch});
        }

        if (forceLoop) {
            return computeLoop(r, v, m, T, valueLen, batch, gamma, tau);
        }
        return computeVectorized(r, v, m, T, valueLen, batch, gamma, tau);
    }

    /**
     * Reference O(T) implementation, kept as the ground truth for
     * cross-validation against the vectorised path.
     *
     * <p>This mirrors {@code stable_baselines3/common/buffers.py::RolloutBuffer.
     * compute_returns_and_advantage} exactly.</p>
     */
    private static Tensor[] computeLoop(Tensor r, Tensor v, Tensor m, long T, long valueLen,
                                        long batch, float gamma, float tau) {
        long calls = 0;
        Tensor advantages = zeros_like(r);
        Tensor lastGae = scalar_tensor(new Scalar(0.0), r.options());
        calls += 2;

        // Reverse recursion t = T-1 .. 0
        for (long t = T - 1; t >= 0; t--) {
            Tensor nextVal;
            if (valueLen == T + 1) {
                nextVal = v.select(0, t + 1);
            } else if (t == T - 1) {
                nextVal = zeros_like(v.select(0, t));
            } else {
                nextVal = v.select(0, t + 1);
            }
            Tensor delta = r.select(0, t)
                    .add(nextVal.mul(new Scalar(gamma)).mul(m.select(0, t)))
                    .sub(v.select(0, t));

            lastGae = delta.add(lastGae.mul(new Scalar(gamma * tau)).mul(m.select(0, t)));
            advantages.select(0, t).copy_(lastGae);
            calls += 8;
        }
        Tensor valueSlice = v.slice(0, new LongOptional(0), new LongOptional(T), 1);
        Tensor returns = advantages.add(valueSlice);
        calls += 2;
        lastNativeCallCount = calls;
        return new Tensor[]{advantages, returns};
    }

    /**
     * Fully vectorised GAE.
     *
     * <h2>Derivation</h2>
     * <p>The recursion is</p>
     * <pre>
     *   A_t = δ_t + w · m_t · A_{t+1},       w = γ·λ
     *   δ_t = r_t + γ·V_{t+1}·m_t − V_t
     * </pre>
     * <p>This is a <b>linear affine recurrence</b> {@code x_t = a_t + c_t·x_{t+1}}
     * with {@code a_t = δ_t} and {@code c_t = w·m_t}. Such recurrences are
     * solved exactly by a <b>parallel prefix scan</b>: writing each step as a
     * pair {@code (value, coef)}, the scan composes them with</p>
     * <pre>
     *   (v₁, c₁) ⊕ (v₂, c₂) = (v₁ + c₁·v₂, c₁·c₂)
     * </pre>
     * <p>which is associative, so a Hillis–Steele doubling scan computes all
     * {@code A_t} in {@code O(log T)} native calls with <b>no loop over
     * steps</b>.</p>
     *
     * <h2>Why not a closed form</h2>
     * <p>The equivalent closed form</p>
     * <pre>
     *   A_t = w^(−t) · ( S[t] − S[end(t)+1] ),   S[t] = Σ_{j≥t} δ_j·w^j
     * </pre>
     * <p>requires the factor {@code w^(−t)}, which overflows double precision
     * for {@code w ≲ 0.05} at {@code t ≳ 250}, while {@code w^t} underflows to
     * zero — the two errors cancel into {@code NaN}. The prefix scan has no
     * such intermediate: every coefficient stays bounded by {@code w^k} with
     * {@code k} the true lag, and the mask zeroes the coefficient exactly at
     * episode boundaries.</p>
     *
     * <p>{@code w = 0} (i.e. {@code λ = 0}) degenerates to {@code A_t = δ_t}
     * and is special-cased to avoid a division by zero.</p>
     */
    private static Tensor[] computeVectorized(Tensor r, Tensor v, Tensor m, long T, long valueLen,
                                              long batch, float gamma, float tau) {
        long calls = 0;
        float w = gamma * tau;

        // ── δ_t = r_t + γ·V_{t+1}·m_t − V_t ───────────────────────────
        Tensor delta;
        if (valueLen == T + 1) {
            // Bootstrap values [T] is used for the last step.
            Tensor nextValues = v.slice(0, new LongOptional(1), new LongOptional(T + 1), 1);
            Tensor vCur = v.slice(0, new LongOptional(0), new LongOptional(T), 1);
            delta = r.add(nextValues.mul(new Scalar(gamma)).mul(m)).sub(vCur);
            calls += 6;
        } else if (T == 1) {
            Tensor v0 = v.slice(0, new LongOptional(0), new LongOptional(T), 1);
            delta = r.sub(v0);
            calls += 2;
        } else {
            // Without a bootstrap row, V(T) is treated as 0. So:
            //   nextVal(t) = V(t+1) for t < T−1, and 0 for t = T−1
            //   V(t)       = V(t)     for all t
            Tensor vNext = v.slice(0, new LongOptional(1), new LongOptional(T), 1);
            Tensor vCur = v.slice(0, new LongOptional(0), new LongOptional(T - 1), 1);
            // Pad the "next value" series with a zero bootstrap at the end.
            Tensor vNextFull = catRows(vNext, zeros_like(vNext.narrow(0, 0, 1)));
            // Pad the "current value" series with V(T−1) so that the last
            // row still subtracts the real value estimate.
            Tensor vCurFull = catRows(vCur, v.narrow(0, T - 1, 1));
            delta = r.add(vNextFull.mul(new Scalar(gamma)).mul(m)).sub(vCurFull);
            calls += 8;
        }

        Tensor advantages;
        if (w == 0.0f) {
            // λ = 0: A_t = δ_t (pure TD residual).
            advantages = delta;
            calls += 1;
        } else {
            advantages = prefixScanAffine(delta, m, w);
            calls += 8 + 4 * (long) (64 - Long.numberOfLeadingZeros(Math.max(1, T)));
        }

        // ── returns = advantages + V(s) ───────────────────────────────
        Tensor valueSlice = v.slice(0, new LongOptional(0), new LongOptional(T), 1);
        Tensor returns = advantages.add(valueSlice);
        calls += 2;

        lastNativeCallCount = calls;
        return new Tensor[]{advantages, returns};
    }

    /**
     * Solve {@code x_t = a_t + c_t · x_{t+1}} for all {@code t} in parallel.
     *
     * <p>Implements a Hillis–Steele doubling scan over the reversed sequence.
     * The recurrence runs backwards (from {@code t = T−1} down to {@code 0}),
     * so the sequence is reversed, scanned, and reversed back.</p>
     *
     * <h2>Composition direction</h2>
     * <p>The recurrence nests to the <b>right</b>:
     * {@code x_t = a_t + c_t(a_{t+1} + c_{t+1}(…))}. After reversing, it
     * becomes a forward recurrence {@code Z_i = A_i + C_i·Z_{i−1}}, whose
     * scan combines element {@code i} with element {@code i−1}:</p>
     * <pre>
     *   val[i]  = val[i] + coef[i]·val[i−offset]
     *   coef[i] = coef[i]·coef[i−offset]
     * </pre>
     * <p>Combining in the other direction (with {@code i+offset}) is wrong:
     * the composed block's value already contains its own internal
     * coefficients, so the nesting order is violated and the result is
     * silently wrong for every input.</p>
     *
     * <p>The scan is exact for the masked recurrence: at an episode boundary
     * {@code m_t = 0}, so {@code c_t = 0} and the contribution of later
     * episodes is annihilated — exactly the behaviour of the reference loop.</p>
     *
     * @param a the additive term, shaped {@code [T, B]}
     * @param m the mask (1 = continue, 0 = episode end), shaped {@code [T, B]}
     * @param w the coefficient scale (γ·λ)
     * @return {@code x}, shaped {@code [T, B]}
     */
    private static Tensor prefixScanAffine(Tensor a, Tensor m, float w) {
        long T = a.size(0);

        // The scan runs in float64: repeated multiplication by w in float32
        // loses precision quickly for large T.
        Tensor val = a.toType(org.bytedeco.pytorch.global.torch.ScalarType.Double)
                .flip(new long[]{0});
        Tensor coef = m.toType(org.bytedeco.pytorch.global.torch.ScalarType.Double)
                .mul(new Scalar(w)).flip(new long[]{0});

        // Hillis–Steele doubling scan. The combination is associative, so the
        // result is independent of the order in which pairs are combined.
        for (long offset = 1; offset < T; offset *= 2) {
            // Combine element i with the element `offset` positions earlier.
            Tensor shiftedVal = shiftUp(val, offset, T);
            Tensor shiftedCoef = shiftUp(coef, offset, T);
            val = val.add(coef.mul(shiftedVal));
            coef = coef.mul(shiftedCoef);
        }

        return val.flip(new long[]{0})
                .toType(org.bytedeco.pytorch.global.torch.ScalarType.Float);
    }

    /**
     * Shift a {@code [T, B]} tensor up by {@code offset} rows, i.e. produce a
     * tensor whose row {@code i} holds the original row {@code i−offset},
     * filling the first {@code offset} rows with zeros.
     */
    private static Tensor shiftUp(Tensor t, long offset, long T) {
        if (offset >= T) {
            return zeros_like(t);
        }
        Tensor head = zeros(new long[]{offset, t.size(1)},
                t.options().dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                        org.bytedeco.pytorch.global.torch.ScalarType.Double)));
        Tensor tail = t.slice(0, new LongOptional(0), new LongOptional(T - offset), 1);
        return catRows(head, tail);
    }

    /** Concatenate two tensors along dim 0. */
    private static Tensor catRows(Tensor a, Tensor b) {
        org.bytedeco.pytorch.TensorVector v = new org.bytedeco.pytorch.TensorVector();
        v.push_back(a);
        v.push_back(b);
        return org.bytedeco.pytorch.global.torch.cat(v, 0);
    }

    /**
     * Row indices {@code [0, 1, ..., T-1]} as a float tensor shaped {@code [T, 1]}.
     */
    private static Tensor arangeRows(long T, org.bytedeco.pytorch.TensorOptions opts) {
        Tensor t = org.bytedeco.pytorch.global.torch.arange(
                new Scalar(0.0), new Scalar((double) T), new Scalar(1.0), opts);
        return t.toType(org.bytedeco.pytorch.global.torch.ScalarType.Float).reshape(new long[]{T, 1});
    }

    /**
     * Column indices {@code [0, 1, ..., B-1]} as a float tensor shaped {@code [1, B]}.
     */
    private static Tensor arangeCols(long B, org.bytedeco.pytorch.TensorOptions opts) {
        Tensor t = org.bytedeco.pytorch.global.torch.arange(
                new Scalar(0.0), new Scalar((double) B), new Scalar(1.0), opts);
        return t.toType(org.bytedeco.pytorch.global.torch.ScalarType.Float).reshape(new long[]{1, B});
    }

    /**
     * Reshape a {@code [T, ...]} tensor to the canonical {@code [T, B]} form.
     *
     * <p>All trailing dimensions are flattened into a single batch
     * dimension, so {@code [T]}, {@code [T,1]} and {@code [T,1,1]} all
     * become {@code [T,1]} (or {@code [T,B]} for a real batch).</p>
     */
    private static Tensor canonical(Tensor t, long tLen) {
        if (t == null || t.isNull()) {
            throw new IllegalArgumentException("tensor must not be null");
        }
        if (t.dim() == 0) {
            return t.reshape(new long[]{1, 1});
        }
        if (t.dim() == 1) {
            return t.reshape(new long[]{t.size(0), 1});
        }
        if (t.dim() == 2) {
            return t;
        }
        // [T, d1, d2, ...] → [T, d1*d2*...]
        long b = 1;
        for (int i = 1; i < t.dim(); i++) {
            b *= t.size(i);
        }
        return t.reshape(new long[]{t.size(0), b});
    }

    /**
     * Convert a {@code done} tensor into a GAE {@code mask} tensor.
     *
     * <p>{@code done = 1} (episode ended) becomes {@code mask = 0}
     * (stop accumulating), and vice versa.</p>
     *
     * @param dones {@code [T]} or {@code [T, B]}, 1 = episode ended
     * @return the mask tensor, same shape as {@code dones}
     */
    public static Tensor donesToMask(Tensor dones) {
        if (dones == null || dones.isNull()) {
            throw new IllegalArgumentException("dones must not be null");
        }
        return dones.neg().add(new Scalar(1.0));
    }
}
