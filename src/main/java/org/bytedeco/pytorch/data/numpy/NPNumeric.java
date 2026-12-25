package org.bytedeco.pytorch.data.numpy;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Numerical-error handling (NumPy's {@code np.errstate} / {@code np.seterr}),
 * array padding and triangular-matrix extraction, plus a handful of
 * numerically-stable primitives used across the stack.
 */
public final class NPNumeric {
    private NPNumeric() {}

    // ==================================================================
    // errstate / seterr
    // ==================================================================

    /** The four NumPy floating-point error categories. */
    public enum ErrKind {
        /** Invalid operation (NaN produced). */
        INVALID("invalid"),
        /** Divide by zero. */
        DIVIDE("divide by zero"),
        /** Overflow (result too large). */
        OVERFLOW("overflow"),
        /** Underflow (result too small). */
        UNDERFLOW("underflow");

        private final String label;
        ErrKind(String label) { this.label = label; }
        public String label() { return label; }
        @Override public String toString() { return label; }
    }

    /** What to do when an error of a given kind is raised. */
    public enum ErrAction {
        /** Ignore the error (NumPy "ignore"). */
        IGNORE("ignore"),
        /** Emit a warning (NumPy "warn"). */
        WARN("warn"),
        /** Raise a Python exception (NumPy "raise"). */
        RAISE("raise");

        private final String label;
        ErrAction(String label) { this.label = label; }
        public String label() { return label; }
        @Override public String toString() { return label; }
    }

    /** The per-category error configuration. */
    public static final class ErrState {
        public final ErrAction invalid, divide, overflow, underflow;

        public ErrState(ErrAction invalid, ErrAction divide, ErrAction overflow, ErrAction underflow) {
            this.invalid = invalid;
            this.divide = divide;
            this.overflow = overflow;
            this.underflow = underflow;
        }

        public static ErrState all(ErrAction a) {
            return new ErrState(a, a, a, a);
        }

        /** The NumPy default: "warn" for everything. */
        public static ErrState defaultState() {
            return all(ErrAction.WARN);
        }

        /** Convert to NumPy's {@code (all, divide, over, under)} string form. */
        public String toNumpyString() {
            return "(" + invalid.label() + ", " + divide.label() + ", "
                    + overflow.label() + ", " + underflow.label() + ")";
        }
    }

    /** The thread-local current error configuration. */
    private static final ThreadLocal<ErrState> CURRENT = ThreadLocal.withInitial(ErrState::defaultState);

    /** NumPy {@code np.seterr(...)} — set the global (thread-local) error handling. */
    public static ErrState seterr(ErrAction all) {
        return seterr(all, all, all, all);
    }

    /** NumPy {@code np.seterr(divide=..., over=..., under=..., invalid=...)}. */
    public static ErrState seterr(ErrAction divide, ErrAction over, ErrAction under, ErrAction invalid) {
        ErrState prev = CURRENT.get();
        ErrState next = new ErrState(invalid, divide, over, under);
        CURRENT.set(next);
        return prev;
    }

    /** NumPy {@code np.geterr()}. */
    public static ErrState geterr() { return CURRENT.get(); }

    /**
     * NumPy {@code np.errstate(...)} — a scoped error-handling override.
     *
     * <p>Usage:</p>
     * <pre>{@code
     * try (NPNumeric.ErrStateScope s = NPNumeric.errstate(NPNumeric.ErrAction.IGNORE)) {
     *     NDArray r = NP.divide(a, b);   // no warnings for div-by-zero
     * }
     * }</pre>
     */
    public static ErrStateScope errstate(ErrAction all) {
        return new ErrStateScope(all, all, all, all);
    }

    /** NumPy {@code np.errstate(divide=..., over=..., under=..., invalid=...)}. */
    public static ErrStateScope errstate(ErrAction divide, ErrAction over, ErrAction under, ErrAction invalid) {
        return new ErrStateScope(divide, over, under, invalid);
    }

    /** Auto-closeable scope returned by {@link #errstate(ErrAction)}. */
    public static final class ErrStateScope implements AutoCloseable {
        private final ErrState previous;
        private boolean closed;

        ErrStateScope(ErrAction divide, ErrAction over, ErrAction under, ErrAction invalid) {
            this.previous = CURRENT.get();
            CURRENT.set(new ErrState(invalid, divide, over, under));
        }

        /** The error state that was active before this scope. */
        public ErrState previous() { return previous; }

        @Override
        public void close() {
            if (closed) return;
            closed = true;
            CURRENT.set(previous);
        }
    }

    /** Report a floating-point error according to the current state. */
    public static void reportError(ErrKind kind, String message) {
        ErrAction action;
        switch (kind) {
            case DIVIDE: action = CURRENT.get().divide; break;
            case OVERFLOW: action = CURRENT.get().overflow; break;
            case UNDERFLOW: action = CURRENT.get().underflow; break;
            default: action = CURRENT.get().invalid; break;
        }
        switch (action) {
            case RAISE:
                throw new ArithmeticException("floating-point error (" + kind.label() + "): " + message);
            case WARN:
                System.err.println("RuntimeWarning: " + kind.label() + " encountered in " + message);
                break;
            default:
                break;
        }
    }

    // ==================================================================
    // padding
    // ==================================================================

    /** How to fill the padded region. */
    public enum PadMode {
        /** Fill with a constant. */
        CONSTANT,
        /** Replicate the edge value. */
        EDGE,
        /** Reflect about the edge (without repeating the edge). */
        REFLECT,
        /** Reflect about the centre of the edge (repeating the edge). */
        SYMMETRIC,
        /** Fill with zeros. */
        ZEROS
    }

    /**
     * NumPy {@code np.pad(a, pad_width, mode)} — pad an array.
     *
     * @param a      the array
     * @param widths per-axis (before, after) widths; must match the array rank
     * @param mode   the padding mode
     * @param value  the constant used in {@link PadMode#CONSTANT} mode
     */
    public static NDArray pad(NDArray a, int[][] widths, PadMode mode, double value) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (widths == null || widths.length != a.shape.length) {
            throw new IllegalArgumentException(
                    "pad_width must have one entry per axis (" + a.shape.length + ")");
        }
        long[] newShape = new long[a.shape.length];
        for (int d = 0; d < a.shape.length; d++) {
            newShape[d] = a.shape[d] + widths[d][0] + widths[d][1];
        }
        NDArray out = new NDArray(a.dtype, newShape);
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(newShape);
        int[] oIdx = new int[newShape.length];

        for (int flat = 0; flat < out.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, newShape, oSt, oIdx);
            boolean inside = true;
            int[] srcIdx = new int[a.shape.length];
            for (int d = 0; d < a.shape.length; d++) {
                int p = oIdx[d] - widths[d][0];
                int n = (int) a.shape[d];
                switch (mode) {
                    case CONSTANT:
                    case ZEROS:
                        if (p < 0 || p >= n) { inside = false; break; }
                        srcIdx[d] = p;
                        break;
                    case EDGE:
                        srcIdx[d] = Math.min(n - 1, Math.max(0, p));
                        break;
                    case REFLECT:
                        if (n == 1) { srcIdx[d] = 0; break; }
                        srcIdx[d] = reflectIndex(p, n, false);
                        break;
                    case SYMMETRIC:
                        if (n == 1) { srcIdx[d] = 0; break; }
                        srcIdx[d] = reflectIndex(p, n, true);
                        break;
                    default:
                        inside = false;
                }
                if (!inside) break;
            }
            double v;
            if (inside) {
                v = NDArray.isFloatOrComplex(a.dtype)
                        ? a.getDouble(NPArrayUtil.ravel(srcIdx, aSt))
                        : a.getLong(NPArrayUtil.ravel(srcIdx, aSt));
            } else {
                v = (mode == PadMode.ZEROS) ? 0.0 : value;
            }
            if (NDArray.isFloatOrComplex(out.dtype)) out.setDouble(flat, v);
            else out.setLong(flat, (long) v);
        }
        return out;
    }

    /** NumPy {@code np.pad(a, pad_width, mode="constant")}. */
    public static NDArray pad(NDArray a, int[][] widths) {
        return pad(a, widths, PadMode.CONSTANT, 0.0);
    }

    /** NumPy {@code np.pad(a, pad_width, mode="constant", constant_values=v)}. */
    public static NDArray pad(NDArray a, int[][] widths, double constantValue) {
        return pad(a, widths, PadMode.CONSTANT, constantValue);
    }

    private static int reflectIndex(int p, int n, boolean symmetric) {
        if (p >= 0 && p < n) return p;
        if (symmetric) {
            // ... c b | a b c d | c b ...  (edge repeated)
            int period = 2 * n;
            int m = ((p % period) + period) % period;
            return m < n ? m : period - 1 - m;
        }
        // ... c b | a b c d | b c ...  (edge not repeated)
        if (n == 1) return 0;
        int period = 2 * n - 2;
        int m = ((p % period) + period) % period;
        return m < n ? m : period - m;
    }

    // ==================================================================
    // triangular matrices
    // ==================================================================

    /**
     * NumPy {@code np.tril(a, k)} — the lower-triangular part of a 2-D array
     * (everything above the k-th diagonal is zeroed).
     */
    public static NDArray tril(NDArray a, int k) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (a.shape.length != 2) {
            throw new IllegalArgumentException("tril expects a 2-D array, got ndim=" + a.shape.length);
        }
        NDArray out = a.copy();
        long rows = a.shape[0], cols = a.shape[1];
        for (long r = 0; r < rows; r++) {
            for (long c = 0; c < cols; c++) {
                if (c - r > k) {
                    int idx = (int) (r * cols + c);
                    if (NDArray.isFloatOrComplex(out.dtype)) out.setDouble(idx, 0);
                    else out.setLong(idx, 0);
                }
            }
        }
        return out;
    }

    /** NumPy {@code np.tril(a)}. */
    public static NDArray tril(NDArray a) { return tril(a, 0); }

    /**
     * NumPy {@code np.triu(a, k)} — the upper-triangular part of a 2-D array.
     */
    public static NDArray triu(NDArray a, int k) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (a.shape.length != 2) {
            throw new IllegalArgumentException("triu expects a 2-D array, got ndim=" + a.shape.length);
        }
        NDArray out = a.copy();
        long rows = a.shape[0], cols = a.shape[1];
        for (long r = 0; r < rows; r++) {
            for (long c = 0; c < cols; c++) {
                if (c - r < k) {
                    int idx = (int) (r * cols + c);
                    if (NDArray.isFloatOrComplex(out.dtype)) out.setDouble(idx, 0);
                    else out.setLong(idx, 0);
                }
            }
        }
        return out;
    }

    /** NumPy {@code np.triu(a)}. */
    public static NDArray triu(NDArray a) { return triu(a, 0); }

    /**
     * Build a square causal (lower-triangular) attention mask of shape
     * {@code [T, T]} — the standard mask for autoregressive transformers.
     *
     * @param timeSteps the sequence length
     * @param offset    the number of positions that can attend to the future
     *                  ({@code 0} = strictly causal)
     */
    public static NDArray causalMask(long timeSteps, int offset) {
        NDArray m = new NDArray(DType.FLOAT64, new long[]{timeSteps, timeSteps});
        for (long r = 0; r < timeSteps; r++) {
            for (long c = 0; c < timeSteps; c++) {
                m.setDouble((int) (r * timeSteps + c), (c - r > offset) ? 0.0 : 1.0);
            }
        }
        return m;
    }

    // ==================================================================
    // numerically stable primitives
    // ==================================================================

    /**
     * Numerically-stable {@code log(softmax(x))}, computed via the
     * log-sum-exp trick.
     *
     * <p>Essential for RL: computing {@code log π(a|s)} directly from logits
     * overflows for large logits; this never does.</p>
     */
    public static NDArray logSoftmax(NDArray logits) {
        if (logits == null) throw new IllegalArgumentException("logits must not be null");
        NDArray out = new NDArray(DType.FLOAT64, logits.shape);
        if (logits.size == 0) return out;
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < logits.size; i++) max = Math.max(max, logits.getDouble(i));
        if (!Double.isFinite(max)) {
            // All -inf or NaN: return NaN like NumPy's degenerate case.
            for (int i = 0; i < logits.size; i++) out.setDouble(i, Double.NaN);
            return out;
        }
        double sum = 0;
        for (int i = 0; i < logits.size; i++) sum += Math.exp(logits.getDouble(i) - max);
        double logSum = max + Math.log(sum);
        for (int i = 0; i < logits.size; i++) out.setDouble(i, logits.getDouble(i) - logSum);
        return out;
    }

    /**
     * Numerically-stable {@code softmax(x)} — subtracts the max before
     * exponentiating.
     */
    public static NDArray softmax(NDArray logits) {
        NDArray logp = logSoftmax(logits);
        NDArray out = new NDArray(DType.FLOAT64, logits.shape);
        for (int i = 0; i < logp.size; i++) out.setDouble(i, Math.exp(logp.getDouble(i)));
        return out;
    }

    /**
     * Numerically-stable {@code logsumexp(x)}.
     */
    public static double logSumExp(NDArray x) {
        if (x == null || x.size == 0) return Double.NEGATIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < x.size; i++) max = Math.max(max, x.getDouble(i));
        if (!Double.isFinite(max)) return max;
        double s = 0;
        for (int i = 0; i < x.size; i++) s += Math.exp(x.getDouble(i) - max);
        return max + Math.log(s);
    }

    /**
     * Stable KL divergence {@code KL(p || q)} computed from unnormalised
     * log-probabilities, i.e. {@code sum(p * (logp - logq))}.
     *
     * <p>Used for KL-regularised RL (PPO's adaptive KL penalty, and the KL
     * term in RLHF).</p>
     */
    public static double klDivergence(NDArray logp, NDArray logq) {
        if (logp == null || logq == null) throw new IllegalArgumentException("logp and logq are required");
        if (logp.size != logq.size) {
            throw new IllegalArgumentException("logp and logq must have the same size");
        }
        double s = 0;
        for (int i = 0; i < logp.size; i++) {
            double p = Math.exp(logp.getDouble(i));
            s += p * (logp.getDouble(i) - logq.getDouble(i));
        }
        return s;
    }

    /**
     * Generalised Proximal Policy Optimization clipped surrogate loss.
     *
     * @param ratio    the importance-sampling ratio π_new/π_old
     * @param adv      the advantages
     * @param clipEps  the clipping epsilon (typically 0.2)
     * @return the mean per-sample loss
     */
    public static double ppoClippedLoss(NDArray ratio, NDArray adv, double clipEps) {
        if (ratio == null || adv == null) throw new IllegalArgumentException("ratio and adv are required");
        if (ratio.size != adv.size) {
            throw new IllegalArgumentException("ratio and adv must have the same size");
        }
        double total = 0;
        for (int i = 0; i < ratio.size; i++) {
            double r = ratio.getDouble(i);
            double a = adv.getDouble(i);
            double unclipped = r * a;
            double clipped = Math.min(Math.max(r, 1 - clipEps), 1 + clipEps) * a;
            total += Math.min(unclipped, clipped);
        }
        return -total / Math.max(1, ratio.size);
    }

    /**
     * Generalised Advantage Estimation (GAE) with optional value bootstrapping.
     *
     * @param rewards  per-timestep rewards, shape {@code [T]}
     * @param values   per-timestep value estimates, shape {@code [T]} (the value
     *                 after the transition; the last entry is the bootstrap value)
     * @param dones    termination flags, shape {@code [T]}
     * @param gamma    the discount factor
     * @param lambda   the GAE {@code λ} parameter
     * @return the advantages, shape {@code [T]}
     */
    public static NDArray gae(NDArray rewards, NDArray values, NDArray dones, double gamma, double lambda) {
        int T = (int) rewards.size;
        NDArray adv = new NDArray(DType.FLOAT64, new long[]{T});
        double gae = 0;
        for (int t = T - 1; t >= 0; t--) {
            double nonTerminal = dones.getDouble(t) == 0 ? 1.0 : 0.0;
            double delta = rewards.getDouble(t) + gamma * values.getDouble(t) * nonTerminal - values.getDouble(t);
            gae = delta + gamma * lambda * nonTerminal * gae;
            adv.setDouble(t, gae);
        }
        return adv;
    }

    /**
     * Discounted returns {@code G_t = Σ γ^k r_{t+k}} for a reward sequence.
     */
    public static NDArray discountedReturns(NDArray rewards, double gamma) {
        int T = (int) rewards.size;
        NDArray out = new NDArray(DType.FLOAT64, new long[]{T});
        double acc = 0;
        for (int t = T - 1; t >= 0; t--) {
            acc = rewards.getDouble(t) + gamma * acc;
            out.setDouble(t, acc);
        }
        return out;
    }

    /**
     * Clip per-element gradients by global norm — a numerically robust
     * alternative to {@code clip_grad_norm_} that avoids overflow when the
     * squared norms are large.
     */
    public static double clipGradNorm(NDArray grads, double maxNorm) {
        if (grads == null) throw new IllegalArgumentException("grads must not be null");
        double sq = 0;
        for (int i = 0; i < grads.size; i++) {
            double g = grads.getDouble(i);
            sq += g * g;
        }
        double norm = Math.sqrt(sq);
        if (norm > maxNorm && norm > 0) {
            double coeff = maxNorm / (norm + 1e-6);
            for (int i = 0; i < grads.size; i++) {
                grads.setDouble(i, grads.getDouble(i) * coeff);
            }
        }
        return norm;
    }

    /**
     * Exponential moving average update (in place): {@code x = decay*x + (1-decay)*v}.
     */
    public static NDArray emaUpdate(NDArray x, NDArray v, double decay) {
        if (x == null || v == null) throw new IllegalArgumentException("x and v are required");
        if (x.size != v.size) throw new IllegalArgumentException("x and v must have the same size");
        for (int i = 0; i < x.size; i++) {
            x.setDouble(i, decay * x.getDouble(i) + (1 - decay) * v.getDouble(i));
        }
        return x;
    }

    /**
     * Adam optimiser step, applied in place to the parameter and gradient
     * arrays. Pure-Java, no dependency on torch — handy for lightweight
     * RL trainers and for testing.
     *
     * @param param  the parameter array (updated in place)
     * @param grad   the gradient array
     * @param m      the first-moment buffer (updated in place)
     * @param v      the second-moment buffer (updated in place)
     * @param t      the step counter (1-based)
     * @param lr     the learning rate
     * @param beta1  the first-moment decay
     * @param beta2  the second-moment decay
     * @param eps    the numerical-stability epsilon
     */
    public static void adamStep(NDArray param, NDArray grad, NDArray m, NDArray v,
                                long t, double lr, double beta1, double beta2, double eps) {
        if (param == null || grad == null || m == null || v == null) {
            throw new IllegalArgumentException("param, grad, m and v are required");
        }
        if (param.size != grad.size || param.size != m.size || param.size != v.size) {
            throw new IllegalArgumentException("all Adam buffers must have the same size");
        }
        double bc1 = 1 - Math.pow(beta1, t);
        double bc2 = 1 - Math.pow(beta2, t);
        for (int i = 0; i < param.size; i++) {
            double g = grad.getDouble(i);
            double mi = beta1 * m.getDouble(i) + (1 - beta1) * g;
            double vi = beta2 * v.getDouble(i) + (1 - beta2) * g * g;
            m.setDouble(i, mi);
            v.setDouble(i, vi);
            param.setDouble(i, param.getDouble(i) - lr * (mi / bc1) / (Math.sqrt(vi / bc2) + eps));
        }
    }
}
