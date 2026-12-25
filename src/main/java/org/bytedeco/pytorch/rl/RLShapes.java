package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.Tensor;

/**
 * Shape helpers shared by every RL algorithm.
 *
 * <p><b>Why this exists.</b> The RL module historically had three different
 * "flatten the batch dimension" implementations:</p>
 * <ul>
 *   <li>{@code PPOAgent.flattenBatch()} — squeezes <em>trailing</em> size-1 dims
 *       only, so {@code [T,1] -> [T]} but {@code [T,A] -> [T,A]}.</li>
 *   <li>{@code PPOTrainer.flat1d()} — squeezes trailing size-1 dims and then
 *       <em>reshapes everything</em> to 1-D, so {@code [T,A] -> [T*A]}.</li>
 *   <li>{@code GRPOAgent} — used a bare {@code squeeze(-1)}, which throws on
 *       0-d tensors and silently mis-shapes {@code [T,1]} vs {@code [T]}.</li>
 * </ul>
 *
 * <p>Those three disagree exactly where it matters: the mini-batch loop
 * slices {@code actions} with the index tensor derived from the
 * <em>advantages</em> length. If the two disagree on how to flatten, the
 * index tensor has the wrong number of rows and the update silently trains
 * on mismatched samples — or crashes.</p>
 *
 * <p>This class provides <b>one</b> definition of each operation, and the
 * algorithm implementations delegate to it.</p>
 */
public final class RLShapes {

    private RLShapes() {
    }

    /**
     * Collapse trailing size-1 dimensions and guarantee rank &ge; 1.
     *
     * <p>{@code [T,1] -> [T]}, {@code [T,1,1] -> [T]}, {@code [] -> [1]}.
     * A trailing dimension larger than 1 is preserved, so a continuous
     * action {@code [T,A]} stays {@code [T,A]}.</p>
     *
     * <p>This is the correct operation for <b>per-sample</b> quantities
     * (actions, log-probs, advantages, returns): their leading dimension
     * indexes the rollout, and only degenerate trailing dims should go
     * away.</p>
     */
    public static Tensor flattenBatch(Tensor t) {
        if (t == null || t.isNull()) {
            return null;
        }
        Tensor x = t;
        while (x.dim() > 1 && x.size(x.dim() - 1) == 1) {
            x = x.squeeze(x.dim() - 1);
        }
        if (x.dim() == 0) {
            x = x.reshape(1);
        }
        return x;
    }

    /**
     * Flatten <b>everything</b> to a single 1-D tensor.
     *
     * <p>Only correct for quantities that are genuinely scalar-per-sample
     * (rewards, advantages, returns, log-probs). Never use it on actions or
     * observations, whose per-sample payload must survive.</p>
     */
    public static Tensor flattenAll(Tensor t) {
        if (t == null || t.isNull()) {
            return null;
        }
        Tensor x = t;
        while (x.dim() > 1 && x.size(x.dim() - 1) == 1) {
            x = x.squeeze(x.dim() - 1);
        }
        if (x.dim() == 0) {
            x = x.reshape(1);
        }
        if (x.dim() > 1) {
            x = x.reshape(-1);
        }
        return x;
    }

    /**
     * Guarantee rank &ge; 1 without touching non-degenerate dimensions.
     *
     * <p>{@code [] -> [1]}, everything else unchanged.</p>
     */
    public static Tensor atLeast1D(Tensor t) {
        if (t == null || t.isNull()) {
            return null;
        }
        return t.dim() == 0 ? t.reshape(1) : t;
    }

    /**
     * Number of rollout steps (the leading dimension of a stacked buffer).
     */
    public static long rolloutLength(Tensor t) {
        if (t == null || t.isNull() || t.dim() == 0) {
            return 0;
        }
        return t.size(0);
    }

    /**
     * Slice the leading dimension of {@code t} at {@code index}.
     *
     * <p>Squeezes a trailing size-1 dimension so that a value head of shape
     * {@code [B,1]} yields {@code [B]} — matching what the loss functions
     * expect. Unlike a bare {@code squeeze(-1)} this is safe on 0-d and
     * 1-d tensors.</p>
     */
    public static Tensor selectSample(Tensor t, long index) {
        if (t == null || t.isNull()) {
            return null;
        }
        Tensor x = t.dim() == 0 ? t.reshape(1) : t;
        Tensor s = x.select(0, index);
        while (s.dim() > 1 && s.size(s.dim() - 1) == 1) {
            s = s.squeeze(s.dim() - 1);
        }
        if (s.dim() == 0) {
            s = s.reshape(1);
        }
        return s;
    }

    /**
     * Expand a scalar/1-element tensor to a broadcastable {@code [n]} tensor.
     */
    public static Tensor broadcastTo(Tensor t, long n) {
        if (t == null || t.isNull()) {
            return null;
        }
        Tensor x = flattenAll(t);
        if (x.numel() == n) {
            return x;
        }
        if (x.numel() == 1) {
            return x.expand(new long[]{n});
        }
        return x;
    }
}
