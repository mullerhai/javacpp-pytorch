package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.mse_loss;

/**
 * Numerical helpers shared by every RL algorithm.
 *
 * <p>Each helper here exists because at least one algorithm previously had
 * its own (buggy) copy of it. Keeping a single implementation is what makes
 * "the same loss" mean the same thing across PPO / A2C / GRPO / RLOO.</p>
 */
public final class RLMath {

    /** Guard added to the standard deviation to avoid division by zero. */
    public static final double STD_EPS = 1e-8;

    private RLMath() {
    }

    /**
     * Normalize advantages to zero mean and unit variance.
     *
     * <p><b>Why not {@code torch.std()}?</b> {@code torch.std()} uses the
     * Bessel correction (ddof = 1), so for a single sample it returns
     * {@code NaN}. A rollout of one step — or a mini-batch of one step —
     * would then poison the entire update with {@code NaN}, silently, with
     * no exception raised. This implementation follows Python's
     * {@code torch.std()} exactly (Bessel correction, ddof = 1), with an
     * explicit single-sample fallback.</p>
     *
     * @param advantages any shape; flattened internally
     * @return the normalized tensor, with the same number of elements
     */
    public static Tensor normalizeAdvantages(Tensor advantages) {
        if (advantages == null || advantages.isNull()) {
            return null;
        }
        Tensor flat = RLShapes.flattenAll(advantages);
        if (flat.numel() < 2) {
            // Single sample: the only meaningful normalization is centering.
            return flat.sub(flat.mean());
        }
        Tensor mean = flat.mean();
        // ★ Python parity ★ — SB3 does:
        //
        //     advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        //
        // and `torch.std()` uses the **Bessel correction** (ddof = 1):
        //
        //     std = sqrt( sum((x - mean)^2) / (n - 1) )
        //
        // The Java port used the *population* variance (ddof = 0), which is
        // smaller by the factor sqrt((n-1)/n).  With a mini-batch of 64
        // samples that is a 0.8% difference in the advantage scale — small,
        // but it compounds over the 320 gradient steps of every rollout and
        // makes the learned weights drift away from Python's.
        //
        // The ddof = 0 fallback is only kept for the degenerate
        // single-sample case, which Python never reaches because it guards
        // the division with `if len(advantages) > 1`.
        Tensor var = flat.sub(mean).pow(new Scalar(2.0)).sum()
                .div(new Scalar((double) (flat.numel() - 1)));
        Tensor std = var.sqrt().add(new Scalar(STD_EPS));
        return flat.sub(mean).div(std);
    }

    /**
     * Explained variance of the value predictions.
     *
     * <p>{@code 1 - Var(returns - values) / Var(returns)}. A critic that
     * explains nothing scores 0; a critic worse than the mean scores
     * negative. Values in the range {@code (0,1)} indicate a healthy
     * critic.</p>
     */
    public static double explainedVariance(Tensor returns, Tensor values) {
        if (returns == null || returns.isNull() || values == null || values.isNull()) {
            return Double.NaN;
        }
        Tensor r = RLShapes.flattenAll(returns);
        Tensor v = RLShapes.flattenAll(values);
        if (r.numel() != v.numel() || r.numel() < 2) {
            return Double.NaN;
        }
        Tensor diff = r.sub(v);
        Tensor varR = r.sub(r.mean()).pow(new Scalar(2.0)).mean();
        double varRd = varR.item().toDouble();
        if (varRd <= 0.0) {
            return Double.NaN;
        }
        double varDiff = diff.sub(diff.mean()).pow(new Scalar(2.0)).mean().item().toDouble();
        return 1.0 - varDiff / varRd;
    }

    /**
     * Mean squared error between two tensors of identical element count.
     */
    public static Tensor valueLoss(Tensor predictions, Tensor targets) {
        Tensor p = RLShapes.flattenAll(predictions);
        Tensor t = RLShapes.flattenAll(targets);
        return mse_loss(p, t);
    }

    /**
     * Mean squared error between two tensors.
     *
     * <p>Alias of {@link #valueLoss(Tensor, Tensor)} under the name used by
     * {@code torch.nn.functional.mse_loss}. The off-policy algorithms (SAC,
     * TD3, DDPG) use it for their critic losses.</p>
     *
     * <p>Both tensors are flattened first, so a {@code [batch, 1]} prediction
     * and a {@code [batch]} target compare element-wise as PyTorch does.</p>
     */
    public static Tensor mseLoss(Tensor predictions, Tensor targets) {
        return valueLoss(predictions, targets);
    }

    /**
     * Huber (smooth L1) loss between two tensors of identical element count.
     *
     * <p>Mirrors {@code torch.nn.functional.smooth_l1_loss} with
     * {@code beta = 1.0}:</p>
     *
     * <pre>
     *   L(x) = 0.5·x²          if |x| &lt; 1
     *        = |x| - 0.5       otherwise
     *   loss = mean(L(pred - target))
     * </pre>
     *
     * <p>DQN uses this instead of the MSE because the Bellman target is noisy:
     * the quadratic term would let a few large errors dominate the gradient.</p>
     *
     * @param predictions the predicted values
     * @param targets     the target values
     * @return a scalar tensor holding the mean loss
     */
    public static Tensor smoothL1Loss(Tensor predictions, Tensor targets) {
        Tensor p = RLShapes.flattenAll(predictions);
        Tensor t = RLShapes.flattenAll(targets);
        Tensor diff = p.sub(t);
        Tensor absDiff = diff.abs();
        // 0.5·x² for |x| < 1, |x| - 0.5 otherwise.
        Tensor quadratic = absDiff.mul(absDiff).mul(new Scalar(0.5));
        Tensor linear = absDiff.sub(new Scalar(0.5));
        Tensor perElement = org.bytedeco.pytorch.global.torch.where(
                absDiff.lt(new Scalar(1.0)), quadratic, linear);
        return perElement.mean();
    }

    /**
     * Approximate KL divergence between the old and the new policy.
     *
     * <p>Uses Schulman's k3 estimator, exactly like Python SB3:</p>
     *
     * <pre>
     *   kl = mean( (ratio - 1) - log_ratio ),   ratio = exp(log p_new - log p_old)
     * </pre>
     *
     * <p>The k3 estimator is always non-negative: expanding
     * {@code (e^d - 1) - d} for {@code d = log p_new - log p_old} gives
     * {@code d^2/2 + O(d^3)} around zero. The naive
     * {@code mean(log p_old - log p_new)} is only a first-order approximation
     * and comes out negative for a policy that moved slightly — a nonsensical
     * value for a KL divergence, which then breaks the {@code target_kl}
     * early-stopping criterion.</p>
     *
     * @param oldLogProbs log-probs recorded when the rollout was collected
     * @param newLogProbs log-probs under the current policy
     */
    public static double approxKL(Tensor oldLogProbs, Tensor newLogProbs) {
        if (oldLogProbs == null || oldLogProbs.isNull()
                || newLogProbs == null || newLogProbs.isNull()) {
            return Double.NaN;
        }
        Tensor o = RLShapes.flattenAll(oldLogProbs);
        Tensor n = RLShapes.flattenAll(newLogProbs);
        if (o.numel() != n.numel() || o.numel() == 0) {
            return Double.NaN;
        }
        try {
            // logRatio = log p_new - log p_old;  ratio = exp(logRatio)
            Tensor logRatio = n.sub(o);
            Tensor ratio = logRatio.exp();
            // k3 = (ratio - 1) - logRatio
            Tensor k3 = ratio.sub(new Scalar(1.0)).sub(logRatio);
            return k3.mean().item().toDouble();
        } catch (Throwable t) {
            return o.sub(n).mean().item().toDouble();
        }
    }

    /**
     * Fraction of samples whose importance ratio fell outside the clip range.
     *
     * <p>Values far above 0 (say &gt; 0.3) mean the learning rate is too
     * high for the trust region — the classic symptom of PPO collapse.</p>
     *
     * @param ratio the importance ratio {@code exp(new - old)}
     * @param clipEps the clipping half-width
     */
    public static double clipFraction(Tensor ratio, float clipEps) {
        if (ratio == null || ratio.isNull()) {
            return Double.NaN;
        }
        Tensor r = RLShapes.flattenAll(ratio);
        if (r.numel() == 0) {
            return Double.NaN;
        }
        double lo = 1.0 - clipEps;
        double hi = 1.0 + clipEps;
        long clipped = 0;
        long total = r.numel();
        for (long i = 0; i < total; i++) {
            double v = r.select(0, i).item().toDouble();
            if (v < lo || v > hi) {
                clipped++;
            }
        }
        return (double) clipped / (double) total;
    }

    /**
     * Clamp a tensor into {@code [lo, hi]}.
     */
    public static Tensor clamp(Tensor t, double lo, double hi) {
        if (t == null || t.isNull()) {
            return null;
        }
        return org.bytedeco.pytorch.global.torch.clamp(t,
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(lo)),
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(hi)));
    }

    /**
     * True when the tensor contains any NaN or infinity.
     *
     * <p>Used by the benchmark harness to turn a silently-poisoned training
     * run into a loud failure.</p>
     */
    public static boolean hasNonFinite(Tensor t) {
        if (t == null || t.isNull()) {
            return false;
        }
        Tensor flat = RLShapes.flattenAll(t);
        long n = flat.numel();
        for (long i = 0; i < n; i++) {
            double v = flat.select(0, i).item().toDouble();
            if (Double.isNaN(v) || Double.isInfinite(v)) {
                return true;
            }
        }
        return false;
    }
}
