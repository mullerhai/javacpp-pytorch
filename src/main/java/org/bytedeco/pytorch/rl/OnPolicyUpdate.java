package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distribution.Distribution;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;

import static org.bytedeco.pytorch.global.torch.clamp;
import static org.bytedeco.pytorch.global.torch.exp;
import static org.bytedeco.pytorch.global.torch.min;
import static org.bytedeco.pytorch.global.torch.randperm;

/**
 * The single on-policy update engine.
 *
 * <p><b>Why this exists.</b> {@code PPOAgent} and {@code PPOTrainer} each
 * implemented their own multi-epoch / mini-batch PPO loop. The two copies
 * already disagreed on how to flatten a batch:</p>
 * <ul>
 *   <li>{@code PPOAgent.flattenBatch()} squeezed only <em>trailing</em> size-1
 *       dims, so {@code [T,A]} stayed {@code [T,A]};</li>
 *   <li>{@code PPOTrainer.flat1d()} reshaped everything to 1-D, so
 *       {@code [T,A]} became {@code [T*A]}.</li>
 * </ul>
 *
 * <p>Since the mini-batch index tensor is derived from the <em>advantage</em>
 * length, the disagreement meant the index tensor had the wrong number of
 * rows for continuous actions — the update silently trained on mismatched
 * samples, or threw an out-of-range error.</p>
 *
 * <p>This engine slices along the <b>rollout</b> dimension only, so
 * per-sample payloads (actions, observations) survive intact, while
 * scalar-per-sample quantities (advantages, returns, log-probs) are reduced
 * to one value per sample. Both agents and trainers delegate here.</p>
 */
public final class OnPolicyUpdate {

    /** Hyper-parameters of one on-policy update. */
    public static final class Config {
        private float clipEps = 0.2f;
        private float valueCoeff = 0.5f;
        private float entropyCoeff = 0.01f;
        private float maxGradNorm = 0.5f;
        private int epochs = 4;
        private int miniBatchSize = 0;   // 0 = full batch
        private boolean normalizeAdvantage = true;

        public Config clipEps(float v) { this.clipEps = v; return this; }
        public Config valueCoeff(float v) { this.valueCoeff = v; return this; }
        public Config entropyCoeff(float v) { this.entropyCoeff = v; return this; }
        public Config maxGradNorm(float v) { this.maxGradNorm = v; return this; }
        public Config epochs(int v) { this.epochs = Math.max(1, v); return this; }
        public Config miniBatchSize(int v) { this.miniBatchSize = Math.max(0, v); return this; }
        public Config normalizeAdvantage(boolean v) { this.normalizeAdvantage = v; return this; }

        public float getClipEps() { return clipEps; }
        public float getValueCoeff() { return valueCoeff; }
        public float getEntropyCoeff() { return entropyCoeff; }
        public float getMaxGradNorm() { return maxGradNorm; }
        public int getEpochs() { return epochs; }
        public int getMiniBatchSize() { return miniBatchSize; }
        public boolean isNormalizeAdvantage() { return normalizeAdvantage; }
    }

    /** Outcome of one on-policy update, including training-quality metrics. */
    public static final class Result {
        private final Tensor loss;
        private final double approxKL;
        private final double clipFraction;
        private final double entropy;
        private final double explainedVariance;
        private final int steps;

        Result(Tensor loss, double approxKL, double clipFraction,
               double entropy, double explainedVariance, int steps) {
            this.loss = loss;
            this.approxKL = approxKL;
            this.clipFraction = clipFraction;
            this.entropy = entropy;
            this.explainedVariance = explainedVariance;
            this.steps = steps;
        }

        /** Total loss of the last mini-batch step (detached). */
        public Tensor getLoss() { return loss; }
        /** Approximate KL between the old and the new policy. */
        public double getApproxKL() { return approxKL; }
        /** Fraction of samples whose importance ratio was clipped. */
        public double getClipFraction() { return clipFraction; }
        /** Mean policy entropy. */
        public double getEntropy() { return entropy; }
        /** Explained variance of the value function (NaN when not computable). */
        public double getExplainedVariance() { return explainedVariance; }
        /** Number of gradient steps performed. */
        public int getSteps() { return steps; }
    }

    private OnPolicyUpdate() {
    }

    /**
     * Run a multi-epoch, mini-batched clipped-surrogate update.
     *
     * @param model      the actor-critic to update
     * @param optimizer  the optimizer bound to the model's parameters
     * @param states     {@code [T, obs]} observations of the rollout
     * @param actions    {@code [T]} discrete or {@code [T, A]} continuous actions
     * @param oldLogProbs {@code [T]} log-probs recorded during collection
     * @param returns    {@code [T]} discounted returns
     * @param advantages {@code [T]} advantages
     * @param config     hyper-parameters
     * @return the result, including quality metrics
     */
    public static Result run(AbstractActorCritic model, Optimizer optimizer,
                             Tensor states, Tensor actions, Tensor oldLogProbs,
                             Tensor returns, Tensor advantages, Config config) {
        if (model == null) throw new IllegalArgumentException("model must not be null");
        if (optimizer == null) throw new IllegalArgumentException("optimizer must not be null");
        if (states == null || states.isNull()) throw new IllegalArgumentException("states must not be null");
        if (actions == null || actions.isNull()) throw new IllegalArgumentException("actions must not be null");
        if (oldLogProbs == null || oldLogProbs.isNull()) throw new IllegalArgumentException("oldLogProbs must not be null");
        if (returns == null || returns.isNull()) throw new IllegalArgumentException("returns must not be null");
        if (advantages == null || advantages.isNull()) throw new IllegalArgumentException("advantages must not be null");

        // ── Per-sample normalisation ──────────────────────────────────
        // Only the *rollout* dimension is meaningful for slicing. Actions may
        // carry a trailing action dimension ([T, A]) which must survive.
        Tensor adv = RLShapes.flattenAll(advantages);
        Tensor ret = RLShapes.flattenAll(returns);
        Tensor oldLp = RLShapes.flattenAll(oldLogProbs);

        long T = adv.numel();
        if (T == 0) {
            throw new IllegalStateException("empty rollout: advantages has no elements");
        }
        if (ret.numel() != T || oldLp.numel() != T) {
            throw new IllegalArgumentException(
                    "returns/oldLogProbs must have one element per sample (got "
                            + ret.numel() + "/" + oldLp.numel() + " vs " + T + " advantages)");
        }

        Tensor advFull = config.isNormalizeAdvantage() ? RLMath.normalizeAdvantages(adv) : adv;

        // Per-sample action tensor: [T] for discrete, [T, A] for continuous.
        Tensor actFull = actions.dim() == 0 ? actions.reshape(1) : actions;

        int mb = config.getMiniBatchSize() > 0 ? config.getMiniBatchSize() : (int) T;
        if (mb > T) mb = (int) T;
        if (mb < 1) mb = 1;

        Tensor lastLoss = null;
        double lastKL = Double.NaN;
        double lastClipFrac = Double.NaN;
        double lastEntropy = Double.NaN;
        double lastEV = Double.NaN;
        int steps = 0;

        for (int epoch = 0; epoch < config.getEpochs(); epoch++) {
            Tensor perm = randperm(T);
            for (long start = 0; start < T; start += mb) {
                long end = Math.min(start + mb, T);
                long len = end - start;
                Tensor idx = perm.narrow(0, start, len);

                Tensor sMb = indexSelectSample(states, idx);
                Tensor aMb = indexSelectSample(actFull, idx);
                Tensor oldMb = oldLp.index_select(0, idx);
                Tensor advMb = advFull.index_select(0, idx);
                Tensor retMb = ret.index_select(0, idx);

                Step step = singleStep(model, optimizer, sMb, aMb, oldMb, retMb, advMb, config);
                lastLoss = step.loss;
                lastKL = step.approxKL;
                lastClipFrac = step.clipFraction;
                lastEntropy = step.entropy;
                lastEV = step.explainedVariance;
                steps++;
            }
        }
        return new Result(lastLoss, lastKL, lastClipFrac, lastEntropy, lastEV, steps);
    }

    /**
     * Select the leading {@code len} rows of {@code t} along the rollout
     * dimension.
     *
     * <p>For a {@code [T]} tensor this is a plain row selection. For a
     * {@code [T, ...]} tensor it selects whole samples, keeping the
     * per-sample payload intact — unlike {@code flattenAll}, which would
     * destroy it.</p>
     */
    private static Tensor indexSelectSample(Tensor t, Tensor idx) {
        if (t == null || t.isNull()) {
            return null;
        }
        if (t.dim() == 0) {
            return t;
        }
        return t.index_select(0, idx);
    }

    /** One gradient step. */
    private static final class Step {
        final Tensor loss;
        final double approxKL;
        final double clipFraction;
        final double entropy;
        final double explainedVariance;

        Step(Tensor loss, double approxKL, double clipFraction,
             double entropy, double explainedVariance) {
            this.loss = loss;
            this.approxKL = approxKL;
            this.clipFraction = clipFraction;
            this.entropy = entropy;
            this.explainedVariance = explainedVariance;
        }
    }

    private static Step singleStep(AbstractActorCritic model, Optimizer optimizer,
                                   Tensor states, Tensor actions, Tensor oldLogProbs,
                                   Tensor returns, Tensor advNorm, Config config) {
        Distribution dist = model.getDistribution(states);

        // ── log-probs ─────────────────────────────────────────────────
        // Discrete Categorical.log_prob is already per-sample ([B]).
        // Continuous / multi-dim actions keep a trailing action axis that
        // must be summed — but only over the ACTION axis, never over the
        // sample axis.
        Tensor rawLogProb = dist.log_prob(actions);
        Tensor newLogProbs = reduceActionDim(rawLogProb, actions);

        Tensor ratio = exp(newLogProbs.sub(oldLogProbs));
        Tensor surr1 = ratio.mul(advNorm);
        Tensor surr2 = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - config.getClipEps())),
                new ScalarOptional(new Scalar(1.0 + config.getClipEps()))).mul(advNorm);
        Tensor actorLoss = min(surr1, surr2).mean().neg();

        Tensor values = reduceActionDim(model.getValue(states), null);
        Tensor criticLoss = RLMath.valueLoss(values, returns);

        Tensor entropy = dist.entropy().mean();

        Tensor totalLoss = actorLoss
                .add(criticLoss.mul(new Scalar(config.getValueCoeff())))
                .sub(entropy.mul(new Scalar(config.getEntropyCoeff())));

        // ── metrics (computed before the graph is consumed) ──────────
        double kl = RLMath.approxKL(oldLogProbs, newLogProbs.detach());
        double clipFrac = RLMath.clipFraction(ratio.detach(), config.getClipEps());
        double ent = entropy.item().toDouble();
        double ev = RLMath.explainedVariance(returns, values.detach());

        optimizer.zero_grad();
        totalLoss.backward();
        org.bytedeco.pytorch.global.torch.clip_grad_norm_(model.parameters(), config.getMaxGradNorm());
        optimizer.step();

        // ── lifetime ──────────────────────────────────────────────────
        // The returned loss must not reference any tensor we are about to
        // release. clone() gives it its own storage.
        Tensor out = totalLoss.detach().clone();

        closeIfOwned(totalLoss);
        closeIfOwned(actorLoss);
        closeIfOwned(criticLoss);
        closeIfOwned(entropy);
        closeIfOwned(ratio);
        closeIfOwned(surr1);
        closeIfOwned(surr2);
        closeIfOwned(newLogProbs);
        closeIfOwned(rawLogProb);
        closeIfOwned(values);

        return new Step(out, kl, clipFrac, ent, ev);
    }

    /**
     * Reduce a per-element tensor to one value per sample.
     *
     * <p>For a discrete action distribution, {@code log_prob} already has
     * shape {@code [B]} — summing there would collapse the batch to a
     * scalar. For a continuous distribution it is {@code [B, A]} and the
     * trailing action axis must be summed.</p>
     *
     * @param logProb the raw log-prob tensor
     * @param actions the actions it was evaluated for, used to disambiguate
     */
    private static Tensor reduceActionDim(Tensor logProb, Tensor actions) {
        if (logProb == null || logProb.isNull()) {
            return null;
        }
        // Discrete: log_prob.dim() == 1 already → one value per sample.
        if (logProb.dim() <= 1) {
            return logProb;
        }
        // Continuous: log_prob is [B, A] → sum over the action axis.
        return logProb.sum(-1);
    }

    private static void closeIfOwned(Tensor t) {
        if (t != null && !t.isNull()) {
            try {
                t.close();
            } catch (Throwable ignored) {
            }
        }
    }
}
