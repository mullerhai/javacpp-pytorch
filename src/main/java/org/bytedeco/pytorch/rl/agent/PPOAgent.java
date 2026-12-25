package org.bytedeco.pytorch.rl.agent;
import org.bytedeco.pytorch.data.transforms.*;
import org.bytedeco.pytorch.optim.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.distribution.Distribution;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.GAE;
import org.bytedeco.pytorch.rl.OnPolicyUpdate;
import org.bytedeco.pytorch.rl.ReplayBuffer;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;
import org.bytedeco.pytorch.rl.critic.ActorCritic;
import org.bytedeco.pytorch.rl.critic.CartPoleActorCritic;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * Proximal Policy Optimization (clipped surrogate + value + entropy).
 *
 * <p>Supports discrete ({@link CartPoleActorCritic}) and continuous
 * ({@link ActorCritic}) action spaces. Prefer the full constructor or
 * {@link #create} so the optimizer is bound to the live model parameters.
 */
public class PPOAgent extends AbstractRLAgent {
    private final float clipEps;
    private final float gamma;
    private final float gaeLambda;
    private final float entropyCoeff;
    private final float valueCoeff;
    private final float maxGradNorm;
    /** Number of PPO epochs over the same rollout (default 4). */
    private final int ppoEpochs;
    /** Mini-batch size within an epoch; 0 = full batch. */
    private final int miniBatchSize;
    /** Running observation normalizer (optional; enabled by default for classic control). */
    private final RunningMeanStd obsNormalizer;
    private boolean normalizeObs;

    public PPOAgent(AbstractActorCritic model,
                    Optimizer optimizer,
                    ReplayBuffer replayBuffer,
                    float clipEps,
                    float gamma,
                    float gaeLambda,
                    float entropyCoeff,
                    float valueCoeff,
                    float maxGradNorm) {
        this(model, optimizer, replayBuffer, clipEps, gamma, gaeLambda, entropyCoeff,
                valueCoeff, maxGradNorm, 4, 0, true);
    }

    public PPOAgent(AbstractActorCritic model,
                    Optimizer optimizer,
                    ReplayBuffer replayBuffer,
                    float clipEps,
                    float gamma,
                    float gaeLambda,
                    float entropyCoeff,
                    float valueCoeff,
                    float maxGradNorm,
                    int ppoEpochs,
                    int miniBatchSize,
                    boolean normalizeObs) {
        super(model, optimizer, replayBuffer);
        this.clipEps = clipEps;
        this.gamma = gamma;
        this.gaeLambda = gaeLambda;
        this.entropyCoeff = entropyCoeff;
        this.valueCoeff = valueCoeff;
        this.maxGradNorm = maxGradNorm;
        this.ppoEpochs = Math.max(1, ppoEpochs);
        this.miniBatchSize = Math.max(0, miniBatchSize);
        this.normalizeObs = normalizeObs;
        this.obsNormalizer = new RunningMeanStd(model != null ? guessStateDim(model) : 4);
    }

    public PPOAgent(AbstractActorCritic model, Optimizer optimizer, ReplayBuffer replayBuffer) {
        this(model, optimizer, replayBuffer, 0.2f, 0.99f, 0.95f, 0.01f, 0.5f, 0.5f);
    }

    /** Discrete or continuous agent with default PPO hyper-parameters. */
    public PPOAgent(long stateDim, long actionDim, AbstractActorCritic.ActionSpaceType actionSpaceType) {
        this(build(stateDim, actionDim, actionSpaceType, 3e-4f),
                0.2f, 0.99f, 0.95f, 0.01f, 0.5f, 0.5f, 4, 64, true);
    }

    public static PPOAgent create(long stateDim, long actionDim,
                                  AbstractActorCritic.ActionSpaceType actionSpaceType) {
        return new PPOAgent(stateDim, actionDim, actionSpaceType);
    }

    public static PPOAgent create(long stateDim, long actionDim,
                                  AbstractActorCritic.ActionSpaceType actionSpaceType,
                                  float lr, float clipEps, float gamma, float gaeLambda,
                                  float entropyCoeff, float valueCoeff, float maxGradNorm) {
        return new PPOAgent(build(stateDim, actionDim, actionSpaceType, lr),
                clipEps, gamma, gaeLambda, entropyCoeff, valueCoeff, maxGradNorm, 4, 64, true);
    }

    /** Full factory including multi-epoch / mini-batch / obs-norm knobs. */
    public static PPOAgent create(long stateDim, long actionDim,
                                  AbstractActorCritic.ActionSpaceType actionSpaceType,
                                  float lr, float clipEps, float gamma, float gaeLambda,
                                  float entropyCoeff, float valueCoeff, float maxGradNorm,
                                  int ppoEpochs, int miniBatchSize, boolean normalizeObs) {
        return new PPOAgent(build(stateDim, actionDim, actionSpaceType, lr),
                clipEps, gamma, gaeLambda, entropyCoeff, valueCoeff, maxGradNorm,
                ppoEpochs, miniBatchSize, normalizeObs);
    }

    private PPOAgent(Object[] built, float clipEps, float gamma, float gaeLambda,
                     float entropyCoeff, float valueCoeff, float maxGradNorm) {
        this(built, clipEps, gamma, gaeLambda, entropyCoeff, valueCoeff, maxGradNorm, 4, 64, true);
    }

    private PPOAgent(Object[] built, float clipEps, float gamma, float gaeLambda,
                     float entropyCoeff, float valueCoeff, float maxGradNorm,
                     int ppoEpochs, int miniBatchSize, boolean normalizeObs) {
        super((AbstractActorCritic) built[0], (Optimizer) built[1], new ReplayBuffer());
        this.clipEps = clipEps;
        this.gamma = gamma;
        this.gaeLambda = gaeLambda;
        this.entropyCoeff = entropyCoeff;
        this.valueCoeff = valueCoeff;
        this.maxGradNorm = maxGradNorm;
        this.ppoEpochs = Math.max(1, ppoEpochs);
        this.miniBatchSize = Math.max(0, miniBatchSize);
        this.normalizeObs = normalizeObs;
        this.obsNormalizer = new RunningMeanStd(guessStateDim((AbstractActorCritic) built[0]));
    }

    private static long guessStateDim(AbstractActorCritic model) {
        try {
            return model.getStateDim();
        } catch (Throwable t) {
            return 4;
        }
    }

    private static Object[] build(long stateDim, long actionDim,
                                  AbstractActorCritic.ActionSpaceType actionSpaceType, float lr) {
        AbstractActorCritic model = actionSpaceType == AbstractActorCritic.ActionSpaceType.CONTINUOUS
                ? new ActorCritic(stateDim, actionDim)
                : new CartPoleActorCritic(stateDim, actionDim);
        AdamOptions opt = new AdamOptions();
        opt.lr().put(lr);
        return new Object[]{model, new Adam(model.parameters(), opt)};
    }

    @Override
    public Tensor trainStep() {
        ReplayBuffer buffer = super.getReplayBuffer();
        if (buffer.size() == 0) {
            throw new IllegalStateException("PPO replay buffer is empty");
        }
        // Prefer precomputed advantages/returns (push / build); otherwise require caller to update(...)
        Tensor advantages = buffer.getAdvantages();
        Tensor returns = buffer.getReturns();
        if (advantages == null || returns == null) {
            throw new IllegalStateException(
                    "PPO trainStep() needs precomputed advantages/returns. "
                            + "Call buffer.build(...) or buffer.push(...), or use update(...)");
        }
        return update(buffer.getStates(), buffer.getActions(), buffer.getLogProbs(), returns, advantages);
    }

    /**
     * Multi-epoch PPO update on a batch already stacked as tensors.
     * Runs {@link #ppoEpochs} passes; each pass optionally splits into mini-batches.
     *
     * <p>Delegates to the shared {@link OnPolicyUpdate} engine so that the
     * agent and the trainer cannot drift apart.</p>
     *
     * @return detached total loss from the last mini-batch step
     */
    public Tensor update(Tensor states, Tensor actions, Tensor oldLogProbs,
                         Tensor returns, Tensor advantages) {
        OnPolicyUpdate.Config cfg = new OnPolicyUpdate.Config()
                .clipEps(clipEps)
                .valueCoeff(valueCoeff)
                .entropyCoeff(entropyCoeff)
                .maxGradNorm(maxGradNorm)
                .epochs(ppoEpochs)
                .miniBatchSize(miniBatchSize)
                .normalizeAdvantage(true);
        OnPolicyUpdate.Result r = OnPolicyUpdate.run(super.getModel(), super.optimizer,
                states, actions, oldLogProbs, returns, advantages, cfg);
        lastMetrics = r;
        return r.getLoss();
    }

    /** Metrics of the most recent {@link #update} call (may be {@code null}). */
    private OnPolicyUpdate.Result lastMetrics;

    /** Metrics of the most recent update — KL, clip fraction, entropy, explained variance. */
    public OnPolicyUpdate.Result getLastMetrics() { return lastMetrics; }

    /** Mean/std normalize; if variance ~0 or numel&lt;2, just center (or pass through). */
    static Tensor normalizeAdvantages(Tensor advantages) {
        return org.bytedeco.pytorch.rl.RLMath.normalizeAdvantages(advantages);
    }

    /** Collapse trailing size-1 dims and ensure at least 1D: [T,1]→[T], 0D→[1]. */
    static Tensor flattenBatch(Tensor t) {
        return org.bytedeco.pytorch.rl.RLShapes.flattenBatch(t);
    }

    @Override
    public Tensor[] sample(Tensor state) {
        AbstractActorCritic m = super.getModel();
        m.train(true);
        Tensor st = maybeNormalizeObs(state, /*updateStats*/true);
        Distribution dist = m.getDistribution(st);
        Tensor action = dist.sample();
        Tensor logProb = sumActionLogProb(dist.log_prob(action));
        Tensor value = m.getValue(st);
        return new Tensor[]{
                action.detach().clone(),
                logProb.detach().clone(),
                value.detach().clone()
        };
    }

    /**
     * Normalize a raw observation with the running mean/std (and optionally update stats).
     * Call this before pushing states into the buffer so train-time states match sample-time.
     */
    public Tensor normalizeObs(Tensor state) {
        return maybeNormalizeObs(state, /*updateStats*/false);
    }

    /** Update running stats from a raw observation batch without returning normalized values. */
    public void updateObsStats(Tensor state) {
        if (normalizeObs && obsNormalizer != null) {
            obsNormalizer.update(state);
        }
    }

    private Tensor maybeNormalizeObs(Tensor state, boolean updateStats) {
        if (!normalizeObs || obsNormalizer == null) return state;
        if (updateStats) obsNormalizer.update(state);
        return obsNormalizer.normalize(state);
    }

    public void setNormalizeObs(boolean enabled) { this.normalizeObs = enabled; }
    public boolean isNormalizeObs() { return normalizeObs; }
    public RunningMeanStd getObsNormalizer() { return obsNormalizer; }
    public int getPpoEpochs() { return ppoEpochs; }
    public int getMiniBatchSize() { return miniBatchSize; }

    /**
     * GAE helper — delegates to {@link GAE#compute} (supports values length T or T+1).
     *
     * @param masks 1 = continue, 0 = done
     */
    public static Tensor[] computeGAE(Tensor rewards, Tensor values, Tensor masks,
                                      float gamma, float tau) {
        return GAE.compute(rewards, values, masks, gamma, tau);
    }

    public static Tensor computePPOLoss(Distribution dist, Tensor actions, Tensor oldLogProbs,
                                        Tensor advantages, float clipEps) {
        Tensor logProb = sumActionLogProb(dist.log_prob(actions));
        Tensor ratio = exp(logProb.sub(oldLogProbs));
        Tensor surr1 = ratio.mul(advantages);
        Tensor surr2 = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - clipEps)),
                new ScalarOptional(new Scalar(1.0 + clipEps))).mul(advantages);
        return min(surr1, surr2).mean().neg();
    }

    /**
     * Sum log-probs over action dimensions only.
     * Discrete Categorical log_prob is already per-sample (no action dim) — do not sum.
     * Continuous / multi-dim actions keep a trailing action axis that must be reduced.
     */
    static Tensor sumActionLogProb(Tensor logProb) {
        if (logProb == null || logProb.isNull()) {
            return null;
        }
        if (logProb.dim() <= 1) {
            return logProb;
        }
        return logProb.sum(-1);
    }

    public float getClipEps() { return clipEps; }
    public float getGamma() { return gamma; }
    public float getGaeLambda() { return gaeLambda; }
    public float getEntropyCoeff() { return entropyCoeff; }
    public Optimizer getOptimizer() { return optimizer; }

    @Override
    public void close() {
        super.close();
    }
}
