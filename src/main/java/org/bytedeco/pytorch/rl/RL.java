package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.agent.AbstractRLAgent;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;
import org.bytedeco.pytorch.rl.env.Env;
import org.bytedeco.pytorch.rl.env.EnvFactory;
import org.bytedeco.pytorch.rl.trainer.RLTrainer;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Top-level reinforcement-learning facade.
 *
 * <h2>Why (P1-1)</h2>
 *
 * <p>Python users write:</p>
 * <pre>{@code
 * import torchrl
 * env = torchrl.envs.TransformedEnv(torchrl.envs.CartPoleEnv(), ...)
 * policy = torchrl.modules.GatedPolicyNet(...)
 * collector = torchrl.collectors.SyncDataCollector(env, policy, ...)
 * buffer = torchrl.data.ReplayBuffer(...)
 * loss = torchrl.objectives.PPOLoss(...)
 * }</pre>
 *
 * <p>The Java module had no equivalent — every user had to hand-assemble an
 * environment, an agent, a buffer and a trainer, and each combination had
 * slightly different conventions. This class provides one place where the
 * four are wired together with a consistent contract.</p>
 *
 * <h2>Contract</h2>
 * <ul>
 *   <li>{@link #collect(int)} — run the environment for N steps, filling the
 *       agent's replay buffer.</li>
 *   <li>{@link #train()} — one on-policy update over the collected rollout.</li>
 *   <li>{@link #train(int)} — repeat {@link #train()} and clear the buffer
 *       between iterations, the standard on-policy loop.</li>
 * </ul>
 *
 * <p>The facade owns the buffer and the metrics; the agent owns the model
 * and the optimizer. {@link #close()} releases everything the facade owns
 * (the agent releases the model and the optimizer).</p>
 */
public class RL implements AutoCloseable {

    private final AbstractActorCritic model;
    private final Optimizer optimizer;
    private final ReplayBuffer buffer;
    private final Env env;
    private final RLMetrics metrics = new RLMetrics();
    private final int rolloutLength;

    private Tensor lastObservation;
    private double currentEpisodeReturn;
    private boolean closed;

    /**
     * @param model        the actor-critic
     * @param optimizer    the optimizer bound to the model's parameters
     * @param buffer       the experience buffer
     * @param env          the environment to roll out in
     * @param rolloutLength number of steps collected per {@link #collect(int)}
     */
    public RL(AbstractActorCritic model, Optimizer optimizer, ReplayBuffer buffer,
              Env env, int rolloutLength) {
        this.model = Objects.requireNonNull(model, "model");
        this.optimizer = optimizer;
        this.buffer = Objects.requireNonNull(buffer, "buffer");
        this.env = env;
        this.rolloutLength = Math.max(1, rolloutLength);
    }

    /**
     * Build a facade around an existing agent, using the agent's own model,
     * optimizer and buffer.
     */
    public RL(AbstractRLAgent agent, Env env, int rolloutLength) {
        this(Objects.requireNonNull(agent, "agent").getModel(),
                agent.getOptimizer(),
                agent.getReplayBuffer(),
                env,
                rolloutLength);
    }

    /**
     * Collect {@code steps} transitions into the replay buffer.
     *
     * <p>Each step samples an action from the policy, steps the environment,
     * and records {@code (state, action, reward, logProb, value, done)}.</p>
     *
     * @param steps number of environment steps
     * @return the number of steps actually collected
     */
    public int collect(int steps) {
        if (closed) throw new IllegalStateException("RL facade is closed");
        int n = 0;
        for (int i = 0; i < steps; i++) {
            Tensor state = lastObservation != null ? lastObservation : resetObservation();
            if (state == null || state.isNull()) {
                break;
            }
            // Keep our own handle on the observation: the env may reuse its
            // buffer for the next step.
            lastObservation = state.detach().clone();

            Tensor[] sampled = sampleAction(state);
            Tensor action = sampled[0];
            Tensor logProb = sampled[1];
            Tensor value = sampled[2];

            StepResult result = env.step(toDiscreteAction(action));
            double reward = result.reward();
            boolean terminated = result.terminated();
            boolean truncated = result.truncated();

            Tensor rewardT = org.bytedeco.pytorch.global.torch.scalar_tensor(
                    new org.bytedeco.pytorch.Scalar((float) reward));
            Tensor doneT = org.bytedeco.pytorch.global.torch.scalar_tensor(
                    new org.bytedeco.pytorch.Scalar((terminated || truncated) ? 1.0f : 0.0f));

            buffer.add(lastObservation, action, rewardT, logProb, value, doneT);

            currentEpisodeReturn += reward;
            n++;

            if (terminated || truncated) {
                metrics.recordEpisodeReturn(currentEpisodeReturn);
                currentEpisodeReturn = 0.0;
                lastObservation = resetObservation();
            } else {
                Tensor obs = result.observation();
                if (obs != null && !obs.isNull()) {
                    lastObservation = obs.detach().clone();
                }
            }
        }
        metrics.incr("collect_steps", n);
        return n;
    }

    /** Reset the environment and return the initial observation. */
    private Tensor resetObservation() {
        StepResult r = env.reset();
        if (r == null) {
            return null;
        }
        Tensor obs = r.observation();
        if (obs == null || obs.isNull()) {
            return null;
        }
        return obs.detach().clone();
    }

    /**
     * Convert a sampled action tensor to the discrete action index the
     * environment expects.
     */
    private static int toDiscreteAction(Tensor action) {
        if (action == null || action.isNull()) {
            return 0;
        }
        Tensor flat = org.bytedeco.pytorch.rl.RLShapes.flattenAll(action);
        return (int) Math.round(flat.select(0, 0).item().toDouble());
    }

    /** Sample an action and its log-prob / value from the policy. */
    private Tensor[] sampleAction(Tensor state) {
        org.bytedeco.pytorch.distribution.Distribution dist = model.getDistribution(state);
        Tensor action = dist.sample();
        Tensor logProb = dist.log_prob(action);
        if (logProb.dim() > 1) {
            logProb = logProb.sum(-1);
        }
        Tensor value = model.getValue(state);
        return new Tensor[]{action.detach().clone(), logProb.detach().clone(), value.detach().clone()};
    }

    /**
     * Compute advantages / returns over the collected rollout.
     *
     * <p>Delegates to the buffer's {@link ReplayBuffer#build} so that the
     * GAE implementation is shared.</p>
     */
    public void buildReturns(float lastValue, float gamma, float gaeLambda) {
        buffer.build(lastValue, gamma, gaeLambda);
    }

    /**
     * Run one on-policy update over the collected rollout.
     *
     * <p>Uses the shared {@link OnPolicyUpdate} engine, so the update is
     * identical to what {@code PPOAgent} and {@code PPOTrainer} perform.</p>
     */
    public OnPolicyUpdate.Result train() {
        if (closed) throw new IllegalStateException("RL facade is closed");
        if (buffer.size() == 0) {
            throw new IllegalStateException("nothing collected — call collect() first");
        }
        Tensor advantages = buffer.getAdvantages();
        Tensor returns = buffer.getReturns();
        if (advantages == null || returns == null) {
            throw new IllegalStateException(
                    "advantages/returns are missing — call buildReturns(...) before train()");
        }
        OnPolicyUpdate.Config cfg = new OnPolicyUpdate.Config();
        OnPolicyUpdate.Result r = OnPolicyUpdate.run(model, optimizer,
                buffer.getStates(), buffer.getActions(), buffer.getOldLogProbs(),
                returns, advantages, cfg);
        metrics.recordUpdate(r);
        return r;
    }

    /**
     * Run the standard on-policy loop: collect, build, train, clear.
     *
     * @param iterations number of iterations
     * @param stepsPerIteration environment steps per iteration
     */
    public void train(int iterations, int stepsPerIteration) {
        for (int i = 0; i < iterations; i++) {
            collect(stepsPerIteration);
            buildReturns(0.0f, 0.99f, 0.95f);
            train();
            buffer.clear();
        }
    }

    /** The metrics accumulated so far. */
    public RLMetrics getMetrics() { return metrics; }

    /** The replay buffer owned by this facade. */
    public ReplayBuffer getBuffer() { return buffer; }

    /** The actor-critic. */
    public AbstractActorCritic getModel() { return model; }

    /** The optimizer. */
    public Optimizer getOptimizer() { return optimizer; }

    /** Set the global torch seed for reproducible runs (P2-6). */
    public static void seed(long s) {
        org.bytedeco.pytorch.global.torch.manual_seed(s);
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        if (buffer != null) {
            buffer.clear();
        }
    }
}
