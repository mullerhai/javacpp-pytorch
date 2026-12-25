/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.dqn;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.stable_baselines3.common.OffPolicyAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.TrainingDiagnostics;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Deep Q-Network (DQN) algorithm.
 *
 * <p>One-to-one port of {@code stable_baselines3/dqn/dqn.py}.</p>
 *
 * <p>The previous implementation of {@link #train(int, int)} only bumped a
 * counter and wrote a log line — it never computed the Bellman target, never
 * ran the forward pass, and never called {@code backward()} or
 * {@code optimizer.step()}. It was additionally guarded by
 * {@code if (logger == null) return;}, so with no logger configured the
 * algorithm did nothing at all.</p>
 *
 * <p>The update implemented here mirrors Python:</p>
 * <pre>{@code
 * with th.no_grad():
 *     target_max, _ = self.target_network(replay_data.rewards,
 *                                         replay_data.next_observations,
 *                                         replay_data.dones).max(dim=1)
 *     target = replay_data.rewards + (1 - replay_data.dones) * self.gamma * target_max
 * current = self.q_network(replay_data.observations)
 * q_values = current.gather(dim=1, index=replay_data.actions.long())
 * loss = F.smooth_l1_loss(q_values, target)
 * self.optimizer.zero_grad()
 * loss.backward()
 * torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
 * self.optimizer.step()
 * }</pre>
 */
public class DQN extends OffPolicyAlgorithm {

    /** The DQN policy, holding the online and target Q-networks. */
    protected DQNPolicy dqnPolicy;

    protected Optimizer optimizer;

    public static final Map<String, Class<? extends ActorCriticPolicy>> POLICY_ALIASES = Map.of(
        "MlpPolicy", ActorCriticPolicy.class
    );

    protected float explorationFraction = 0.1f;
    protected float explorationInitial = 1.0f;
    protected float explorationFinal = 0.05f;
    protected int targetUpdateInterval = 1000;

    /** Metrics from the last {@link #train(int, int)} call. */
    protected DQNMetrics lastMetrics = new DQNMetrics();

    public DQN(
            String policyType,
            VecEnv env,
            float learningRate,
            int bufferSize,
            int batchSize,
            float gamma,
            float tau,
            int trainFreq,
            int gradientSteps,
            int targetUpdateInterval,
            float explorationFraction,
            float explorationInitial,
            float explorationFinal,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(
            policyType, env,
            Schedule.constant(learningRate),
            bufferSize, batchSize,
            tau, gamma,
            trainFreq, gradientSteps,
            seed, device, verbose
        );

        this.targetUpdateInterval = targetUpdateInterval;
        this.explorationFraction = explorationFraction;
        this.explorationInitial = explorationInitial;
        this.explorationFinal = explorationFinal;

        _setupModel();
    }

    public static DQN create(String policyType, VecEnv env) {
        return new DQN(
            policyType, env,
            1e-4f, 100000, 32,
            0.99f, 1.0f, 1, 1,
            1000, 0.1f, 1.0f, 0.05f,
            0, new Device(torch.DeviceType.CPU), 1
        );
    }

    @Override
    protected void _setupPolicy() {
        long[] netArch = new long[]{64, 64};
        ActivationFn activationFn = ActivationFn.RELU;
        try {
            Object arch = policy_kwargs.get("net_arch");
            if (arch instanceof long[]) netArch = (long[]) arch;
            else if (arch instanceof int[]) {
                int[] ia = (int[]) arch;
                netArch = new long[ia.length];
                for (int i = 0; i < ia.length; i++) netArch[i] = ia[i];
            }
            Object af = policy_kwargs.get("activation_fn");
            if (af instanceof ActivationFn) activationFn = (ActivationFn) af;
        } catch (Throwable ignored) {}

        // Python: `self.policy = self.policy_class(observation_space, action_space, **policy_kwargs)`
        //   —— policy 可以是 "MlpPolicy" / "CnnPolicy" / "MultiInputPolicy"
        //      也可以是 DQNPolicy 的子类。
        dqnPolicy = createPolicy(netArch, activationFn);
        // Register as the algorithm policy so the base class can drive it.
        policy = dqnPolicy;

        try {
            float lr = 1e-4f;
            try {
                if (lrSchedule != null) {
                    lr = lrSchedule.getValue(1.0f);
                }
            } catch (Throwable ignored) {
            }
            optimizer = new Adam(dqnPolicy.getQNet().parameters(), new AdamOptions().lr(lr));
            dqnPolicy.setOptimizer(optimizer);
        } catch (Throwable t) {
            if (verbose >= 1) {
                System.err.println("DQN optimizer failed: " + t.getMessage());
            }
        }

        // Python: DQN._setup_model() → self._create_aliases()
        createAliases();
    }

    /**
     * Instantiate the DQN policy.
     *
     * <p><b>对应 Python：{@code DQN._setup_model} → {@code self.policy_class(...)}
     * （{@code stable_baselines3/dqn/dqn.py:145-147}）。</b></p>
     *
     * <p>Python 支持三种 policy 名：</p>
     * <ul>
     *   <li>{@code "MlpPolicy"} → {@code MlpPolicy}（默认）；</li>
     *   <li>{@code "CnnPolicy"} → {@code CnnPolicy}（图像观测）；</li>
     *   <li>{@code "MultiInputPolicy"} → {@code MultiInputPolicy}（dict 观测）。</li>
     * </ul>
     *
     * <p><b>★ 之前缺失 ★</b>：Java 侧无论传什么 policy 名都构造
     * {@code DQNPolicy}，因此 {@code "CnnPolicy"} 与
     * {@code "MultiInputPolicy"} 两种策略<b>根本用不了</b> ——
     * 用户会以为在用 CNN 特征提取器，实际跑的是 flatten。</p>
     *
     * @param netArch      hidden-layer sizes
     * @param activationFn activation function
     * @return the instantiated policy
     */
    protected DQNPolicy createPolicy(long[] netArch, ActivationFn activationFn) {
        String name = policyType == null ? "MlpPolicy" : policyType;
        switch (name) {
            case "CnnPolicy":
                return new CnnDQNPolicy(observationSpace, actionSpace,
                        lrSchedule, netArch, activationFn);
            case "MultiInputPolicy":
                return new MultiInputDQNPolicy(observationSpace, actionSpace,
                        lrSchedule, netArch, activationFn);
            case "MlpPolicy":
            default:
                return new MlpDQNPolicy(observationSpace, actionSpace,
                        lrSchedule, netArch, activationFn);
        }
    }

    private int getObservationDim() {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(observationSpace)) {
            long[] shape = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(observationSpace);
            int dim = 1;
            for (long d : shape) dim *= (int) d;
            return dim;
        }
        return 1;
    }

    private int getNActions() {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
            return org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteN(actionSpace);
        }
        return 1;
    }

    /**
     * Run the DQN update.
     *
     * <p>Performs {@code gradientSteps} minibatch updates, each one:</p>
     * <ol>
     *   <li>sampling a batch from the replay buffer,</li>
     *   <li>computing the Bellman target from the <b>target</b> network,</li>
     *   <li>computing the Huber loss against the online network,</li>
     *   <li>backpropagating, clipping the gradient norm and stepping the
     *       optimizer,</li>
     *   <li>periodically syncing the target network.</li>
     * </ol>
     *
     * @param gradientSteps number of gradient steps to perform
     * @param batchSize     minibatch size
     */
    @Override
    public void train(int gradientSteps, int batchSize) {
        if (dqnPolicy == null || dqnPolicy.getQNet() == null
                || dqnPolicy.getQNetTarget() == null || optimizer == null) {
            return;
        }
        if (replayBuffer == null || replayBuffer.size() < batchSize) {
            return;
        }

        lastMetrics = new DQNMetrics();
        QNetwork qNetwork = dqnPolicy.getQNet();
        QNetwork qTarget = dqnPolicy.getQNetTarget();
        qNetwork.train(true);

        for (int step = 0; step < gradientSteps; step++) {
            try {
                org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.BufferSamples samples =
                        replayBuffer.sample(batchSize);
                Tensor obs = samples.observations();
                Tensor nextObs = samples.nextObservations();
                Tensor actions = samples.actions();
                Tensor rewards = samples.rewards();
                Tensor dones = samples.dones();

                // Flatten the observations to [batch, obsDim] — the Q-network
                // expects a flat feature vector per sample.
                Tensor obsFlat = obs.reshape(new long[]{obs.size(0), -1});
                Tensor nextObsFlat = nextObs.reshape(new long[]{nextObs.size(0), -1});

                // ---- Bellman target (no gradient) ----
                // ★ V2 (Python parity): Python SB3 wraps the target
                // computation in `torch.no_grad()` (`dqn.py`:
                //     with th.no_grad():
                //         next_q_values = self.q_net(next_obs) ...).
                // Without it the target network's autograd graph is kept
                // alive and the *next* iteration fails with "Trying to
                // backward through the graph a second time".
                Tensor target;
                try (NoGradGuard noGrad = new NoGradGuard()) {
                    Tensor nextQ = qTarget.forward(nextObsFlat);
                    // max over the action dimension -> [batch]
                    Tensor nextQMax = nextQ.amax(new long[]{1}, false);
                    // target = r + (1 - done) * gamma * max_a' Q'(s', a')
                    target = rewards.reshape(new long[]{rewards.size(0)})
                            .add(nextQMax.mul(new Scalar(gamma))
                                    .mul(dones.reshape(new long[]{dones.size(0)}).neg().add(new Scalar(1.0))));
                } catch (Throwable t) {
                    // ★ 企业级：训练路径上的数值错误<b>不能</b>静默跳过。
                    //   Python SB3 让异常直接冒泡（ValueError / RuntimeError），
                    //   这样 callback 能捕获、日志能记录、CI 能因它失败。
                    //   旧实现是 `continue`，导致梯度状态被污染而无人知晓。
                    TrainingDiagnostics.getGlobal().record(t, "target");
                    TrainingDiagnostics.getGlobal().recordSkippedStep("target");
                    if (verbose >= 1) {
                        System.err.println("DQN target error: " + t.getMessage());
                    }
                    throw new IllegalStateException(
                            "DQN: failed to compute the Bellman target — " + t.getMessage(), t);
                }

                // ---- Online Q-values ----
                Tensor qValues = qNetwork.forward(obsFlat);
                // Gather the Q-value of the action that was actually taken.
                Tensor actionIdx = actions.reshape(new long[]{actions.size(0)})
                        .toType(torch.ScalarType.Long)
                        .reshape(new long[]{actions.size(0), 1});
                Tensor chosen = qValues.gather(1, actionIdx).squeeze(1);

                // ---- Huber (smooth L1) loss ----
                Tensor loss = org.bytedeco.pytorch.rl.RLMath.smoothL1Loss(chosen, target);

                optimizer.zero_grad();
                loss.backward();
                clipGradNorm(maxGradNorm);
                optimizer.step();

                lastMetrics.loss = (float) loss.item().toDouble();
                lastMetrics.qValue = (float) chosen.mean().item().toDouble();
                lastMetrics.targetValue = (float) target.mean().item().toDouble();
                lastMetrics.nUpdates++;

                if (logger != null) {
                    logger.record("train/loss", lastMetrics.loss);
                    logger.record("train/q_values", lastMetrics.qValue);
                    logger.record("train/target_values", lastMetrics.targetValue);
                }

                // ---- target network sync ----
                nUpdates++;
                if (targetUpdateInterval > 0 && nUpdates % targetUpdateInterval == 0) {
                    copyStateDict(qNetwork, qTarget);
                }
            } catch (Throwable t) {
                // ★ 企业级：与 Python 语义对齐 —— 异常冒泡，不静默跳过。
                //   旧实现是空 catch，训练失败完全不可观测。
                TrainingDiagnostics.getGlobal().record(t, "train");
                TrainingDiagnostics.getGlobal().recordSkippedStep("train");
                if (verbose >= 1) {
                    System.err.println("DQN train error: " + t.getMessage());
                }
                throw new IllegalStateException(
                        "DQN: gradient step failed — " + t.getMessage(), t);
            }
        }

        if (logger != null) {
            logger.record("train/n_updates", nUpdates);
            TrainingDiagnostics.getGlobal().reportTo(logger);
            logger.dump(numTimesteps);
        }
    }

    /**
     * Clip the gradient norm of the online network.
     *
     * <p>Mirrors {@code torch.nn.utils.clip_grad_norm_}: the total norm over
     * all parameters is computed, and if it exceeds {@code maxNorm} every
     * gradient is scaled down by {@code maxNorm / totalNorm}.</p>
     */
    protected void clipGradNorm(float maxNorm) {
        if (maxNorm <= 0 || dqnPolicy == null || dqnPolicy.getQNet() == null) {
            return;
        }
        try {
            org.bytedeco.pytorch.StringTensorDict params = dqnPolicy.getQNet().named_parameters();
            long n = params.size();
            double sumSq = 0.0;
            List<Tensor> grads = new ArrayList<>();
            for (long i = 0; i < n; i++) {
                try {
                    Tensor p = params.get(i).value();
                    Tensor g = p.grad();
                    if (g == null || g.isNull()) continue;
                    grads.add(g);
                    double nrm = g.norm().item().toDouble();
                    sumSq += nrm * nrm;
                } catch (Throwable ignored) {
                }
            }
            double totalNorm = Math.sqrt(sumSq);
            if (totalNorm > maxNorm && totalNorm > 0) {
                double scale = maxNorm / (totalNorm + 1e-6);
                for (Tensor g : grads) {
                    try { g.mul_(new Scalar(scale)); } catch (Throwable ignored) {}
                }
            }
        } catch (Throwable t) {
            if (verbose >= 1) {
                System.err.println("DQN clipGradNorm failed: " + t.getMessage());
            }
        }
    }

    /** Metrics from the last {@link #train(int, int)} call. */
    public DQNMetrics getLastMetrics() {
        return lastMetrics;
    }

    /**
     * Create the convenience aliases to the policy's networks.
     *
     * <p><b>对应 Python：{@code DQN._create_aliases}
     * （{@code stable_baselines3/dqn/dqn.py:170-172}）。</b></p>
     *
     * <pre>{@code
     * def _create_aliases(self) -> None:
     *     self.q_net = self.policy.q_net
     *     self.q_net_target = self.policy.q_net_target
     * }</pre>
     *
     * <p>Python 把 policy 的网络<b>引用</b>暴露到算法上，
     * 这样 {@code model.q_net} 就能直接访问 —— 这是 SB3 用户最常用的
     * 调试入口（例如 {@code model.q_net.eval()}）。</p>
     */
    protected void createAliases() {
        if (dqnPolicy == null) return;
        this.qNet = dqnPolicy.getQNet();
        this.qNetTarget = dqnPolicy.getQNetTarget();
    }

    /** The online Q-network (alias of {@code policy.q_net}). */
    protected QNetwork qNet;

    /** The target Q-network (alias of {@code policy.q_net_target}). */
    protected QNetwork qNetTarget;

    /** @return the online Q-network. */
    public QNetwork getQNet() { return qNet; }

    /** @return the target Q-network. */
    public QNetwork getQNetTarget() { return qNetTarget; }

    /** @return the DQN policy (online + target Q-networks). */
    public DQNPolicy getDQNPolicy() {
        return dqnPolicy;
    }

    @Override
    protected Tensor sampleAction() {
        if (dqnPolicy == null || dqnPolicy.getQNet() == null) {
            return super.sampleAction();
        }
        int nActions = getNActions();
        // Epsilon-greedy exploration, linearly annealed from
        // explorationInitial to explorationFinal over explorationFraction of
        // the total training budget (mirrors Python's
        // `LinearSchedule.exploration_fraction`).
        float epsilon = explorationFinal;
        try {
            long horizon = Math.max(1L, totalTimesteps);
            float progress = Math.min(1.0f, (float) numTimesteps / (float) horizon);
            float frac = Math.max(1e-6f, explorationFraction);
            epsilon = explorationInitial + progress / frac * (explorationFinal - explorationInitial);
            epsilon = Math.max(explorationFinal, Math.min(explorationInitial, epsilon));
        } catch (Throwable ignored) {}

        Tensor obs = (lastObservations != null && lastObservations.length > 0) ? lastObservations[0] : null;
        if (obs == null) {
            return super.sampleAction();
        }
        try {
            if (obs.dim() == 1) obs = obs.reshape(new long[]{1, obs.numel()});
            else if (obs.dim() > 2) obs = obs.reshape(new long[]{obs.size(0), -1});
            return dqnPolicy.predictEpsilonGreedy(obs, epsilon, nActions);
        } catch (Throwable t) {
            return super.sampleAction();
        }
    }

    private static void copyStateDict(org.bytedeco.pytorch.nn.Module source, org.bytedeco.pytorch.nn.Module target) {
        StateDictCopy.copyParameters(source, target);
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        if (dqnPolicy == null || dqnPolicy.getQNet() == null) {
            // ★ 企业级：不再返回 zeros(1) 这种<b>假动作</b>。
            //   上游的 episode 逻辑会把它当成合法动作，reward 曲线直接失真。
            throw new IllegalStateException("DQN: policy is not initialised — cannot predict");
        }
        try {
            dqnPolicy.getQNet().eval();
            Tensor obs = observation;
            if (obs.dim() == 1) {
                obs = obs.reshape(new long[]{1, obs.numel()});
            } else if (obs.dim() > 2) {
                obs = obs.reshape(new long[]{obs.size(0), -1});
            }
            Tensor qValues = dqnPolicy.getQNet().forward(obs);
            Tensor action = qValues.argmax(new LongOptional(1), false);
            return new Prediction(action);
        } catch (Throwable t) {
            TrainingDiagnostics.getGlobal().record(t, "predict");
            throw new IllegalStateException("DQN: predict failed — " + t.getMessage(), t);
        }
    }
}
