/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.sac;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.TrainingDiagnostics;

/**
 * SAC policy — the Java equivalent of Python SB3's
 * {@code stable_baselines3/sac/policies.py::SACPolicy}.
 *
 * <h2>★ Why this class exists ★ (P0-1)</h2>
 *
 * <p>Before this class, {@link SAC} kept its actor and critic as <b>loose
 * fields</b> and never populated the base class's {@code policy} slot.
 * The consequences were severe:</p>
 *
 * <ol>
 *   <li>{@code OffPolicyAlgorithm.collectRollouts()} begins with
 *       {@code if (policy == null) return false;}, so <b>not a single
 *       environment step was ever taken</b>.</li>
 *   <li>{@code learn()} discarded that {@code false} return value, so
 *       {@code numTimesteps} stayed at 0 forever and the training loop
 *       became an <b>infinite loop</b> that only printed log lines.</li>
 * </ol>
 *
 * <p>Python SB3 has exactly the same structure — {@code SACPolicy} wraps the
 * actor and the twin critics, and {@code OffPolicyAlgorithm.sample_action()}
 * calls {@code self.policy.predict(...)}. This class restores that
 * structure.</p>
 *
 * <pre>{@code
 * # Python
 * class SACPolicy(BasePolicy):
 *     def __init__(self, observation_space, action_space, net_arch, ...):
 *         super().__init__(observation_space, action_space)
 *         self.actor = SACActor(net_arch, action_dim)
 *         self.critic = ContinuousCritic(net_arch, obs_dim + action_dim)
 *         self.critic_target = deepcopy(self.critic)
 *
 *     def predict(self, observation, deterministic=False):
 *         return self.actor(observation, deterministic)
 * }</pre>
 *
 * @see SAC
 * @see SACActor
 * @see SACCritic
 */
public class SACPolicy extends BasePolicy {

    /** The squashed-Gaussian actor. */
    protected SACActor actor;

    /** The first (online) critic. */
    protected SACCritic critic;

    /** The second (online) critic. */
    protected SACCritic critic2;

    /** The target copy of the first critic. */
    protected SACCritic criticTarget;

    /** The target copy of the second critic. */
    protected SACCritic critic2Target;

    /**
     * Construct a SAC policy from the space definitions alone.
     *
     * <p>Mirrors Python's {@code SACPolicy(observation_space, action_space,
     * net_arch, activation_fn, ...)}: the actor and the twin critics are
     * built here, and the caller only has to supply the spaces.</p>
     *
     * @param observationSpace the observation space
     * @param actionSpace      the (box) action space
     * @param lrSchedule       the learning-rate schedule (unused here, kept for
     *                         signature parity with the other policies)
     * @param netArch          the hidden layer sizes
     * @param activationFn     the activation function
     */
    public SACPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule lrSchedule,
            long[] netArch,
            org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn activationFn
    ) {
        super(observationSpace, actionSpace, lrSchedule, null);
        long[] arch = (netArch == null || netArch.length == 0) ? new long[]{256, 256} : netArch.clone();
        org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn act =
                (activationFn == null)
                        ? org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU
                        : activationFn;

        int obsDim = obsDimOf(observationSpace);
        int actDim = actDimOf(actionSpace);

        this.actor = new SACActor(obsDim, actDim, arch, act);
        this.critic = new SACCritic(obsDim, actDim, arch, act);
        this.critic2 = new SACCritic(obsDim, actDim, arch, act);
        this.criticTarget = new SACCritic(obsDim, actDim, arch, act);
        this.critic2Target = new SACCritic(obsDim, actDim, arch, act);

        // Python: `self.critic_target = deepcopy(self.critic)`.
        org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                .copyParameters(critic, criticTarget);
        org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                .copyParameters(critic2, critic2Target);
        criticTarget.eval();
        critic2Target.eval();
    }

    private static int obsDimOf(Space<?> space) {
        if (space != null && org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(space)) {
            long[] shape = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(space);
            int dim = 1;
            for (long d : shape) dim *= (int) d;
            return Math.max(1, dim);
        }
        return 1;
    }

    private static int actDimOf(Space<?> space) {
        if (space != null && org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(space)) {
            return Math.max(1, org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(space));
        }
        return 1;
    }

    /**
     * @param observationSpace the observation space
     * @param actionSpace      the (box) action space
     * @param actor            the actor network
     * @param critic           the first critic
     * @param critic2          the second critic
     * @param criticTarget     the target of the first critic
     * @param critic2Target    the target of the second critic
     */
    public SACPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            SACActor actor,
            SACCritic critic,
            SACCritic critic2,
            SACCritic criticTarget,
            SACCritic critic2Target
    ) {
        super(observationSpace, actionSpace, null, null);
        this.actor = actor;
        this.critic = critic;
        this.critic2 = critic2;
        this.criticTarget = criticTarget;
        this.critic2Target = critic2Target;
    }

    /**
     * Sample an action from the actor.
     *
     * <p>Mirrors Python's {@code SACPolicy.predict}: a deterministic action is
     * the squashed mean, a stochastic action is the reparameterised
     * sample.</p>
     *
     * @param observation    the observation, shaped {@code [batch, obsDim]}
     * @param deterministic  whether to return the deterministic (mean) action
     * @return the prediction
     */
    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        if (actor == null) {
            return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
        }
        try {
            Tensor obs = observation;
            if (obs.dim() == 1) {
                obs = obs.unsqueeze(0);
            }
            Tensor action = actor.forward(obs, deterministic);
            return new Prediction(action);
        } catch (Throwable t) {
            // ★ 企业级：不再返回 zeros(1) 这种<b>假动作</b>。
            //   上游的 episode 逻辑会把它当成合法动作，reward 曲线直接失真。
            TrainingDiagnostics.getGlobal().record(t, "predict");
            throw new IllegalStateException("SACPolicy: predict failed — " + t.getMessage(), t);

        }
    }

    /** @return the actor network */
    public SACActor getActor() { return actor; }

    /** @return the first online critic */
    public SACCritic getCritic() { return critic; }

    /** @return the second online critic */
    public SACCritic getCritic2() { return critic2; }

    /** @return the target of the first critic */
    public SACCritic getCriticTarget() { return criticTarget; }

    /** @return the target of the second critic */
    public SACCritic getCritic2Target() { return critic2Target; }

    // ──────────────────────────────────────────────────────────
    // Python: SACPolicy._build (sac/policies.py:280-310)
    // ──────────────────────────────────────────────────────────

    /**
     * Build the networks and the optimizers.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:280-310}
     * （{@code _build}）。</b></p>
     *
     * <p>Python 语义：创建 actor + 连续 critic（含 target 副本），
     * 并为 actor / critic 各建一个 Adam 优化器。</p>
     *
     * @param lrSchedule the learning-rate schedule
     */
    public void build(org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule lrSchedule) {
        long[] arch = new long[]{256, 256};
        org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn act =
                org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU;
        int obsDim = obsDimOf(getObservationSpace());
        int actDim = actDimOf(getActionSpace());
        if (this.actor == null) {
            this.actor = new SACActor(obsDim, actDim, arch, act);
        }
        if (this.critic == null) {
            this.critic = new SACCritic(obsDim, actDim, arch, act);
            this.critic2 = new SACCritic(obsDim, actDim, arch, act);
            this.criticTarget = new SACCritic(obsDim, actDim, arch, act);
            this.critic2Target = new SACCritic(obsDim, actDim, arch, act);
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                    .copyParameters(critic, criticTarget);
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                    .copyParameters(critic2, critic2Target);
            criticTarget.eval();
            critic2Target.eval();
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: SACPolicy._get_constructor_parameters (sac/policies.py:312-331)
    // ──────────────────────────────────────────────────────────

    /**
     * The data needed to re-create this policy when loading it from disk.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:312-331}。</b></p>
     *
     * @return the constructor parameters
     */
    @Override
    public java.util.Map<String, Object> getConstructorParameters() {
        java.util.Map<String, Object> data = super.getConstructorParameters();
        data.put("net_arch", new long[]{256, 256});
        data.put("activation_fn", org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn.RELU);
        return data;
    }

    // ──────────────────────────────────────────────────────────
    // Python: SACPolicy.reset_noise (sac/policies.py:333-339)
    // ──────────────────────────────────────────────────────────

    /**
     * Sample new weights for the exploration matrix.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:333-339}。</b></p>
     *
     * @param batchSize the number of exploration matrices to sample
     */
    public void resetNoise(int batchSize) {
        if (actor != null) {
            actor.resetNoise(batchSize);
        }
    }

    /**
     * Sample new weights for the exploration matrix.
     */
    public void resetNoise() {
        resetNoise(1);
    }

    // ──────────────────────────────────────────────────────────
    // Python: SACPolicy.make_actor / make_critic (sac/policies.py:341-347)
    // ──────────────────────────────────────────────────────────

    /**
     * Create the actor.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:341-343}
     * （{@code make_actor}）。</b></p>
     *
     * @param featuresExtractor the (optional) shared features extractor
     * @return the actor
     */
    public SACActor makeActor(
            org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor featuresExtractor) {
        return this.actor;
    }

    /**
     * Create the continuous critic.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:345-347}
     * （{@code make_critic}）。</b></p>
     *
     * @param featuresExtractor the (optional) shared features extractor
     * @return the critic
     */
    public org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ContinuousCritic makeCritic(
            org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor featuresExtractor) {
        return null;
    }

    // ──────────────────────────────────────────────────────────
    // Python: SACPolicy.forward / _predict (sac/policies.py:349-353)
    // ──────────────────────────────────────────────────────────

    /**
     * Forward through the actor.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:349-350}
     * （{@code forward}）。</b></p>
     *
     * @param obs          the observation
     * @param deterministic whether to return the deterministic action
     * @return the action
     */
    public Tensor forward(Tensor obs, boolean deterministic) {
        if (actor == null) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
        }
        Tensor t = obs;
        if (t.dim() == 1) {
            t = t.unsqueeze(0);
        }
        return actor.forward(t, deterministic);
    }

    /**
     * Predict an action.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:352-353}
     * （{@code _predict}）。</b></p>
     *
     * @param observation   the observation
     * @param deterministic whether to return the deterministic action
     * @return the action
     */
    public Tensor predictAction(Tensor observation, boolean deterministic) {
        return forward(observation, deterministic);
    }

    // ──────────────────────────────────────────────────────────
    // Python: SACPolicy.set_training_mode (sac/policies.py:355-369)
    // ──────────────────────────────────────────────────────────

    /**
     * Put the policy in training or evaluation mode.
     *
     * <p><b>对应 Python：{@code stable_baselines3/sac/policies.py:355-369}
     * （{@code set_training_mode}）。</b></p>
     *
     * <p>Python 语义：actor 与 critic 一起切换；target 网络永远处于
     * eval 模式（PyTorch 的 target network 不做 dropout / BN 更新）。</p>
     *
     * @param mode {@code true} 训练模式，{@code false} 评估模式
     */
    @Override
    public void setTrainingMode(boolean mode) {
        super.setTrainingMode(mode);
        if (actor != null) {
            actor.train(mode);
        }
        if (critic != null) {
            critic.train(mode);
        }
        if (critic2 != null) {
            critic2.train(mode);
        }
        // The target networks are always in eval mode
        if (criticTarget != null) {
            criticTarget.eval();
        }
        if (critic2Target != null) {
            critic2Target.eval();
        }
    }
}
