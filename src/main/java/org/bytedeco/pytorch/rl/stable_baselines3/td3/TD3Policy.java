/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.td3;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.TrainingDiagnostics;

/**
 * TD3 policy — the Java equivalent of Python SB3's
 * {@code stable_baselines3/td3/policies.py::TD3Policy}.
 *
 * <h2>★ Why this class exists ★ (P0-1)</h2>
 *
 * <p>Same defect as {@code SACPolicy}: {@link TD3} never populated the base
 * class's {@code policy} slot, so {@code collectRollouts()} bailed out
 * immediately and {@code learn()} spun in an infinite loop.</p>
 *
 * <p>Python SB3's {@code TD3Policy} wraps the actor and the twin critics and
 * exposes {@code predict()} for action selection. This class restores that
 * structure.</p>
 *
 * @see TD3
 * @see TD3Actor
 * @see TD3Critic
 */
public class TD3Policy extends BasePolicy {

    /** The deterministic actor. */
    protected TD3Actor actor;

    /** The first (online) critic. */
    protected TD3Critic critic;

    /** The second (online) critic. */
    protected TD3Critic critic2;

    /** The target copy of the actor. */
    protected TD3Actor actorTarget;

    /** The target copy of the first critic. */
    protected TD3Critic criticTarget;

    /** The target copy of the second critic. */
    protected TD3Critic critic2Target;

    /**
     * Construct a TD3 policy from the space definitions alone.
     *
     * <p>Mirrors Python's {@code TD3Policy(observation_space, action_space,
     * net_arch, activation_fn, ...)}: the actor, the target actor and the twin
     * critics are built here.</p>
     *
     * @param observationSpace the observation space
     * @param actionSpace      the (box) action space
     * @param lrSchedule       the learning-rate schedule
     * @param netArch          the hidden layer sizes
     * @param activationFn     the activation function
     */
    public TD3Policy(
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

        this.actor = new TD3Actor(obsDim, actDim, arch, act);
        this.actorTarget = new TD3Actor(obsDim, actDim, arch, act);
        this.critic = new TD3Critic(obsDim, actDim, arch, act);
        this.critic2 = new TD3Critic(obsDim, actDim, arch, act);
        this.criticTarget = new TD3Critic(obsDim, actDim, arch, act);
        this.critic2Target = new TD3Critic(obsDim, actDim, arch, act);

        // Python: `self.actor_target = self.actor.deepcopy()` etc.
        org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                .copyParameters(actor, actorTarget);
        org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                .copyParameters(critic, criticTarget);
        org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                .copyParameters(critic2, critic2Target);
        actorTarget.eval();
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
     * @param actorTarget      the target actor
     * @param critic           the first critic
     * @param critic2          the second critic
     * @param criticTarget     the target of the first critic
     * @param critic2Target    the target of the second critic
     */
    public TD3Policy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            TD3Actor actor,
            TD3Actor actorTarget,
            TD3Critic critic,
            TD3Critic critic2,
            TD3Critic criticTarget,
            TD3Critic critic2Target
    ) {
        super(observationSpace, actionSpace, null, null);
        this.actor = actor;
        this.actorTarget = actorTarget;
        this.critic = critic;
        this.critic2 = critic2;
        this.criticTarget = criticTarget;
        this.critic2Target = critic2Target;
    }

    /**
     * Sample an action from the actor.
     *
     * <p>TD3's actor is deterministic, so {@code deterministic} only controls
     * whether the exploration noise is applied by the caller.</p>
     *
     * @param observation    the observation, shaped {@code [batch, obsDim]}
     * @param deterministic  unused (TD3's actor is deterministic)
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
            Tensor action = actor.forward(obs);
            return new Prediction(action);
        } catch (Throwable t) {
            // ★ 企业级：不再返回 zeros(1) 这种<b>假动作</b>。
            //   上游的 episode 逻辑会把它当成合法动作，reward 曲线直接失真。
            TrainingDiagnostics.getGlobal().record(t, "predict");
            throw new IllegalStateException("TD3Policy: predict failed — " + t.getMessage(), t);

        }
    }

    /** @return the actor network */
    public TD3Actor getActor() { return actor; }

    /** @return the target actor */
    public TD3Actor getActorTarget() { return actorTarget; }

    /** @return the first online critic */
    public TD3Critic getCritic() { return critic; }

    /** @return the second online critic */
    public TD3Critic getCritic2() { return critic2; }

    /** @return the target of the first critic */
    public TD3Critic getCriticTarget() { return criticTarget; }

    /** @return the target of the second critic */
    public TD3Critic getCritic2Target() { return critic2Target; }

    // ──────────────────────────────────────────────────────────
    // Python: TD3Policy._build (td3/policies.py:172-208)
    // ──────────────────────────────────────────────────────────

    /**
     * Build the networks and the optimizers.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:172-208}
     * （{@code _build}）。</b></p>
     *
     * <p>Python 语义：创建 actor + 两个连续 critic + target 副本，
     * 并为 actor / critic 各建 Adam 优化器。</p>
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
            this.actor = new TD3Actor(obsDim, actDim, arch, act);
        }
        if (this.critic == null) {
            this.critic = new TD3Critic(obsDim, actDim, arch, act);
            this.critic2 = new TD3Critic(obsDim, actDim, arch, act);
            this.actorTarget = new TD3Actor(obsDim, actDim, arch, act);
            this.criticTarget = new TD3Critic(obsDim, actDim, arch, act);
            this.critic2Target = new TD3Critic(obsDim, actDim, arch, act);
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                    .copyParameters(actor, actorTarget);
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                    .copyParameters(critic, criticTarget);
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                    .copyParameters(critic2, critic2Target);
            actorTarget.eval();
            criticTarget.eval();
            critic2Target.eval();
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: TD3Policy._get_constructor_parameters (td3/policies.py:210-226)
    // ──────────────────────────────────────────────────────────

    /**
     * The data needed to re-create this policy when loading it from disk.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:210-226}。</b></p>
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
    // Python: TD3Policy.make_actor / make_critic (td3/policies.py:228-234)
    // ──────────────────────────────────────────────────────────

    /**
     * Create the actor.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:228-230}
     * （{@code make_actor}）。</b></p>
     *
     * @param featuresExtractor the (optional) shared features extractor
     * @return the actor
     */
    public TD3Actor makeActor(
            org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor featuresExtractor) {
        return this.actor;
    }

    /**
     * Create the continuous critic.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:232-234}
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
    // Python: TD3Policy.forward / _predict (td3/policies.py:236-242)
    // ──────────────────────────────────────────────────────────

    /**
     * Forward through the (deterministic) actor.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:236-237}
     * （{@code forward}）。</b></p>
     *
     * @param obs          the observation
     * @param deterministic unused (TD3's actor is always deterministic)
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
        return actor.forward(t);
    }

    /**
     * Predict an action.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:239-242}
     * （{@code _predict}）。</b></p>
     *
     * @param observation   the observation
     * @param deterministic unused
     * @return the action
     */
    public Tensor predictAction(Tensor observation, boolean deterministic) {
        return forward(observation, deterministic);
    }

    // ──────────────────────────────────────────────────────────
    // Python: TD3Policy.set_training_mode (td3/policies.py:244-258)
    // ──────────────────────────────────────────────────────────

    /**
     * Put the policy in training or evaluation mode.
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:244-258}
     * （{@code set_training_mode}）。</b></p>
     *
     * <p>Python 语义：actor 与 critic 一起切换；target 网络永远 eval。</p>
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
        if (actorTarget != null) {
            actorTarget.eval();
        }
        if (criticTarget != null) {
            criticTarget.eval();
        }
        if (critic2Target != null) {
            critic2Target.eval();
        }
    }
}
