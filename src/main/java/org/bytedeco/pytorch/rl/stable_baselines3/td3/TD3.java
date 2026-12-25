/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.td3;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.stable_baselines3.common.OffPolicyAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.noise.NormalActionNoise;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.TrainingDiagnostics;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.noise.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Twin Delayed DDPG (TD3) algorithm.
 *
 * <p>One-to-one port of {@code stable_baselines3/td3/td3.py}.</p>
 *
 * <p>★ Defect fixed here ★</p>
 * <p>The previous implementation of {@link #train(int, int)} was a placeholder:
 * it incremented a counter and wrote a log line, and it was additionally
 * guarded by {@code if (logger == null) return;} so that with no logger
 * configured the algorithm did nothing at all. No loss was computed, no
 * {@code backward()} was called and the optimizers were never stepped.</p>
 *
 * <p>The update implemented here mirrors Python:</p>
 * <pre>{@code
 * with th.no_grad():
 *     next_action = self.actor_target(next_obs)
 *     next_action = next_action + (target_policy_noise * th.randn_like(next_action)).clamp(-target_noise_clip, target_noise_clip)
 *     next_action = next_action.clamp(-1, 1)
 *     qf1_next_target = self.critic_target(next_obs, next_action)
 *     qf2_next_target = self.critic_target2(next_obs, next_action)
 *     min_qf_next_target = th.min(qf1_next_target, qf2_next_target)
 *     next_q_value = rewards + (1 - dones) * self.gamma * min_qf_next_target
 *
 * qf1 = self.critic(obs, actions)
 * qf2 = self.critic2(obs, actions)
 * critic_loss = F.mse_loss(qf1, next_q_value) + F.mse_loss(qf2, next_q_value)
 *
 * # Delayed policy updates
 * if self._n_updates % self.policy_delay == 0:
 *     actor_loss = -self.critic.q1_forward(obs, self.actor(obs)).mean()
 *     self.actor.optimizer.step()
 *     self.critic_target = polyak_update(self.critic_target, self.critic, self.tau)
 *     self.critic_target2 = polyak_update(self.critic_target2, self.critic2, self.tau)
 * }</pre>
 */
public class TD3 extends OffPolicyAlgorithm {

    protected TD3Actor actor;
    protected TD3Actor actorTarget;
    protected TD3Critic critic;
    protected TD3Critic critic2;
    protected TD3Critic criticTarget;
    protected TD3Critic critic2Target;

    /** Optimizer for the actor network. */
    protected Optimizer actorOptimizer;
    /** Optimizer for the twin critic networks. */
    protected Optimizer criticOptimizer;

    public static final Map<String, Class<? extends ActorCriticPolicy>> POLICY_ALIASES = Map.of(
        "MlpPolicy", ActorCriticPolicy.class
    );

    protected int policyDelay = 2;
    protected float targetPolicyNoise = 0.2f;
    protected float targetNoiseClip = 0.5f;

    /**
     * Python: {@code policy_kwargs["n_critics"]} —— critic 的个数。
     *
     * <p><b>对应 Python：{@code stable_baselines3/td3/policies.py:118-125}
     * （{@code n_critics: int = 2}）。</b></p>
     *
     * <p>DDPG 把它设成 1（{@code ddpg/ddpg.py:121-122}）。</p>
     */
    protected int nCritics = 2;

    /** Metrics from the last {@link #train(int, int)} call. */
    protected TD3TrainMetrics lastMetrics = new TD3TrainMetrics();

    public TD3(
            String policyType,
            VecEnv env,
            float learningRate,
            int bufferSize,
            int batchSize,
            float tau,
            float gamma,
            int trainFreq,
            int gradientSteps,
            int policyDelay,
            float targetPolicyNoise,
            float targetNoiseClip,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(
            policyType, env,
            Schedule.constant(learningRate),
            bufferSize, batchSize,
            tau, gamma, trainFreq, gradientSteps,
            seed, device, verbose
        );

        this.policyDelay = policyDelay;
        this.targetPolicyNoise = targetPolicyNoise;
        this.targetNoiseClip = targetNoiseClip;

        _setupModel();
    }

    public static TD3 create(String policyType, VecEnv env) {
        return new TD3(
            policyType, env,
            1e-3f, 1000000, 100,
            0.005f, 0.99f, 1, 1,
            2, 0.2f, 0.5f,
            0, new Device(torch.DeviceType.CPU), 1
        );
    }

    @Override
    protected void _setupPolicy() {
        int obsDim = getObservationDim();
        int actionDim = getActionDim();

        long[] netArch = new long[]{256, 256};
        ActivationFn activationFn = ActivationFn.RELU;
        try {
            Object arch = policy_kwargs.get("net_arch");
            if (arch instanceof long[]) netArch = (long[]) arch;
            Object af = policy_kwargs.get("activation_fn");
            if (af instanceof ActivationFn) activationFn = (ActivationFn) af;
        } catch (Throwable ignored) {}

        actor = new TD3Actor(obsDim, actionDim, netArch, activationFn);
        actorTarget = new TD3Actor(obsDim, actionDim, netArch, activationFn);
        critic = new TD3Critic(obsDim, actionDim, netArch, activationFn);
        criticTarget = new TD3Critic(obsDim, actionDim, netArch, activationFn);
        // Python: n_critics=1 for DDPG (ddpg/ddpg.py:121-122).
        if (nCritics >= 2) {
            critic2 = new TD3Critic(obsDim, actionDim, netArch, activationFn);
            critic2Target = new TD3Critic(obsDim, actionDim, netArch, activationFn);
        }

        // Python: `self.actor_target = self.actor.deepcopy()` etc.
        StateDictCopy.copyParameters(actor, actorTarget);
        StateDictCopy.copyParameters(critic, criticTarget);
        if (critic2 != null) {
            StateDictCopy.copyParameters(critic2, critic2Target);
        }
        actorTarget.eval();
        criticTarget.eval();
        if (critic2Target != null) {
            critic2Target.eval();
        }

        // ★ P0-1: register the policy with the base class. Without this the
        // base class' `collectRollouts()` bails out with `policy == null`
        // and `learn()` spins in an infinite loop (numTimesteps stays 0).
        policy = new TD3Policy(observationSpace, actionSpace,
                actor, actorTarget, critic, critic2, criticTarget, critic2Target);
        try { policy.trainMode(); } catch (Throwable ignored) {}

        float lr = 1e-3f;
        try {
            if (lrSchedule != null) lr = lrSchedule.getValue(1.0f);
        } catch (Throwable ignored) {}

        try {
            actorOptimizer = new Adam(actor.parameters(), new AdamOptions().lr(lr));
        } catch (Throwable t) {
            if (verbose >= 1) System.err.println("TD3 actor optimizer failed: " + t.getMessage());
        }
        try {
            org.bytedeco.pytorch.TensorVector allParams = new org.bytedeco.pytorch.TensorVector();
            appendParams(critic, allParams);
            if (critic2 != null) {
                appendParams(critic2, allParams);
            }
            criticOptimizer = new Adam(allParams, new AdamOptions().lr(lr));
        } catch (Throwable t) {
            if (verbose >= 1) System.err.println("TD3 critic optimizer failed: " + t.getMessage());
        }

        try {
            actionNoise = new NormalActionNoise(0, 0.1f, actionDim);
        } catch (Throwable t) {
        }

        // Python: TD3._setup_model() → self._create_aliases()
        createAliases();
    }

    /**
     * Create the convenience aliases to the policy's networks.
     *
     * <p><b>对应 Python：{@code TD3._create_aliases}
     * （{@code stable_baselines3/td3/td3.py:154-159}）。</b></p>
     *
     * <pre>{@code
     * def _create_aliases(self) -> None:
     *     self.actor = self.policy.actor
     *     self.actor_target = self.policy.actor_target
     *     self.critic = self.policy.critic
     *     self.critic_target = self.policy.critic_target
     * }</pre>
     */
    protected void createAliases() {
        TD3Policy td3Policy = (policy instanceof TD3Policy) ? (TD3Policy) policy : null;
        if (td3Policy == null) return;
        this.actor = td3Policy.getActor();
        this.actorTarget = td3Policy.getActorTarget();
        this.critic = td3Policy.getCritic();
        this.critic2 = td3Policy.getCritic2();
        this.criticTarget = td3Policy.getCriticTarget();
        this.critic2Target = td3Policy.getCritic2Target();
    }

    /**
     * Append every parameter tensor of {@code m} to {@code out}.
     */
    protected static void appendParams(org.bytedeco.pytorch.nn.Module m,
                                       org.bytedeco.pytorch.TensorVector out) {
        if (m == null || out == null) return;
        try {
            org.bytedeco.pytorch.StringTensorDict params = m.named_parameters();
            for (long i = 0; i < params.size(); i++) {
                try {
                    Tensor t = params.get(i).value();
                    if (t != null && !t.isNull()) out.push_back(t);
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable ignored) {
        }
    }

    private int getObservationDim() {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(observationSpace)) {
            long[] shape = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(observationSpace);
            int dim = 1;
            for (long d : shape) dim *= (int) d;
            return Math.max(1, dim);
        }
        return 1;
    }

    private int getActionDim() {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
            return org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(actionSpace);
        }
        return 1;
    }

    /**
     * Run the TD3 update.
     *
     * @param gradientSteps number of gradient steps to perform
     * @param batchSize     minibatch size
     */
    @Override
    public void train(int gradientSteps, int batchSize) {
        if (actor == null || critic == null || criticTarget == null) {
            return;
        }
        // n_critics == 1 (DDPG) 时没有第二个 critic。
        if (nCritics >= 2 && (critic2 == null || critic2Target == null)) {
            return;
        }
        if (actorOptimizer == null || criticOptimizer == null) {
            return;
        }
        if (replayBuffer == null || replayBuffer.size() < batchSize) {
            return;
        }

        lastMetrics = new TD3TrainMetrics();
        actor.train(true);
        critic.train(true);
        if (critic2 != null) {
            critic2.train(true);
        }

        for (int step = 0; step < gradientSteps; step++) {
            try {
                org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.BufferSamples samples =
                        replayBuffer.sample(batchSize);
                Tensor obs = samples.observations();
                Tensor nextObs = samples.nextObservations();
                Tensor actions = samples.actions();
                Tensor rewards = samples.rewards();
                Tensor dones = samples.dones();

                Tensor obsFlat = obs.reshape(new long[]{obs.size(0), -1});
                Tensor nextObsFlat = nextObs.reshape(new long[]{nextObs.size(0), -1});
                Tensor actionsFlat = actions.reshape(new long[]{actions.size(0), -1});

                // ---- 1. Critic update ----
                // ★ V2 (Python parity): the Bellman target is computed under
                // `torch.no_grad()` — see `td3.py`:
                //     with th.no_grad():
                //         next_action = self.actor_target(replay_data.next_observations)
                // Without it the target tensor keeps the target networks'
                // autograd graph alive, which pollutes their gradients and
                // makes the *next* iteration fail with "Trying to backward
                // through the graph a second time".
                Tensor nextQValue;
                try (NoGradGuard noGrad = new NoGradGuard()) {
                    Tensor nextAction = actorTarget.forward(nextObsFlat);
                    // Target policy smoothing: add clipped Gaussian noise.
                    Tensor noise = torch.randn_like(nextAction)
                            .mul(new Scalar(targetPolicyNoise));
                    noise = noise.clamp(
                            new ScalarOptional(new Scalar(-targetNoiseClip)),
                            new ScalarOptional(new Scalar(targetNoiseClip)));
                    nextAction = nextAction.add(noise).clamp(
                            new ScalarOptional(new Scalar(-1.0f)),
                            new ScalarOptional(new Scalar(1.0f)));

                    Tensor qf1Next = criticTarget.q1Forward(nextObsFlat, nextAction);
                    Tensor minQfNext;
                    if (critic2Target != null) {
                        Tensor qf2Next = critic2Target.q2Forward(nextObsFlat, nextAction);
                        minQfNext = torch.minimum(qf1Next, qf2Next);
                    } else {
                        // n_critics == 1 (DDPG): no min over two critics.
                        minQfNext = qf1Next;
                    }

                    Tensor r = rewards.reshape(new long[]{rewards.size(0), 1});
                    Tensor d = dones.reshape(new long[]{dones.size(0), 1});
                    nextQValue = r.add(d.neg().add(new Scalar(1.0f))
                            .mul(new Scalar(gamma)).mul(minQfNext));
                } catch (Throwable t) {
                    if (verbose >= 1) System.err.println("TD3 target error: " + t.getMessage());
                    continue;
                }

                Tensor qf1 = critic.q1Forward(obsFlat, actionsFlat);
                Tensor criticLoss = org.bytedeco.pytorch.rl.RLMath.mseLoss(qf1, nextQValue);
                if (critic2 != null) {
                    Tensor qf2 = critic2.q2Forward(obsFlat, actionsFlat);
                    criticLoss = criticLoss.add(
                            org.bytedeco.pytorch.rl.RLMath.mseLoss(qf2, nextQValue));
                }

                criticOptimizer.zero_grad();
                criticLoss.backward();
                clipGradNorm(critic, critic2, maxGradNorm);
                criticOptimizer.step();

                // ---- 2. Delayed policy update ----
                float actorLossValue = 0f;
                if (policyDelay > 0 && nUpdates % policyDelay == 0) {
                    try {
                        Tensor piAction = actor.forward(obsFlat);
                        Tensor qf1Pi = critic.q1Forward(obsFlat, piAction);
                        // actor_loss = -Q1(s, mu(s)).mean()
                        Tensor actorLoss = qf1Pi.mean().neg();

                        actorOptimizer.zero_grad();
                        actorLoss.backward();
                        clipGradNorm(actor, null, maxGradNorm);
                        actorOptimizer.step();
                        actorLossValue = (float) actorLoss.item().toDouble();

                        // Soft update of the target networks.
                        StateDictCopy.softUpdate(actor, actorTarget, tau);
                        StateDictCopy.softUpdate(critic, criticTarget, tau);
                        if (critic2 != null && critic2Target != null) {
                            StateDictCopy.softUpdate(critic2, critic2Target, tau);
                        }
                    } catch (Throwable t) {
                        if (verbose >= 1) System.err.println("TD3 actor error: " + t.getMessage());
                    }
                }

                nUpdates++;
                lastMetrics.criticLoss = (float) criticLoss.item().toDouble();
                lastMetrics.actorLoss = actorLossValue;
                lastMetrics.qValue = (float) qf1.mean().item().toDouble();
                lastMetrics.targetValue = (float) nextQValue.mean().item().toDouble();
                lastMetrics.nUpdates++;

                if (logger != null) {
                    logger.record("train/critic_loss", lastMetrics.criticLoss);
                    logger.record("train/actor_loss", lastMetrics.actorLoss);
                    logger.record("train/q_values", lastMetrics.qValue);
                    logger.record("train/target_values", lastMetrics.targetValue);
                }
            } catch (Throwable t) {
                if (verbose >= 1) {
                    System.err.println("TD3 train error: " + t.getMessage());
                }
            }
        }

        if (logger != null) {
            logger.record("train/n_updates", nUpdates);
            logger.dump(numTimesteps);
        }
    }

    /**
     * Clip the gradient norm of the given modules.
     */
    protected void clipGradNorm(org.bytedeco.pytorch.nn.Module m1,
                                org.bytedeco.pytorch.nn.Module m2,
                                float maxNorm) {
        if (maxNorm <= 0) return;
        List<org.bytedeco.pytorch.nn.Module> mods = new ArrayList<>();
        if (m1 != null) mods.add(m1);
        if (m2 != null) mods.add(m2);
        double sumSq = 0.0;
        List<Tensor> grads = new ArrayList<>();
        for (org.bytedeco.pytorch.nn.Module m : mods) {
            try {
                org.bytedeco.pytorch.StringTensorDict params = m.named_parameters();
                for (long i = 0; i < params.size(); i++) {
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
    }

    /** Metrics from the last {@link #train(int, int)} call. */
    public TD3TrainMetrics getLastMetrics() {
        return lastMetrics;
    }

    /** @return the TD3 actor. */
    public TD3Actor getActor() {
        return actor;
    }

    /** @return the first online critic. */
    public TD3Critic getCritic() {
        return critic;
    }

    /** @return the second online critic. */
    public TD3Critic getCritic2() {
        return critic2;
    }

    /** @return the first target critic. */
    public TD3Critic getCriticTarget() {
        return criticTarget;
    }

    /** @return the second target critic. */
    public TD3Critic getCritic2Target() {
        return critic2Target;
    }

    @Override
    protected Tensor sampleAction() {
        if (actor == null) return super.sampleAction();
        Tensor obs = (lastObservations != null && lastObservations.length > 0) ? lastObservations[0] : null;
        if (obs == null) return super.sampleAction();
        // ★ V2 (Python parity): the rollout action is sampled under
        // `torch.no_grad()` (Python SB3: `with th.no_grad(): action = ...`).
        try (NoGradGuard noGrad = new NoGradGuard()) {
            Tensor o = obs;
            if (o.dim() == 1) o = o.reshape(new long[]{1, o.numel()});
            else if (o.dim() > 2) o = o.reshape(new long[]{o.size(0), -1});
            Tensor action = actor.forward(o);
            if (actionNoise != null) {
                try { action = actionNoise.apply(action); } catch (Throwable ignored) {}
            }
            return action;
        } catch (Throwable t) {
            return super.sampleAction();
        }
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        if (actor == null) {
            return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
        }
        try {
            actor.eval();
            Tensor obs = observation;
            if (obs.dim() == 1) obs = obs.reshape(new long[]{1, obs.numel()});
            else if (obs.dim() > 2) obs = obs.reshape(new long[]{obs.size(0), -1});
            return new Prediction(actor.forward(obs));
        } catch (Throwable t) {
            // ★ 企业级：不再返回 zeros(1) 这种<b>假动作</b>。
            //   上游的 episode 逻辑会把它当成合法动作，reward 曲线直接失真。
            TrainingDiagnostics.getGlobal().record(t, "predict");
            throw new IllegalStateException("TD3: predict failed — " + t.getMessage(), t);

        }
    }
}
