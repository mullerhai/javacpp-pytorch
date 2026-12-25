/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.sac;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.stable_baselines3.common.OffPolicyAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.TrainingDiagnostics;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Soft Actor-Critic (SAC) algorithm.
 *
 * <p>One-to-one port of {@code stable_baselines3/sac/sac.py}.</p>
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
 * # 1. Critic update
 * with th.no_grad():
 *     next_action, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
 *     qf1_next_target = self.critic_target(replay_data.next_observations, next_action)
 *     qf2_next_target = self.critic2_target(replay_data.next_observations, next_action)
 *     min_qf_next_target = th.min(qf1_next_target, qf2_next_target) - alpha * next_log_prob
 *     next_q_value = replay_data.rewards + (1 - replay_data.dones) * self.gamma * min_qf_next_target
 * qf1 = self.critic(replay_data.observations, replay_data.actions)
 * qf2 = self.critic2(replay_data.observations, replay_data.actions)
 * critic_loss = th.nn.functional.mse_loss(qf1, next_q_value) + th.nn.functional.mse_loss(qf2, next_q_value)
 *
 * # 2. Actor update
 * pi_action, pi_log_prob = self.actor.action_log_prob(replay_data.observations)
 * qf1_pi = self.critic(replay_data.observations, pi_action)
 * qf2_pi = self.critic2(replay_data.observations, pi_action)
 * min_qf_pi = th.min(qf1_pi, qf2_pi)
 * actor_loss = (alpha * pi_log_prob - min_qf_pi).mean()
 *
 * # 3. Entropy coefficient (automatic tuning)
 * if self.automatic_entropy_tuning:
 *     alpha_loss = -(self.log_alpha * (pi_log_prob + self.target_entropy).detach()).mean()
 * }</pre>
 */
public class SAC extends OffPolicyAlgorithm {

    protected SACActor actor;
    protected SACCritic critic;
    protected SACCritic critic2;
    protected SACCritic criticTarget;
    protected SACCritic critic2Target;

    /** Optimizer for the actor network. */
    protected Optimizer actorOptimizer;
    /** Optimizer for the two critic networks. */
    protected Optimizer criticOptimizer;
    /** Optimizer for the log entropy coefficient (automatic tuning). */
    protected Optimizer alphaOptimizer;

    /** The (learned) entropy coefficient. */
    protected Tensor logAlpha;

    public static final Map<String, Class<? extends ActorCriticPolicy>> POLICY_ALIASES = Map.of(
        "MlpPolicy", ActorCriticPolicy.class,
        "CnnPolicy", ActorCriticPolicy.class,
        "MultiInputPolicy", ActorCriticPolicy.class
    );

    protected float entCoef = 0.0f;
    protected float targetEntropy = -1.0f;
    protected boolean autoEntCoef = true;
    protected int targetUpdateInterval = 1;

    /** Metrics from the last {@link #train(int, int)} call. */
    protected SACTrainMetrics lastMetrics = new SACTrainMetrics();

    public SAC(
            String policyType,
            VecEnv env,
            float learningRate,
            int bufferSize,
            int batchSize,
            float tau,
            float gamma,
            int trainFreq,
            int gradientSteps,
            float entCoef,
            float targetEntropy,
            int targetUpdateInterval,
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
        this.entCoef = entCoef;
        this.targetEntropy = targetEntropy;
        this.targetUpdateInterval = targetUpdateInterval;
        _setupModel();
    }

    public static SAC create(String policyType, VecEnv env) {
        return new SAC(
            policyType, env,
            3e-4f, 100000, 256, 0.005f, 0.99f, 1, 1,
            0.0f, -1.0f, 1,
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

        actor = new SACActor(obsDim, actionDim, netArch, activationFn);
        critic = new SACCritic(obsDim, actionDim, netArch, activationFn);
        critic2 = new SACCritic(obsDim, actionDim, netArch, activationFn);
        criticTarget = new SACCritic(obsDim, actionDim, netArch, activationFn);
        critic2Target = new SACCritic(obsDim, actionDim, netArch, activationFn);

        // Initialise the target critics from the online critics (Python:
        // `self.critic_target = self.critic.deepcopy()`).
        StateDictCopy.copyParameters(critic, criticTarget);
        StateDictCopy.copyParameters(critic2, critic2Target);
        criticTarget.eval();
        critic2Target.eval();

        // ★ P0-1: register the policy with the base class. Without this the
        // base class' `collectRollouts()` bails out with `policy == null`
        // and `learn()` spins in an infinite loop (numTimesteps stays 0).
        policy = new SACPolicy(observationSpace, actionSpace,
                actor, critic, critic2, criticTarget, critic2Target);
        try { policy.trainMode(); } catch (Throwable ignored) {}

        float lr = 3e-4f;
        try {
            if (lrSchedule != null) lr = lrSchedule.getValue(1.0f);
        } catch (Throwable ignored) {}

        try {
            actorOptimizer = new Adam(actor.parameters(), new AdamOptions().lr(lr));
        } catch (Throwable t) {
            if (verbose >= 1) System.err.println("SAC actor optimizer failed: " + t.getMessage());
        }
        try {
            // The two critics share a single optimizer, exactly like Python's
            // `self.critic.optimizer` covering both Q-networks. The
            // JavaCPP binding takes a flat parameter list, so the tensors of
            // both networks are concatenated.
            org.bytedeco.pytorch.TensorVector allParams =
                    new org.bytedeco.pytorch.TensorVector();
            appendParams(critic, allParams);
            appendParams(critic2, allParams);
            criticOptimizer = new Adam(allParams, new AdamOptions().lr(lr));
        } catch (Throwable t) {
            if (verbose >= 1) System.err.println("SAC critic optimizer failed: " + t.getMessage());
        }

        // Automatic entropy tuning (Python: `automatic_entropy_tuning`).
        if (autoEntCoef) {
            try {
                Tensor init = torch.zeros(new long[]{1}).add(new Scalar(Math.log(Math.max(1e-8, entCoef))));
                init.set_requires_grad(true);
                logAlpha = init;
                alphaOptimizer = new Adam(new TensorVector(init), new AdamOptions().lr(lr));
            } catch (Throwable t) {
                if (verbose >= 1) System.err.println("SAC alpha optimizer failed: " + t.getMessage());
            }
        }

        // Python: SAC._setup_model() → self._create_aliases()
        createAliases();
    }

    /**
     * Create the convenience aliases to the policy's networks.
     *
     * <p><b>对应 Python：{@code SAC._create_aliases}
     * （{@code stable_baselines3/sac/sac.py:200-204}）。</b></p>
     *
     * <pre>{@code
     * def _create_aliases(self) -> None:
     *     self.actor = self.policy.actor
     *     self.critic = self.policy.critic
     *     self.critic_target = self.policy.critic_target
     * }</pre>
     */
    protected void createAliases() {
        SACPolicy sacPolicy = (policy instanceof SACPolicy) ? (SACPolicy) policy : null;
        if (sacPolicy == null) return;
        this.actor = sacPolicy.getActor();
        this.critic = sacPolicy.getCritic();
        this.critic2 = sacPolicy.getCritic2();
        this.criticTarget = sacPolicy.getCriticTarget();
        this.critic2Target = sacPolicy.getCritic2Target();
    }

    /**
     * Append every parameter tensor of {@code m} to {@code out}.
     *
     * <p>The JavaCPP {@code Adam} binding accepts a flat {@code TensorVector}
     * of parameters rather than a list of modules, so multi-module optimizers
     * (SAC's twin critic, TD3's actor+critic) have to gather their
     * parameters first.</p>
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

    private int getObservationDim() {        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(observationSpace)) {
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
     * Run the SAC update.
     *
     * @param gradientSteps number of gradient steps to perform
     * @param batchSize     minibatch size
     */
    @Override
    public void train(int gradientSteps, int batchSize) {
        if (actor == null || critic == null || critic2 == null
                || criticTarget == null || critic2Target == null) {
            return;
        }
        if (actorOptimizer == null || criticOptimizer == null) {
            return;
        }
        if (replayBuffer == null || replayBuffer.size() < batchSize) {
            return;
        }

        lastMetrics = new SACTrainMetrics();
        actor.train(true);
        critic.train(true);
        critic2.train(true);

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
                // `torch.no_grad()`.  Without it the target tensor stays part
                // of the actor's autograd graph, so `critic_loss.backward()`
                // back-propagates *into the actor* as well:
                //   1. the actor's gradients get polluted with the target
                //      path (the actor is then updated twice per step), and
                //   2. the actor's saved tensors are freed by the critic
                //      backward, which makes the *next* iteration fail with
                //      "Trying to backward through the graph a second time".
                // Python SB3 (`sac.py`) does exactly this:
                //     with th.no_grad():
                //         next_action, next_log_prob = self.policy.actor(...)
                Tensor nextQValue;
                try (NoGradGuard noGrad = new NoGradGuard()) {
                    Tensor[] nextSample = actor.forwardWithLogProb(nextObsFlat);
                    Tensor nextAction = nextSample[0];
                    Tensor nextLogProb = nextSample[1].reshape(new long[]{nextSample[1].size(0)});

                    Tensor qf1Next = criticTarget.q1Forward(nextObsFlat, nextAction);
                    Tensor qf2Next = critic2Target.q2Forward(nextObsFlat, nextAction);
                    Tensor minQfNext = torch.minimum(qf1Next, qf2Next);

                    float alpha = currentAlpha();
                    // min_qf_next_target = min_qf_next - alpha * next_log_prob
                    minQfNext = minQfNext.sub(nextLogProb.reshape(new long[]{minQfNext.size(0), 1})
                            .mul(new Scalar(alpha)));

                    // next_q_value = r + (1 - done) * gamma * min_qf_next_target
                    Tensor r = rewards.reshape(new long[]{rewards.size(0), 1});
                    Tensor d = dones.reshape(new long[]{dones.size(0), 1});
                    nextQValue = r.add(d.neg().add(new Scalar(1.0f))
                            .mul(new Scalar(gamma)).mul(minQfNext));
                } catch (Throwable t) {
                    if (verbose >= 1) System.err.println("SAC target error: " + t.getMessage());
                    continue;
                }

                Tensor qf1 = critic.q1Forward(obsFlat, actionsFlat);
                Tensor qf2 = critic2.q2Forward(obsFlat, actionsFlat);
                Tensor criticLoss = org.bytedeco.pytorch.rl.RLMath.mseLoss(qf1, nextQValue)
                        .add(org.bytedeco.pytorch.rl.RLMath.mseLoss(qf2, nextQValue));

                criticOptimizer.zero_grad();
                criticLoss.backward();
                clipGradNorm(critic, critic2, maxGradNorm);
                criticOptimizer.step();

                // ---- 2. Actor update ----
                Tensor actorLoss;
                Tensor piLogProb = null;
                try {
                    Tensor[] piSample = actor.forwardWithLogProb(obsFlat);
                    Tensor piAction = piSample[0];
                    piLogProb = piSample[1].reshape(new long[]{piSample[1].size(0), 1});

                    Tensor qf1Pi = critic.q1Forward(obsFlat, piAction);
                    Tensor qf2Pi = critic2.q2Forward(obsFlat, piAction);
                    Tensor minQfPi = torch.minimum(qf1Pi, qf2Pi);

                    float alpha = currentAlpha();
                    // actor_loss = (alpha * pi_log_prob - min_qf_pi).mean()
                    actorLoss = piLogProb.mul(new Scalar(alpha)).sub(minQfPi).mean();
                } catch (Throwable t) {
                    if (verbose >= 1) System.err.println("SAC actor error: " + t.getMessage());
                    continue;
                }

                actorOptimizer.zero_grad();
                actorLoss.backward();
                clipGradNorm(actor, null, maxGradNorm);
                actorOptimizer.step();

                // ---- 3. Entropy coefficient update ----
                float alphaLossValue = 0f;
                if (autoEntCoef && alphaOptimizer != null && logAlpha != null && piLogProb != null) {
                    try {
                        // alpha_loss = -(log_alpha * (pi_log_prob + target_entropy).detach()).mean()
                        float te = targetEntropy > 0 ? targetEntropy
                                : -(float) getActionDim();
                        Tensor alphaLoss = logAlpha.mul(piLogProb.add(new Scalar(te)).detach()).neg().mean();
                        alphaOptimizer.zero_grad();
                        alphaLoss.backward();
                        alphaOptimizer.step();
                        alphaLossValue = (float) alphaLoss.item().toDouble();
                    } catch (Throwable t) {
                        if (verbose >= 1) System.err.println("SAC alpha error: " + t.getMessage());
                    }
                }

                // ---- 4. Target network sync ----
                nUpdates++;
                if (targetUpdateInterval > 0 && nUpdates % targetUpdateInterval == 0) {
                    StateDictCopy.softUpdate(critic, criticTarget, tau);
                    StateDictCopy.softUpdate(critic2, critic2Target, tau);
                }

                lastMetrics.criticLoss = (float) criticLoss.item().toDouble();
                lastMetrics.actorLoss = (float) actorLoss.item().toDouble();
                lastMetrics.alphaLoss = alphaLossValue;
                lastMetrics.entropy = (float) piLogProb.mean().neg().item().toDouble();
                lastMetrics.alpha = currentAlpha();
                lastMetrics.nUpdates++;

                if (logger != null) {
                    logger.record("train/critic_loss", lastMetrics.criticLoss);
                    logger.record("train/actor_loss", lastMetrics.actorLoss);
                    logger.record("train/alpha", lastMetrics.alpha);
                    logger.record("train/entropy", lastMetrics.entropy);
                }
            } catch (Throwable t) {
                if (verbose >= 1) {
                    System.err.println("SAC train error: " + t.getMessage());
                }
            }
        }

        if (logger != null) {
            logger.record("train/n_updates", nUpdates);
            logger.dump(numTimesteps);
        }
    }

    /** The current entropy coefficient {@code alpha}. */
    protected float currentAlpha() {
        if (logAlpha != null) {
            try {
                return (float) Math.exp(logAlpha.detach().item().toDouble());
            } catch (Throwable ignored) {
            }
        }
        return entCoef;
    }

    /**
     * Clip the gradient norm of the given modules.
     *
     * <p>Mirrors {@code torch.nn.utils.clip_grad_norm_}.</p>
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
    public SACTrainMetrics getLastMetrics() {
        return lastMetrics;
    }

    /** @return the SAC actor. */
    public SACActor getActor() {
        return actor;
    }

    /** @return the first online critic. */
    public SACCritic getCritic() {
        return critic;
    }

    /** @return the second online critic. */
    public SACCritic getCritic2() {
        return critic2;
    }

    /** @return the first target critic. */
    public SACCritic getCriticTarget() {
        return criticTarget;
    }

    /** @return the second target critic. */
    public SACCritic getCritic2Target() {
        return critic2Target;
    }

    @Override
    protected Tensor sampleAction() {
        if (actor == null) return super.sampleAction();
        Tensor obs = (lastObservations != null && lastObservations.length > 0) ? lastObservations[0] : null;
        if (obs == null) return super.sampleAction();
        // ★ V2 (Python parity): the rollout action is sampled under
        // `torch.no_grad()` (Python SB3: `with th.no_grad(): action = ...`).
        // Otherwise the action still carries the actor's autograd graph, and
        // writing it into the replay buffer pollutes the buffer's autograd
        // history (see `SlotView.writeVector`).
        try (NoGradGuard noGrad = new NoGradGuard()) {
            Tensor o = obs;
            if (o.dim() == 1) o = o.reshape(new long[]{1, o.numel()});
            else if (o.dim() > 2) o = o.reshape(new long[]{o.size(0), -1});
            return actor.forward(o, false);
        } catch (Throwable t) {
            return super.sampleAction();
        }
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        if (actor == null) {
            return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
        }
        // ★ V2 (Python parity): inference runs under `torch.no_grad()`.
        try (NoGradGuard noGrad = new NoGradGuard()) {
            actor.eval();
            Tensor obs = observation;
            if (obs.dim() == 1) obs = obs.reshape(new long[]{1, obs.numel()});
            else if (obs.dim() > 2) obs = obs.reshape(new long[]{obs.size(0), -1});
            return new Prediction(actor.forward(obs, deterministic));
        } catch (Throwable t) {
            // ★ 企业级：不再返回 zeros(1) 这种<b>假动作</b>。
            //   上游的 episode 逻辑会把它当成合法动作，reward 曲线直接失真。
            TrainingDiagnostics.getGlobal().record(t, "predict");
            throw new IllegalStateException("SAC: predict failed — " + t.getMessage(), t);

        }
    }
}
