/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.BaseCallback;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Base class for on-policy algorithms (PPO, A2C).
 */
public abstract class OnPolicyAlgorithm extends BaseAlgorithm {

    protected int nSteps = 2048;
    protected float gamma = 0.99f;
    protected float gaeLambda = 0.95f;
    protected float entCoef = 0.0f;
    protected float vfCoef = 0.5f;
    protected float maxGradNorm = 0.5f;

    protected OnPolicyAlgorithm(
            String policyType,
            VecEnv env,
            Schedule learningRate,
            int nSteps,
            float gamma,
            float gaeLambda,
            float entCoef,
            float vfCoef,
            float maxGradNorm,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(policyType, env, learningRate, null, verbose, device, seed);
        this.nSteps = nSteps;
        this.gamma = gamma;
        this.gaeLambda = gaeLambda;
        this.entCoef = entCoef;
        this.vfCoef = vfCoef;
        this.maxGradNorm = maxGradNorm;
    }

    @Override
    protected void _setupModel() {
        _setupLrSchedule();

        // ★ Python parity ★ — the order matters and mirrors
        // `OnPolicyAlgorithm._setup_model()`:
        //
        //     self._setup_lr_schedule()
        //     self.set_random_seed(self.seed)
        //     self.rollout_buffer = self.rollout_buffer_class(...)
        //
        // `set_random_seed()` seeds Python's, NumPy's and PyTorch's global
        // generators *and* stores the per-environment seeds in the vec env
        // (`self._seeds = [seed + idx]`), which are handed to the
        // environments at the next reset.  The Java port did neither the
        // env seeding nor the NumPy seeding, so the environments started
        // from a different initial state than Python's and the rollout
        // buffer drew a different mini-batch permutation.
        if (seed != null) {
            Utils.setRandomSeed(seed, false);
            setRandomSeed(seed.longValue());
        }

        _setupRolloutBuffer();
        // SB3's `set_random_seed()` calls `np.random.seed(seed)`, and the
        // rollout buffer's mini-batch permutation comes from that very
        // NumPy generator.  Seeding the buffer with the same value
        // reproduces Python's batch order.
        if (seed != null && rolloutBuffer instanceof RolloutBuffer) {
            ((RolloutBuffer) rolloutBuffer).setNumpySeed(seed);
        }
        _setupPolicy();
        if (policy != null) {
            policy.trainMode();
        }

        // Python: OnPolicyAlgorithm._setup_model() → self._maybe_recommend_cpu()
        maybeRecommendCpu("ActorCriticPolicy");
    }

    /**
     * Warn when running an MLP policy on the GPU.
     *
     * <p><b>对应 Python：{@code OnPolicyAlgorithm._maybe_recommend_cpu}
     * （{@code common/on_policy_algorithm.py:142-165}）。</b></p>
     *
     * <pre>{@code
     * def _maybe_recommend_cpu(self, mlp_class_name: str = "ActorCriticPolicy") -> None:
     *     policy_class_name = self.policy_class.__name__
     *     if self.device != th.device("cpu") and policy_class_name == mlp_class_name:
     *         warnings.warn(
     *             f"You are trying to run {self.__class__.__name__} on the GPU, "
     *             "but it is primarily intended to run on the CPU when not using a CNN policy ..."
     *         )
     * }</pre>
     *
     * <p>Python 语义：只有在<b>非 CPU</b> 设备 + <b>MLP 策略</b>时
     * 才发出警告 —— 因为小网络在 GPU 上跑反而更慢。</p>
     *
     * @param mlpClassName the policy class name considered "MLP"
     */
    protected void maybeRecommendCpu(String mlpClassName) {
        if (policy == null || device == null) return;
        try {
            // ★ JavaCPP 陷阱 ★ — `Device.type()` returns a *fresh* enum
            // instance whose identity is **not** the same as
            // `DeviceType.CPU` (JavaCPP maps the C++ enum to a new Java
            // object on every call).  Comparing with `==` therefore always
            // fails and the warning is emitted even on the CPU.
            // `intern()` returns the canonical constant, so the comparison
            // must go through it.
            boolean isCpu = device.type().intern()
                    == org.bytedeco.pytorch.global.torch.DeviceType.CPU;
            String policyClassName = policy.getClass().getSimpleName();
            if (!isCpu && mlpClassName.equals(policyClassName)) {
                System.err.println(
                    "[WARNING] You are trying to run " + getClass().getSimpleName()
                    + " on the GPU, but it is primarily intended to run on the CPU when not using"
                    + " a CNN policy (you are using " + policyClassName
                    + " which should be a MlpPolicy). See"
                    + " https://github.com/DLR-RM/stable-baselines3/issues/1245 for more info."
                    + " You can pass `device='cpu'` to force using the CPU."
                    + " Note: The model will train, but the GPU utilization will be poor"
                    + " and you might encounter OOM issues.");
            }
        } catch (Throwable ignored) {
            // 警告失败不应影响训练
        }
    }

    /**
     * Create the rollout buffer.
     *
     * <p><b>对应 Python：{@code OnPolicyAlgorithm._setup_model}
     * （{@code common/on_policy_algorithm.py:117-135}）。</b></p>
     *
     * <pre>{@code
     * if self.rollout_buffer_class is None:
     *     if isinstance(self.observation_space, spaces.Dict):
     *         self.rollout_buffer_class = DictRolloutBuffer
     *     else:
     *         self.rollout_buffer_class = RolloutBuffer
     *
     * self.rollout_buffer = self.rollout_buffer_class(
     *     self.n_steps, self.observation_space, self.action_space,
     *     device=self.device, gamma=self.gamma, gae_lambda=self.gae_lambda,
     *     n_envs=self.n_envs, **self.rollout_buffer_kwargs,
     * )
     * }</pre>
     *
     * <p><b>★ 1:1 修正 ★</b>：之前 Java 侧无论观测空间是什么类型都构造
     * {@code RolloutBuffer} —— 于是 dict 观测空间下观测被当成单个张量存储，
     * per-key 的结构直接丢失。</p>
     */
    protected void _setupRolloutBuffer() {
        if (observationSpace == null || actionSpace == null) {
            rolloutBuffer = null;
            return;
        }
        if (observationSpace instanceof org.bytedeco.pytorch.rl.gymnasium.spaces.Dict) {
            rolloutBuffer = new DictRolloutBuffer(
                    nSteps,
                    observationSpace,
                    actionSpace,
                    device,
                    gamma,
                    gaeLambda,
                    nEnvs
            );
            return;
        }
        rolloutBuffer = new RolloutBuffer(
                nSteps,
                observationSpace,
                actionSpace,
                device,
                gamma,
                gaeLambda,
                nEnvs
        );
    }

    protected void _setupPolicy() {
        long[] netArch = getNetArchFromKwargs();
        ActivationFn activationFn = getActivationFnFromKwargs();

        if (observationSpace == null || actionSpace == null) {
            policy = null;
            return;
        }

        policy = new ActorCriticPolicy(
            observationSpace,
            actionSpace,
            lrSchedule,
            device,
            netArch,
            activationFn,
            0.0f,
            true
        );
    }

    protected long[] getNetArchFromKwargs() {
        Object netArch = policy_kwargs.get("net_arch");
        if (netArch instanceof long[]) {
            return (long[]) netArch;
        }
        return new long[]{64, 64};
    }

    protected ActivationFn getActivationFnFromKwargs() {
        Object activationFn = policy_kwargs.get("activation_fn");
        if (activationFn instanceof ActivationFn) {
            return (ActivationFn) activationFn;
        }
        return ActivationFn.TANH;
    }

    @Override
    @SuppressWarnings({"unchecked", "rawtypes"})
    protected boolean collectRollouts(int nRolloutSteps) {
        if (rolloutBuffer == null || !(rolloutBuffer instanceof RolloutBuffer)) {
            return false;
        }

        RolloutBuffer buffer = (RolloutBuffer) rolloutBuffer;
        buffer.reset();

        if (policy == null || lastObservations == null) {
            return false;
        }

        ActorCriticPolicy acPolicy = (policy instanceof ActorCriticPolicy) ? (ActorCriticPolicy) policy : null;

        for (int step = 0; step < nRolloutSteps; step++) {
            try {
                Tensor[] obsBatch = lastObservations;
                Tensor obsTensor = stackTensors(obsBatch);

                Tensor actions = sampleActions(policy, obsTensor);
                if (actions == null) {
                    return false;
                }

                // One action per environment, taken from the batched sample.
                Tensor[] actArr = new Tensor[nEnvs];
                for (int j = 0; j < nEnvs; j++) {
                    actArr[j] = (actions.size(0) > j) ? actions.select(0, j) : actions;
                }

                // Step every environment exactly once, in a single vec-env call.
                Tensor[] newObs = new Tensor[nEnvs];
                float[] rewards = new float[nEnvs];
                boolean[] terminated = new boolean[nEnvs];
                boolean[] truncated = new boolean[nEnvs];
                List<Map<String, Object>> infos = new ArrayList<>();
                try {
                    StepResult<Tensor>[] res = env.step(actArr);
                    for (int j = 0; j < nEnvs; j++) {
                        newObs[j] = res[j].observation();
                        rewards[j] = (float) res[j].reward();
                        terminated[j] = res[j].terminated();
                        truncated[j] = res[j].truncated();
                        infos.add(res[j].info());
                    }
                } catch (Throwable t) {
                    if (verbose >= 1) {
                        System.err.println("Collect rollout step error: " + t.getMessage());
                    }
                    return false;
                }

                // Evaluate the batched observation once: this is both cheaper
                // and more accurate than one forward pass per environment.
                Tensor batchValues = null;
                Tensor batchLogProbs = null;
                if (acPolicy != null) {
                    batchValues = acPolicy.predictValues(obsTensor);
                    batchLogProbs = acPolicy.evaluateLogProbs(obsTensor, actions);
                }

                for (int k = 0; k < nEnvs; k++) {
                    boolean done = terminated[k] || truncated[k];
                    float reward = rewards[k];

                    // Python SB3 stores `episode_starts[t] == 1` exactly when
                    // step t is the first step of an episode. The buffer
                    // advances that flag when the *previous* step ended, so
                    // the flag written for step t reflects the transition
                    // that produced it.
                    Tensor episodeStart = (lastEpisodeStarts != null)
                            ? lastEpisodeStarts.select(0, k) : null;

                    Tensor v = null;
                    Tensor lp = null;
                    if (acPolicy != null) {
                        // Detach: the rollout buffer stores *data*, not a live
                        // autograd graph. PPO runs several epochs over the same
                        // rollout, so a retained graph would be traversed again
                        // and fail with "Trying to backward through the graph a
                        // second time".
                        v = selectRow(batchValues, k);
                        lp = selectRow(batchLogProbs, k);
                        if (v != null) {
                            v = v.detach();
                        }
                        if (lp != null) {
                            lp = lp.detach();
                        }
                    }

                    buffer.add(
                            lastObservations[k],
                            actArr[k],
                            reward,
                            episodeStart,
                            v,
                            lp
                    );

                    lastObservations[k] = newObs[k];
                }

                // Advance the episode-start flags: after a terminal step the
                // next step starts a new episode. This mirrors Python SB3's
                // `self._last_episode_starts = dones.reshape((-1,))` after
                // the buffer has been written.
                if (lastEpisodeStarts != null) {
                    for (int k = 0; k < nEnvs; k++) {
                        float doneVal = (terminated[k] || truncated[k]) ? 1.0f : 0.0f;
                        try {
                            lastEpisodeStarts.narrow(0, k, 1).copy_(
                                    org.bytedeco.pytorch.global.torch.tensor(new float[]{doneVal})
                            );
                        } catch (Throwable ignored) {}
                    }
                }
                numTimesteps += nEnvs;

                // ★ Python-SB3 parity: `self._callback.on_step()` is invoked
                //   after every environment step. Without this the callback
                //   API (EvalCallback, ProgressBarCallback, custom
                //   renderers) would never fire.
                if (currentCallback != null) {
                    try {
                        if (!currentCallback.onStep()) {
                            return false;
                        }
                    } catch (Throwable t) {
                        if (verbose >= 1) {
                            System.err.println("Callback error: " + t.getMessage());
                        }
                    }
                }

                // Feed the per-episode statistics into the logger.
                try {
                    Tensor donesT = org.bytedeco.pytorch.global.torch.tensor(
                            new float[]{terminated[0] || truncated[0] ? 1f : 0f});
                    _updateInfoBuffer(infos, donesT);
                } catch (Throwable ignored) {
                }
            } catch (Throwable t) {
                if (verbose >= 1) {
                    System.err.println("Collect rollout error: " + t.getMessage());
                }
                return false;
            }
        }

        try {
            Tensor[] finalObs = lastObservations;
            Tensor finalObsTensor = stackTensors(finalObs);
            Tensor lastValues = (acPolicy != null) ? acPolicy.predictValues(finalObsTensor) : null;
            if (lastValues != null) {
                // `lastEpisodeStarts` now holds the terminal flag of the last
                // collected step (1 = the episode ended), which is exactly the
                // `dones` argument Python SB3 passes here.
                //
                // The bootstrap value is detached: it is only used as a
                // constant in the return computation, and keeping the graph
                // alive would break the next epoch's backward pass.
                buffer.computeReturnsAndAdvantage(lastValues.detach(), lastEpisodeStarts);
            }
        } catch (Throwable t) {
            if (verbose >= 1) {
                System.err.println("Compute returns error: " + t.getMessage());
            }
        }
        return true;
    }

    /** Extract row {@code k} of a {@code [batch, ...]} tensor as a 0-dim tensor. */
    private static Tensor selectRow(Tensor t, int k) {
        if (t == null || t.isNull()) {
            return null;
        }
        try {
            return t.dim() == 1 ? t.select(0, k) : t.select(0, k);
        } catch (Throwable e) {
            return null;
        }
    }

    private Tensor stackTensors(Tensor[] tensors) {
        java.util.List<Tensor> list = new java.util.ArrayList<>(tensors.length);
        for (Tensor t : tensors) {
            if (t != null) list.add(t);
        }
        if (list.isEmpty()) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
        }
        try {
            return Utils.stackTensors(list);
        } catch (Throwable t) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
        }
    }

    private Tensor sampleActions(BasePolicy policy, Tensor obs) {
        // ★ V2 (Python parity): the rollout action is sampled under
        // `torch.no_grad()` (Python SB3: `with th.no_grad(): action, ... = self.policy(...)`).
        // Without it the action still carries the actor's autograd graph and
        // writing it into the rollout buffer pollutes the buffer's autograd
        // history.
        try (NoGradGuard noGrad = new NoGradGuard()) {
            Prediction pred = policy.predict(obs, false);
            return pred.action();
        } catch (Throwable t) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
        }
    }

    @Override
    protected abstract void train();

    @Override
    public BaseAlgorithm learn(
            long totalTimesteps,
            BaseCallback callback,
            int logInterval,
            boolean resetNumTimesteps
    ) {
        totalTimesteps = _setupLearn(totalTimesteps, callback, logInterval, resetNumTimesteps);

        if (policy == null) {
            _setupModel();
        }

        if (callback != null) {
            callback.onTrainingStart(new HashMap<>(), new HashMap<>());
        }

        int iteration = 0;
        while (numTimesteps < totalTimesteps) {
            boolean continueTraining = collectRollouts(nSteps);
            if (!continueTraining) {
                break;
            }

            _updateCurrentProgress(numTimesteps, totalTimesteps);

            try {
                train();
            } catch (Throwable t) {
                if (verbose >= 1) {
                    System.err.println("Train error: " + t.getMessage());
                }
                break;
            }

            if (logInterval > 0 && iteration % logInterval == 0) {
                try {
                    dumpLogs(iteration);
                } catch (Throwable t) {}
            }
            iteration++;
        }

        if (callback != null) {
            try { callback.onTrainingEnd(); } catch (Throwable t) {}
        }
        return this;
    }
}
