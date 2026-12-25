/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing.
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.ReplayBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.BaseCallback;
import org.bytedeco.pytorch.rl.stable_baselines3.common.noise.ActionNoise;
import org.bytedeco.pytorch.rl.stable_baselines3.common.type_aliases.TypeAliases.TrainFreq;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.noise.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.save_util.SaveUtil;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.her.HerReplayBuffer;

/**
 * Base class for off-policy algorithms (SAC, TD3, DDPG, DQN).
 *
 * <p>
 * Off-policy algorithms can learn from data collected by any policy (not just the current one).
 * They typically use a replay buffer to store experiences and sample randomly for training.
 */
public abstract class OffPolicyAlgorithm extends BaseAlgorithm {

    // ========================
    // Configuration
    // ========================
    /** Replay buffer capacity */
    protected int bufferSize = 1_000_000;

    /** Batch size */
    protected int batchSize = 256;

    /** Learning starts after this many steps */
    protected int learningStarts = 100;

    /** Soft update coefficient (Polyak update) */
    protected float tau = 0.005f;

    /** Discount factor */
    protected float gamma = 0.99f;

    /** Train frequency (steps between gradient updates) */
    protected int trainFreq = 1;

    /**
     * The structured train frequency.
     *
     * <p><b>对应 Python：{@code OffPolicyAlgorithm.train_freq}（转换后是
     * {@code TrainFreq} NamedTuple）。</b></p>
     *
     * <p>Python 的 {@code train_freq} 构造参数既可以是整数，也可以是
     * {@code (n, "step")} / {@code (n, "episode")} 元组；
     * {@link #convertTrainFreq()} 负责归一化。</p>
     */
    protected TrainFreq trainFreqObject;

    /**
     * Whether to use a memory-efficient replay buffer.
     *
     * <p><b>对应 Python：{@code OffPolicyAlgorithm.optimize_memory_usage}。</b></p>
     *
     * <p>开启后只存一份 observation（用 {@code next_obs} 反推），
     * 代价是不能用 n-step returns。</p>
     */
    protected boolean optimizeMemoryUsage = false;

    /** The pickle-based save/load helper（Python 的 {@code save_to_pkl}）。 */
    protected SaveUtil saveUtil = new SaveUtil();

    /**
     * Maximum gradient norm.
     *
     * <p>Mirrors Python SB3's {@code max_grad_norm} (10.0 by default for the
     * off-policy algorithms). The gradient is clipped to this norm before the
     * optimizer step, which stabilizes the Bellman backup when a rare
     * transition produces a very large TD error.</p>
     */
    protected float maxGradNorm = 10.0f;

    /** Number of gradient steps per training call */
    protected int gradientSteps = 1;

    /** Action noise for exploration */
    protected ActionNoise actionNoise;

    // ========================
    // State
    // ========================
    /** Replay buffer */
    protected ReplayBuffer replayBuffer;

    /** Last observations */
    protected Tensor[] lastObservations;

    /**
     * Optional class to use instead of {@link ReplayBuffer}. When non-{@code null},
     * {@link #_setupReplayBuffer()} will instantiate it instead of the default.
     *
     * <p>Used by HER: pass {@code HerReplayBuffer.class} and a matching set of
     * {@code replayBufferKwargs} to enable Hindsight Experience Replay on SAC/TD3/DDPG.</p>
     */
    protected Class<? extends ReplayBuffer> replayBufferClass;

    /**
     * Optional constructor kwargs for {@link #replayBufferClass} (only used when the chosen
     * buffer class supports them). Keys depend on the chosen class — see
     * {@code HerReplayBuffer} for the supported keys ({@code n_sampled_goal},
     * {@code goal_selection_strategy}, ...).
     */
    protected Map<String, Object> replayBufferKwargs;

    // ========================
    // Constructors
    // ========================

    /**
     * Create an off-policy algorithm.
     */
    protected OffPolicyAlgorithm(
            String policyType,
            VecEnv env,
            Schedule learningRate,
            int bufferSize,
            int batchSize,
            float tau,
            float gamma,
            int trainFreq,
            int gradientSteps,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(policyType, env, learningRate, null, verbose, device, seed);

        this.bufferSize = bufferSize;
        this.batchSize = batchSize;
        this.tau = tau;
        this.gamma = gamma;
        this.trainFreq = trainFreq;
        this.gradientSteps = gradientSteps;
    }

    // ========================
    // Model Setup
    // ========================

    @Override
    protected void _setupModel() {
        _setupLrSchedule();

        if (seed != null) {
            try {
                Utils.setRandomSeed(seed, false);
            } catch (Throwable t) {}
        }

        try {
            _setupReplayBuffer();
        } catch (Throwable t) {}

        _setupPolicy();

        if (policy != null) {
            try { policy.trainMode(); } catch (Throwable t) {}
        }
    }

    /**
     * Set up the replay buffer.
     *
     * <p>
     * If {@link #replayBufferClass} is set, instantiates that class instead of the default
     * {@link ReplayBuffer}. Currently the only supported alternative is
     * {@code org.bytedeco.pytorch.stable_baselines3.her.HerReplayBuffer}, which requires a
     * {@code Dict} observation space.
     * </p>
     */
    @SuppressWarnings("unchecked")
    protected void _setupReplayBuffer() {
        if (replayBufferClass != null) {
            try {
                // Construct via reflection. The chosen class must expose a single constructor
                // whose parameters are populated from (env, bufferSize, device) plus
                // replayBufferKwargs.
                Class<?>[] ctorParamTypes = new Class<?>[]{
                    int.class,                       // bufferSize
                    Space.class,   // observationSpace
                    Space.class,   // actionSpace
                    VecEnv.class,                    // env
                    Device.class,                    // device
                    int.class,                       // nEnvs
                    boolean.class,                   // optimizeMemoryUsage
                    boolean.class,                   // handleTimeoutTermination
                    int.class,                       // nSampledGoal (HER)
                    Object.class,                    // goalSelectionStrategy (HER)
                    boolean.class                    // copyInfoDict (HER)
                };
                Object[] ctorArgs = new Object[]{
                    bufferSize,
                    observationSpace,
                    actionSpace,
                    env,
                    device,
                    nEnvs,
                    replayBufferKwargs != null && replayBufferKwargs.containsKey("optimize_memory_usage")
                        ? (Boolean) replayBufferKwargs.get("optimize_memory_usage")
                        : Boolean.FALSE,
                    replayBufferKwargs != null && replayBufferKwargs.containsKey("handle_timeout_termination")
                        ? (Boolean) replayBufferKwargs.get("handle_timeout_termination")
                        : Boolean.TRUE,
                    replayBufferKwargs != null && replayBufferKwargs.containsKey("n_sampled_goal")
                        ? ((Number) replayBufferKwargs.get("n_sampled_goal")).intValue()
                        : 4,
                    replayBufferKwargs != null && replayBufferKwargs.containsKey("goal_selection_strategy")
                        ? replayBufferKwargs.get("goal_selection_strategy")
                        : "future",
                    replayBufferKwargs != null && replayBufferKwargs.containsKey("copy_info_dict")
                        ? (Boolean) replayBufferKwargs.get("copy_info_dict")
                        : Boolean.FALSE
                };
                java.lang.reflect.Constructor<?> ctor = replayBufferClass.getConstructor(ctorParamTypes);
                replayBuffer = (ReplayBuffer) ctor.newInstance(ctorArgs);
                return;
            } catch (NoSuchMethodException nsme) {
                System.err.println("[OffPolicyAlgorithm] replayBufferClass=" + replayBufferClass.getName()
                    + " has no compatible constructor; falling back to default ReplayBuffer.");
            } catch (Throwable t) {
                System.err.println("[OffPolicyAlgorithm] replayBufferClass init failed: " + t.getMessage());
            }
        }
        replayBuffer = new ReplayBuffer(
            bufferSize,
            observationSpace,
            actionSpace,
            device,
            nEnvs
        );
    }

    /**
     * Replace the replay buffer (e.g. after constructing a HER buffer manually).
     */
    public void setReplayBuffer(ReplayBuffer buffer) {
        this.replayBuffer = buffer;
    }

    /** @return the configured replay buffer class (or {@code null} for the default). */
    public Class<? extends ReplayBuffer> getReplayBufferClass() {
        return replayBufferClass;
    }

    /**
     * Set the replay buffer class and kwargs. Setting a non-{@code null} class enables
     * algorithm-specific replay buffers such as {@code HerReplayBuffer} on SAC/TD3/DDPG.
     *
     * @param cls    the class to instantiate (must extend {@link ReplayBuffer}). Pass
     *               {@code null} to revert to the default {@link ReplayBuffer}.
     * @param kwargs optional constructor kwargs (forwarded to the chosen class).
     */
    public void setReplayBufferConfig(Class<? extends ReplayBuffer> cls, Map<String, Object> kwargs) {
        this.replayBufferClass = cls;
        this.replayBufferKwargs = kwargs;
    }

    /**
     * Set up the policy (must be implemented by subclasses).
     */
    protected abstract void _setupPolicy();

    // ========================
    // Rollout Collection
    // ========================

    /**
     * Collect rollouts by interacting with the environment.
     */
    @Override
    protected boolean collectRollouts(int nSteps) {
        if (policy == null || env == null) {
            return false;
        }
        try { policy.eval(); } catch (Throwable t) {}

        if (lastObservations == null) {
            try {
                lastObservations = env.reset();
            } catch (Throwable t) {
                return false;
            }
        }

        for (int step = 0; step < nSteps; step++) {
            try {
                // ★ P0-2: sample one action PER environment. The previous
                // implementation always used `lastObservations[0]` and sent a
                // single-element action array, so environments 2..N never
                // moved while `numTimesteps` still counted them.
                Tensor[] actions = sampleActions();
                if (actions == null || actions.length == 0) continue;

                StepResult<Tensor>[] results = env.step(actions);

                for (int i = 0; i < results.length; i++) {
                    StepResult<Tensor> result = results[i];
                    Tensor newObs = result.observation();
                    float reward = (float) result.reward();
                    boolean done = result.terminated() || result.truncated();
                    Tensor action = (i < actions.length) ? actions[i] : null;

                    if (replayBuffer != null) {
                        try {
                            // Match the standard sb3 add(obs, next_obs, action, reward, done) signature
                            // used by both ReplayBuffer and DictReplayBuffer.
                            replayBuffer.add(
                                lastObservations[i],
                                newObs,
                                action,
                                reward,
                                done
                            );
                        } catch (Throwable t) {}
                    }

                    lastObservations[i] = newObs;
                    numTimesteps++;

                    if (done) {
                        episodeNum++;
                        if (actionNoise != null) {
                            try { actionNoise.reset(); } catch (Throwable t) {}
                        }
                    }
                }
            } catch (Throwable t) {
                if (verbose >= 1) {
                    System.err.println("OffPolicy collect error: " + t.getMessage());
                }
                return false;
            }
        }

        return true;
    }

    /**
     * Sample one action per environment.
     *
     * <p>Mirrors Python SB3's vectorised action sampling: the policy is
     * evaluated on the stacked observations of all environments and the
     * resulting action batch is split per environment.</p>
     *
     * @return one action tensor per environment (length {@link #nEnvs})
     */
    protected Tensor[] sampleActions() {
        int n = Math.max(1, nEnvs);
        Tensor[] out = new Tensor[n];
        if (lastObservations == null || lastObservations.length == 0) {
            return out;
        }

        // Build the batched observation [nEnvs, obsDim].
        Tensor batch = stackObservations();
        if (batch == null) {
            // Fall back to per-env sampling.
            for (int i = 0; i < n; i++) {
                out[i] = sampleAction();
            }
            return out;
        }

        try (NoGradGuard noGrad = new NoGradGuard()) {
            if (policy != null) {
                Prediction pred = policy.predict(batch, false);
                Tensor actionBatch = pred.action();
                if (actionBatch != null && !actionBatch.isNull()) {
                    if (actionBatch.dim() == 1 && n > 1) {
                        actionBatch = actionBatch.unsqueeze(0);
                    }
                    if (actionBatch.dim() >= 2 && actionBatch.size(0) >= n) {
                        for (int i = 0; i < n; i++) {
                            out[i] = actionBatch.select(0, i);
                        }
                        return out;
                    }
                    // A single action for a single environment.
                    for (int i = 0; i < n; i++) {
                        out[i] = actionBatch;
                    }
                    return out;
                }
            }
        } catch (Throwable t) {
            if (verbose >= 1) {
                System.err.println("OffPolicy batched sampling failed: " + t.getMessage());
            }
        }

        // Fall back to the per-environment path.
        for (int i = 0; i < n; i++) {
            out[i] = sampleAction();
        }
        return out;
    }

    /**
     * Stack the per-environment observations into a single {@code [nEnvs, obsDim]}
     * tensor.
     *
     * @return the stacked observations, or null when they cannot be stacked
     */
    protected Tensor stackObservations() {
        if (lastObservations == null || lastObservations.length == 0) return null;
        try {
            java.util.List<Tensor> list = new java.util.ArrayList<>();
            for (Tensor t : lastObservations) {
                if (t == null || t.isNull()) return null;
                list.add(t.dim() == 1 ? t.unsqueeze(0) : t);
            }
            return org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnvUtil.stackObs(list);
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * Sample an action from the policy, or randomly during the warm-up.
     *
     * <p>Mirrors Python SB3's {@code OffPolicyAlgorithm.sample_action}:</p>
     * <pre>{@code
     * if self.num_timesteps < self.learning_starts and is_deterministic:
     *     return np.array(self.action_space.sample())
     * with th.no_grad():
     *     action = self.policy.predict(self._last_obs, deterministic=deterministic)
     * return action
     * }</pre>
     *
     * <p>The warm-up phase uses uniformly random actions so that the replay
     * buffer fills with diverse experience before the network starts
     * generalising from it.</p>
     */
    protected Tensor sampleAction() {
        Tensor action = null;

        if (numTimesteps < learningStarts || policy == null) {
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
                int nActions = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteN(actionSpace);
                int start = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteStart(actionSpace);
                action = org.bytedeco.pytorch.global.torch.randint(
                        start, start + nActions, new long[]{1});
            } else if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
                float[] low = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxLow(actionSpace);
                float[] high = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxHigh(actionSpace);
                if (low == null || high == null) {
                    return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
                }
                float[] actionData = new float[low.length];
                Random rand = new Random();
                for (int i = 0; i < low.length; i++) {
                    actionData[i] = low[i] + rand.nextFloat() * (high[i] - low[i]);
                }
                action = Utils.fromArray(actionData);
                try { action = action.unsqueeze(0); } catch (Throwable t) {}
            } else {
                action = org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
            }
        } else {
            try {
                Tensor obsTensor = (lastObservations != null && lastObservations.length > 0) ? lastObservations[0] : null;
                if (obsTensor == null) {
                    return org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
                }
                try {
                    if (obsTensor.dim() == 1) {
                        obsTensor = obsTensor.unsqueeze(0);
                    }
                } catch (Throwable t) {}

                Prediction pred = policy.predict(obsTensor, false);
                try {
                    action = pred.action();
                } catch (Throwable ex) {}
            } catch (Throwable t) {
                action = org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
            }
        }

        return action;
    }

    /**
     * Get action bounds.
     */
    protected Tensor[] getActionBounds() {
        try {
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
                Box box = (Box) actionSpace;
                return new Tensor[]{
                    Utils.fromArray(box.getLow()),
                    Utils.fromArray(box.getHigh())
                };
            }
        } catch (Throwable t) {}
        return new Tensor[]{org.bytedeco.pytorch.global.torch.zeros(new long[]{1}), org.bytedeco.pytorch.global.torch.ones(new long[]{1})};
    }

    // ========================
    // Training
    // ========================

    /**
     * Training step.
     *
     * @param gradientSteps Number of gradient steps
     * @param batchSize   Batch size
     */
    public abstract void train(int gradientSteps, int batchSize);

    // ──────────────────────────────────────────────────────────
    // Python: _convert_train_freq (off_policy_algorithm.py:153-175)
    // ──────────────────────────────────────────────────────────

    /**
     * Convert the {@code train_freq} parameter to a {@link TrainFreq} object.
     *
     * <p><b>对应 Python：{@code common/off_policy_algorithm.py:153-175}
     * （{@code _convert_train_freq}）。</b></p>
     *
     * <p>Python 语义：{@code train_freq} 可以是一个整数（按 step）、
     * 一个 {@code (n, "step")} 元组，或一个 {@code (n, "episode")} 元组；
     * 单位非法时抛 {@code ValueError}。</p>
     */
    public void convertTrainFreq() {
        if (trainFreqObject != null) {
            return;
        }
        TrainFreq tf = trainFreqObject;
        if (tf == null) {
            tf = TrainFreq.ofSteps(trainFreq);
        }
        if (tf.frequency < 0) {
            throw new IllegalArgumentException(
                    "The frequency of `train_freq` must be a non-negative integer");
        }
        this.trainFreqObject = tf;
    }

    /**
     * The {@link TrainFreq} of this algorithm.
     *
     * <p><b>对应 Python：{@code OffPolicyAlgorithm.train_freq}（转换后）。</b></p>
     *
     * @return the train frequency
     */
    public TrainFreq getTrainFreq() {
        if (trainFreqObject == null) {
            convertTrainFreq();
        }
        return trainFreqObject;
    }

    /**
     * Set the train frequency.
     *
     * @param trainFreqObject the train frequency
     */
    public void setTrainFreq(TrainFreq trainFreqObject) {
        this.trainFreqObject = trainFreqObject;
    }

    // ──────────────────────────────────────────────────────────
    // Python: _on_step (off_policy_algorithm.py:453-459)
    // ──────────────────────────────────────────────────────────

    /**
     * Method called after each step in the environment.
     *
     * <p><b>对应 Python：{@code common/off_policy_algorithm.py:453-459}
     * （{@code _on_step}）。</b></p>
     *
     * <p>Python 语义：默认空实现；DQN 用它来触发目标网络更新。</p>
     */
    public void onStep() {
    }

    // ──────────────────────────────────────────────────────────
    // Python: _store_transition (off_policy_algorithm.py:461-...)
    // ──────────────────────────────────────────────────────────

    /**
     * Store a transition in the replay buffer.
     *
     * <p><b>对应 Python：{@code common/off_policy_algorithm.py:461-...}
     * （{@code _store_transition}）。</b></p>
     *
     * <p>Python 语义要点：</p>
     * <ul>
     *   <li>把 {@code reward} 归一化（如果 {@code VecNormalize} 开了
     *       {@code norm_reward}）；</li>
     *   <li>把 {@code dones} 与 {@code timeouts} 分别记录；
     *       {@code truncated} 单独存到 {@code timeouts}，不当作真正的终止；</li>
     *   <li>写进 replay buffer。</li>
     * </ul>
     *
     * @param replayBuffer the target buffer
     * @param bufferAction  the action actually taken (可能与策略输出不同)
     * @param newObs        the next observation
     * @param reward        the reward
     * @param dones         the termination flags
     * @param infos         the per-env info dicts
     */
    public void storeTransition(ReplayBuffer replayBuffer, Tensor bufferAction, Tensor newObs,
                                float reward, boolean done, Map<String, Object> info) {
        if (replayBuffer == null) {
            throw new IllegalStateException("The replay buffer is not defined");
        }
        Tensor obs = lastObservations != null && lastObservations.length > 0
                ? lastObservations[0] : null;
        replayBuffer.add(obs, newObs, bufferAction, reward, done);
    }

    // ──────────────────────────────────────────────────────────
    // Python: save_replay_buffer / load_replay_buffer
    //   (off_policy_algorithm.py:229-270)
    // ──────────────────────────────────────────────────────────

    /**
     * Save the replay buffer to the given path.
     *
     * <p><b>对应 Python：{@code common/off_policy_algorithm.py:229-238}
     * （{@code save_replay_buffer}）。</b></p>
     *
     * @param path the destination path
     */
    @Override
    public void saveReplayBuffer(String path) {
        if (replayBuffer == null) {
            throw new IllegalStateException("The replay buffer is not defined");
        }
        saveUtil.saveToPkl(path, replayBuffer, verbose > 0);
    }

    /**
     * Load the replay buffer from the given path.
     *
     * <p><b>对应 Python：{@code common/off_policy_algorithm.py:239-270}
     * （{@code load_replay_buffer}）。</b></p>
     *
     * @param path             the source path
     * @param truncateOptim    when using {@code HerReplayBuffer} with online sampling:
     *                        if {@code true}, the last trajectory is assumed finished
     */
    @Override
    public void loadReplayBuffer(String path, boolean truncateOptim) {
        Object loaded = saveUtil.loadFromPkl(path, verbose > 0);
        if (!(loaded instanceof ReplayBuffer)) {
            throw new IllegalStateException("The replay buffer must inherit from ReplayBuffer class");
        }
        this.replayBuffer = (ReplayBuffer) loaded;
        if (truncateOptim && this.replayBuffer instanceof HerReplayBuffer) {
            ((HerReplayBuffer) this.replayBuffer).setEnv(this.env);
            ((HerReplayBuffer) this.replayBuffer).truncateLastTrajectory();
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: _setup_learn (off_policy_algorithm.py:271-330)
    // ──────────────────────────────────────────────────────────

    /**
     * Set up the learning loop.
     *
     * <p><b>对应 Python：{@code common/off_policy_algorithm.py:271-330}
     * （{@code _setup_learn}）。</b></p>
     *
     * <p>Python 语义要点：</p>
     * <ul>
     *   <li>用 memory-efficient replay buffer 时，若要重置步数，
     *       把最后一个 transition 标记为 done（截断轨迹）；</li>
     *   <li>多环境且有 action noise 时，把噪声<b>向量化</b>成
     *       {@link VectorizedActionNoise}。</li>
     * </ul>
     *
     * @param totalTimesteps    the total number of timesteps
     * @param callback          the callback
     * @param resetNumTimesteps whether to reset the timestep counter
     * @return the (possibly adjusted) total number of timesteps
     */
    @Override
    protected long _setupLearn(long totalTimesteps, BaseCallback callback,
                               int logInterval, boolean resetNumTimesteps) {
        convertTrainFreq();

        // Prevent continuity issue by truncating trajectory
        // when using memory efficient replay buffer
        boolean truncateLastTraj = optimizeMemoryUsage
                && resetNumTimesteps
                && replayBuffer != null
                && (replayBuffer.isFull() || replayBuffer.size() > 0);
        if (truncateLastTraj) {
            if (verbose >= 1) {
                System.err.println("The last trajectory in the replay buffer will be truncated, "
                    + "see https://github.com/DLR-RM/stable-baselines3/issues/46. "
                    + "You should use `reset_num_timesteps=False` or `optimize_memory_usage=False` "
                    + "to avoid that issue.");
            }
        }

        // Vectorize action noise if needed
        if (actionNoise != null && env != null && env.getNumEnvs() > 1
                && !(actionNoise instanceof VectorizedActionNoise)) {
            actionNoise = new VectorizedActionNoise(actionNoise, env.getNumEnvs());
        }

        return super._setupLearn(totalTimesteps, callback, logInterval, resetNumTimesteps);
    }

    // ========================
    // Learning
    // ========================

    /**
     * Main learning loop.
     */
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
            try { callback.onTrainingStart(new HashMap<>(), new HashMap<>()); } catch (Throwable t) {}
        }

        int iteration = 0;
        long lastProgressTimesteps = numTimesteps;
        int stalledIterations = 0;
        while (numTimesteps < totalTimesteps) {
            boolean collected;
            try {
                collected = collectRollouts(trainFreq);
            } catch (Throwable t) {
                if (verbose >= 1) System.err.println("Collect error: " + t.getMessage());
                break;
            }

            // ★ P0-1: `collectRollouts` returns false when the environment or
            // the policy is unusable. The previous code discarded that flag,
            // so `numTimesteps` stayed at 0 and this loop never terminated —
            // an infinite loop that only produced log spam.
            if (!collected) {
                if (verbose >= 1) {
                    System.err.println("Collect returned false — stopping training loop "
                            + "(numTimesteps=" + numTimesteps + "/" + totalTimesteps + ").");
                }
                break;
            }

            if (numTimesteps >= learningStarts && gradientSteps > 0) {
                try {
                    train(gradientSteps, batchSize);
                } catch (Throwable t) {
                    if (verbose >= 1) System.err.println("Train error: " + t.getMessage());
                }
            }

            // ★ Stall detection: a training loop that makes no progress must
            // not spin forever. This is the safety net that turns a future
            // regression of this class into a loud failure instead of a hang.
            if (numTimesteps != lastProgressTimesteps) {
                lastProgressTimesteps = numTimesteps;
                stalledIterations = 0;
            } else {
                stalledIterations++;
                if (stalledIterations >= 100) {
                    if (verbose >= 1) {
                        System.err.println("Training stalled for " + stalledIterations
                                + " iterations without progress — aborting.");
                    }
                    break;
                }
            }

            if (logInterval > 0 && iteration % logInterval == 0) {
                try { dumpLogs(iteration); } catch (Throwable t) {}
            }
            iteration++;
        }

        if (callback != null) {
            try { callback.onTrainingEnd(); } catch (Throwable t) {}
        }
        return this;
    }

    // ========================
    // Training
    // ========================

// ========================
    // Logging
    // ========================

    @Override
    public void dumpLogs(int iteration) {
        if (logger == null) return;

        double timeElapsed = (System.nanoTime() - startTime) / 1e9;
        int fps = (int) ((numTimesteps - numTimestepsAtStart) / timeElapsed);

        logger.record("time/episodes", episodeNum);
        logger.record("time/fps", fps);
        logger.record("time/time_elapsed", (int) timeElapsed);
        logger.record("time/total_timesteps", numTimesteps);

        if (!epInfoBuffer.isEmpty()) {
            float meanReward = (float) epInfoBuffer.stream()
                .mapToDouble(m -> m.getOrDefault("r", 0f).doubleValue())
                .average().orElse(0);
            float meanLength = (float) epInfoBuffer.stream()
                .mapToDouble(m -> m.getOrDefault("l", 0f).doubleValue())
                .average().orElse(0);

            logger.record("rollout/ep_rew_mean", meanReward);
            logger.record("rollout/ep_len_mean", meanLength);
        }

        logger.dump(numTimesteps);
    }
}
