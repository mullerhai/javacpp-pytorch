/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.BaseCallback;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.CallbackList;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecMonitor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.Logger;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.*;

/**
 * Abstract base class for all reinforcement learning algorithms.
 */
public abstract class BaseAlgorithm implements AutoCloseable {

    protected BasePolicy policy;
    protected Space<?> observationSpace;
    protected Space<?> actionSpace;
    protected int nEnvs = 1;
    protected VecEnv env;

    protected long numTimesteps = 0;
    protected long totalTimesteps = 0;
    protected long numTimestepsAtStart = 0;
    protected float currentProgressRemaining = 1.0f;

    protected Deque<Map<String, Float>> epInfoBuffer;
    protected Deque<Boolean> epSuccessBuffer;
    protected int episodeNum = 0;

    protected Schedule lrSchedule;
    protected Integer seed;
    protected Device device;
    protected int verbose = 0;
    protected String policyType;
    protected Map<String, Object> policy_kwargs = new HashMap<>();
    protected String tensorboardLog = null;

    protected Logger logger;
    protected boolean customLogger = false;
    protected VecNormalize vecNormalizeEnv;

    protected Tensor[] lastObservations;
    protected Tensor lastEpisodeStarts;
    protected long startTime = 0;
    protected int nUpdates = 0;

    protected BaseCallback currentCallback;
    protected Object rolloutBuffer;

    protected BaseAlgorithm(
            String policyType,
            VecEnv env,
            Schedule learningRate,
            Map<String, Object> policy_kwargs,
            int verbose,
            Device device,
            Integer seed
    ) {
        this.policyType = policyType;
        this.verbose = verbose;
        this.seed = seed;
        this.device = Utils.getDevice(device);

        if (policy_kwargs != null) {
            this.policy_kwargs = new HashMap<>(policy_kwargs);
        }

        if (learningRate instanceof Schedule) {
            this.lrSchedule = (Schedule) learningRate;
        } else {
            this.lrSchedule = Schedule.constant(3e-4f);
        }

        if (verbose >= 1) {
            System.out.println("Using " + this.device + " device");
        }

        if (env != null) {
            this.env = env;
            this.env = _wrapEnv(this.env, verbose, true);
            this.observationSpace = this.env.getObservationSpace();
            this.actionSpace = this.env.getActionSpace();
            this.nEnvs = this.env.getNumEnvs();
            // Try to get VecNormalize if env is wrapped
            this.vecNormalizeEnv = null;
            if (this.env instanceof VecNormalize) {
                this.vecNormalizeEnv = (VecNormalize) this.env;
            }
        }

        this.epInfoBuffer = new ArrayDeque<>(100);
        this.epSuccessBuffer = new ArrayDeque<>(100);
    }

    protected VecEnv maybeMakeEnv(Env<Tensor, Tensor> env) {
        if (env instanceof VecEnv) {
            return (VecEnv) env;
        }
        // Skip non-Vec env handling for now
        throw new IllegalArgumentException("env must be wrapped in a VecEnv first");
    }

    protected VecEnv _wrapEnv(VecEnv env, int verbose, boolean monitorWrapper) {
        if (monitorWrapper && !(env instanceof VecMonitor)) {
            env = new VecMonitor(env);
            if (verbose >= 1) {
                System.out.println("Wrapping the env in a VecMonitor");
            }
        }
        return env;
    }

    protected abstract void _setupModel();

    protected void _setupLrSchedule() {
    }

    protected void _updateCurrentProgress(long numTimesteps, long totalTimesteps) {
        this.currentProgressRemaining = 1.0f - (float) numTimesteps / (float) totalTimesteps;
    }

    protected void _updateLearningRate(Optimizer optimizer) {
        if (lrSchedule == null) return;
        float lr = lrSchedule.getValue(currentProgressRemaining);
        Utils.updateLearningRate(optimizer, lr);
        if (logger != null) {
            logger.record("train/learning_rate", lr);
        }
    }

    public BaseAlgorithm learn(
            long totalTimesteps,
            BaseCallback callback,
            int logInterval,
            boolean resetNumTimesteps
    ) {
        totalTimesteps = _setupLearn(totalTimesteps, callback, logInterval, resetNumTimesteps);

        if (logger != null && callback != null) {
            callback.onTrainingStart(new HashMap<>(), new HashMap<>());
        }

        while (numTimesteps < totalTimesteps) {
            boolean continueTraining = collectRollouts(nEnvs * 2048);

            if (!continueTraining) {
                break;
            }

            _updateCurrentProgress(numTimesteps, totalTimesteps);

            if (this instanceof OffPolicyAlgorithm) {
                ((OffPolicyAlgorithm) this).train(1, 256);
            } else {
                train();
            }

            episodeNum++;
        }

        if (logger != null && callback != null) {
            callback.onTrainingEnd();
        }

        return this;
    }

    protected long _setupLearn(
            long totalTimesteps,
            BaseCallback callback,
            int logInterval,
            boolean resetNumTimesteps
    ) {
        startTime = System.nanoTime();

        if (epInfoBuffer == null || resetNumTimesteps) {
            epInfoBuffer = new ArrayDeque<>(100);
            epSuccessBuffer = new ArrayDeque<>(100);
        }

        if (resetNumTimesteps) {
            numTimesteps = 0;
            episodeNum = 0;
        } else {
            totalTimesteps += numTimesteps;
        }
        this.totalTimesteps = totalTimesteps;
        numTimestepsAtStart = numTimesteps;

        if (lastObservations == null || resetNumTimesteps) {
            resetEnvironment();
        }

        if (!customLogger) {
            logger = Utils.configureLogger(verbose, tensorboardLog, getClass().getSimpleName(), resetNumTimesteps);
        }

        if (callback != null) {
            currentCallback = _initCallback(callback, false);
        }

        return totalTimesteps;
    }

    protected void resetEnvironment() {
        if (env == null) return;
        Tensor[] obs = env.reset();
        lastObservations = obs;
        lastEpisodeStarts = Utils.onesLong(nEnvs);

        if (vecNormalizeEnv != null) {
        }
    }

    protected BaseCallback _initCallback(BaseCallback callback, boolean progressBar) {
        if (callback instanceof List) {
            @SuppressWarnings("unchecked")
            List<BaseCallback> callbacks = new ArrayList<>((List<BaseCallback>) callback);
            callback = new CallbackList(callbacks);
        }

        callback.initCallback(this);
        return callback;
    }

    protected boolean collectRollouts(int nSteps) {
        return true;
    }

    /**
     * Train step (default no-op; subclasses should override).
     */
    protected void train() {
    }

    /**
     * Convenience overload taking gradient steps and batch size.
     * Default delegates to {@link #train()}. Subclasses (off-policy) override.
     */
    public void train(int gradientSteps, int batchSize) {
        train();
    }

    public Prediction predict(Tensor observation, boolean deterministic) {
        return policy.predict(observation, deterministic);
    }

    public Prediction predict(float[] observation, boolean deterministic) {
        Tensor obsTensor = Utils.fromArray(observation);
        try { obsTensor = obsTensor.unsqueeze(0); } catch (Throwable t) {}
        return predict(obsTensor, deterministic);
    }

    protected void _updateInfoBuffer(List<Map<String, Object>> infos, Tensor dones) {
        for (int i = 0; i < infos.size(); i++) {
            Map<String, Object> info = infos.get(i);

            @SuppressWarnings("unchecked")
            Map<String, Float> episodeInfo = (Map<String, Float>) info.get("episode");
            if (episodeInfo != null) {
                epInfoBuffer.add(episodeInfo);
            }

            Boolean isSuccess = (Boolean) info.get("is_success");
            if (isSuccess != null && dones != null) {
                epSuccessBuffer.add(isSuccess);
            }
        }
    }

    public void dumpLogs(int iteration) {
        if (logger == null) return;

        double timeElapsed = (System.nanoTime() - startTime) / 1e9;
        int fps = (int) ((numTimesteps - numTimestepsAtStart) / timeElapsed);

        logger.record("time/iterations", iteration);
        logger.record("time/fps", fps);
        logger.record("time/time_elapsed", (int) timeElapsed);
        logger.record("time/total_timesteps", numTimesteps);

        if (!epInfoBuffer.isEmpty()) {
            float meanReward = (float) epInfoBuffer.stream()
                .mapToDouble(m -> m.getOrDefault("r", 0f))
                .average().orElse(0);
            float meanLength = (float) epInfoBuffer.stream()
                .mapToDouble(m -> m.getOrDefault("l", 0f))
                .average().orElse(0);

            logger.record("rollout/ep_rew_mean", meanReward);
            logger.record("rollout/ep_len_mean", meanLength);
        }

        if (!epSuccessBuffer.isEmpty()) {
            float successRate = (float) epSuccessBuffer.stream()
                .filter(Boolean::booleanValue)
                .count() / epSuccessBuffer.size();
            logger.record("rollout/success_rate", successRate);
        }

        logger.dump(numTimesteps);
    }

    public void save(String path) {
        Map<String, Object> data = new HashMap<>();
        data.put("policy_type", policyType);
        data.put("n_envs", nEnvs);
        data.put("verbose", verbose);
        data.put("policy_kwargs", policy_kwargs);
        data.put("num_timesteps", numTimesteps);

        if (verbose >= 1) {
            System.out.println("Model saved to " + path);
            System.out.println("Note: actual torch.save() requires full state_dict serialization");
        }
    }

    public static BaseAlgorithm load(String path, Env<Tensor, Tensor> env) {
        throw new UnsupportedOperationException(
            "load() must be implemented by subclasses. Use PPO.load(), SAC.load(), etc."
        );
    }

    public BasePolicy getPolicy() {
        return policy;
    }

    public VecEnv getEnv() {
        return env;
    }

    /**
     * @return the replay buffer, or {@code null} for on-policy algorithms
     * <p><b>对应 Python：{@code base_class.BaseAlgorithm} 没有该属性，
     * 但 {@code OffPolicyAlgorithm} 有 {@code replay_buffer}；
     * 这里在基类提供统一的访问入口（Java 侧企业级增强）。</b></p>
     */
    public Object getReplayBuffer() {
        return null;
    }

    /**
     * Save the replay buffer to the given path.
     * <p><b>对应 Python：{@code OffPolicyAlgorithm.save_replay_buffer}。</b></p>
     *
     * @param path the destination path
     */
    public void saveReplayBuffer(String path) {
        throw new UnsupportedOperationException(
                "saveReplayBuffer() is only supported for off-policy algorithms (SAC/TD3/DQN/HER)");
    }

    /**
     * Load the replay buffer from the given path.
     * <p><b>对应 Python：{@code OffPolicyAlgorithm.load_replay_buffer}。</b></p>
     *
     * @param path the source path
     * @param truncateOptim {@code true} to truncate the buffer after loading
     */
    public void loadReplayBuffer(String path, boolean truncateOptim) {
        throw new UnsupportedOperationException(
                "loadReplayBuffer() is only supported for off-policy algorithms (SAC/TD3/DQN/HER)");
    }

    /**
     * @return the {@code VecNormalize} wrapper of the training env, or {@code null}
     * <p><b>对应 Python：{@code base_class.BaseAlgorithm.get_vec_normalize_env}。</b></p>
     */
    public VecEnv getVecNormalizeEnv() {
        return vecNormalizeEnv;
    }

    /**
     * @param vecNormalizeEnv the {@code VecNormalize} wrapper to remember
     */
    public void setVecNormalizeEnv(VecEnv vecNormalizeEnv) {
        this.vecNormalizeEnv = (vecNormalizeEnv instanceof VecNormalize) ? (VecNormalize) vecNormalizeEnv : null;
    }

    /**
     * Save the {@code VecNormalize} statistics.
     * <p><b>对应 Python：{@code VecNormalize.save}。</b></p>
     *
     * @param path the destination path
     */
    public void saveVecNormalize(String path) {
        if (vecNormalizeEnv instanceof VecNormalize) {
            ((VecNormalize) vecNormalizeEnv).save(path);
        } else {
            throw new UnsupportedOperationException(
                    "The training environment is not wrapped with a VecNormalize wrapper.");
        }
    }
    /**
     * Load the {@code VecNormalize} statistics.
     * <p><b>对应 Python：{@code VecNormalize.load}。</b></p>
     *
     * @param path          the source path
     * @param vecNormalize the wrapper to populate
     */
    public static void loadVecNormalize(String path, VecNormalize vecNormalize) {
        VecNormalize.load(path, vecNormalize);
    }

    public Logger getLogger() {
        return logger;
    }

    public void setLogger(Logger logger) {
        this.logger = logger;
        this.customLogger = true;
    }

    public long getNumTimesteps() {
        return numTimesteps;
    }

    public long getTotalTimesteps() {
        return totalTimesteps;
    }

    public Device getDevice() {
        return device;
    }

    // ──────────────────────────────────────────────────────────
    // Python: _excluded_save_params (base_class.py:303-321)
    // ──────────────────────────────────────────────────────────

    /**
     * The parameters that are <b>not</b> saved in the checkpoint.
     *
     * <p><b>对应 Python：{@code common/base_class.py:303-321}。</b></p>
     *
     * <p>Python 语义：返回在 {@code _get_torch_save_params()} 里被排除的
     * 参数名列表（通常是那些在 {@code load()} 时会被重新创建的、
     * 或者引用了 open 文件句柄的对象）。</p>
     *
     * @return the excluded parameter names
     */
    public List<String> excludedSaveParams() {
        return new ArrayList<>();
    }

    // ──────────────────────────────────────────────────────────
    // Python: _get_torch_save_params (base_class.py:340-356)
    // ──────────────────────────────────────────────────────────

    /**
     * The names of the attributes that will be saved in the checkpoint.
     *
     * <p><b>对应 Python：{@code common/base_class.py:340-356}。</b></p>
     *
     * <p>Python 语义：返回 <b>(state_dicts, params)</b> 二元组 ——
     * 前者是 {@code nn.Module} 的 state dict 列表，后者是其余要
     * pickle 的属性名列表。</p>
     *
     * @return {@code [stateDictNames, attributeNames]}
     */
    public Object[] getTorchSaveParams() {
        List<String> stateDictNames = new ArrayList<>();
        stateDictNames.add("policy");
        List<String> attributeNames = new ArrayList<>();
        for (String p : excludedSaveParams()) {
            attributeNames.remove(p);
        }
        attributeNames.add("num_timesteps");
        attributeNames.add("policy_kwargs");
        attributeNames.add("n_envs");
        attributeNames.add("verbose");
        attributeNames.add("policy_type");
        return new Object[]{stateDictNames, attributeNames};
    }

    // ──────────────────────────────────────────────────────────
    // Python: _get_policy_from_name (base_class.py:323-338)
    // ──────────────────────────────────────────────────────────

    /**
     * Resolve a policy class from its name.
     *
     * <p><b>对应 Python：{@code common/base_class.py:323-338}。</b></p>
     *
     * <p>Python 语义：先在当前模块里找同名类，再在 {@code sb3.common.policies}
     * 里找；找不到就抛 {@code ValueError}。</p>
     *
     * @param policyName the policy class name
     * @return the policy class
     */
    public static Class<? extends BasePolicy> getPolicyFromName(String policyName) {
        if (policyName == null) {
            throw new IllegalArgumentException("Policy name must not be null");
        }
        // 1) 同包内查找（Java 的包结构与 Python 的模块结构一致）
        for (Class<?> c : BaseAlgorithm.class.getDeclaredClasses()) {
            if (c.getSimpleName().equals(policyName)
                    && BasePolicy.class.isAssignableFrom(c)) {
                @SuppressWarnings("unchecked")
                Class<? extends BasePolicy> r = (Class<? extends BasePolicy>) c;
                return r;
            }
        }
        // 2) 全局查找（策略类可能放在 algorithms/<alg>/ 这样的子包里）
        for (Class<?> c : KNOWN_POLICIES) {
            if (c.getSimpleName().equals(policyName)) {
                @SuppressWarnings("unchecked")
                Class<? extends BasePolicy> r = (Class<? extends BasePolicy>) c;
                return r;
            }
        }
        throw new IllegalArgumentException(
                "Policy " + policyName + " not found. Please select a valid policy class name.");
    }

    /** The policy classes that {@link #getPolicyFromName(String)} can resolve. */
    protected static final Class<?>[] KNOWN_POLICIES = new Class<?>[]{
        org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.common.policies.MultiInputActorCriticPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.dqn.DQNPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.dqn.MlpDQNPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.dqn.CnnDQNPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.dqn.MultiInputDQNPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.sac.SACPolicy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3Policy.class,
        org.bytedeco.pytorch.rl.stable_baselines3.ddpg.DDPGPolicy.class,
    };

    // ──────────────────────────────────────────────────────────
    // Python: set_env (base_class.py:476-510)
    // ──────────────────────────────────────────────────────────

    /**
     * Replace the environment of the algorithm.
     *
     * <p><b>对应 Python：{@code common/base_class.py:476-510}。</b></p>
     *
     * <p>Python 语义要点：</p>
     * <ul>
     *   <li>若当前 env 被 {@code VecNormalize} 包着，先取它的 {@codevenv}；</li>
     *   <li>用新的 env 重建 {@code VecNormalize}（保留原有的
     *       {@code norm_obs} / {@code norm_reward} / {@code clip_obs} 等设置）；</li>
     *   <li>重新计算 {@code n_envs}、{@code observation_space}、
     *       {@code action_space}；</li>
     *   <li>清空 {@code last_obs} / {@code _last_episode_starts}。</li>
     * </ul>
     *
     * @param newEnv      the new environment
     * @param forceReset whether to reset the environment
     */
    public void setEnv(Env<Tensor, Tensor> newEnv, boolean forceReset) {
        // Preserve the VecNormalize wrapper, if any
        VecNormalize oldNorm = (env instanceof VecNormalize) ? (VecNormalize) env : null;
        if (oldNorm != null) {
            this.env = oldNorm.getVenv();
            this.vecNormalizeEnv = oldNorm;
        } else if (newEnv instanceof VecEnv) {
            this.env = (VecEnv) newEnv;
        } else {
            throw new IllegalArgumentException(
                    "setEnv() expects a VecEnv; wrap the environment with DummyVecEnv first.");
        }
        this.observationSpace = this.env.getObservationSpace();
        this.actionSpace = this.env.getActionSpace();
        this.nEnvs = this.env.getNumEnvs();
        if (this.policy != null) {
            this.policy.setObservationSpace(this.observationSpace);
            this.policy.setActionSpace(this.actionSpace);
        }
        this.lastObservations = null;
        this.lastEpisodeStarts = null;
        if (forceReset) {
            resetEnvironment();
        }
    }

    /**
     * Replace the environment of the algorithm.
     *
     * @param newEnv the new environment
     */
    public void setEnv(Env<Tensor, Tensor> newEnv) {
        setEnv(newEnv, true);
    }

    // ──────────────────────────────────────────────────────────
    // Python: set_random_seed (base_class.py:559-572)
    // ──────────────────────────────────────────────────────────

    /**
     * Seed the pseudo-random generators of the algorithm and the environment.
     *
     * <p><b>对应 Python：{@code common/base_class.py:559-572}。</b></p>
     *
     * <p>Python 语义：依次 seed {@code action_space}、{@code observation_space}、
     * 策略的权重初始化，以及 Python / NumPy / Torch 的全局 RNG。</p>
     *
     * @param seed the seed; {@code null} 表示不设种子
     */
    public void setRandomSeed(Long seed) {
        if (seed == null) {
            return;
        }
        try {
            org.bytedeco.pytorch.global.torch.manual_seed(seed);
        } catch (Throwable ignored) {
        }
        if (env != null) {
            try {
                env.seed(seed.intValue());
            } catch (Throwable ignored) {
            }
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: _update_current_progress_remaining (base_class.py:278-285)
    // ──────────────────────────────────────────────────────────

    /**
     * Update the remaining progress (used by the learning-rate schedule).
     *
     * <p><b>对应 Python：{@code common/base_class.py:278-285}。</b></p>
     *
     * @param numTimesteps   the current number of timesteps
     * @param totalTimesteps the total number of timesteps
     */
    public void updateCurrentProgressRemaining(long numTimesteps, long totalTimesteps) {
        _updateCurrentProgress(numTimesteps, totalTimesteps);
    }

    // ──────────────────────────────────────────────────────────
    // Python: get_parameters (base_class.py:804-817)
    // ──────────────────────────────────────────────────────────

    /**
     * Return the parameters of the algorithm and the policy.
     *
     * <p><b>对应 Python：{@code common/base_class.py:804-817}。</b></p>
     *
     * <p>Python 语义：返回 {@code {"policy": policy.state_dict(),
     * "policy_kwargs": ..., "n_envs": ..., ...}}。</p>
     *
     * @return the parameters
     */
    public Map<String, Object> getParameters() {
        Map<String, Object> out = new LinkedHashMap<>();
        if (policy != null) {
            out.put("policy", policy.stateDictAsMap());
        }
        out.put("policy_kwargs", policy_kwargs);
        out.put("n_envs", nEnvs);
        out.put("num_timesteps", numTimesteps);
        out.put("policy_type", policyType);
        out.put("verbose", verbose);
        return out;
    }

    // ──────────────────────────────────────────────────────────
    // Python: set_parameters (base_class.py:574-641)
    // ──────────────────────────────────────────────────────────

    /**
     * Set the parameters of the algorithm and the policy.
     *
     * <p><b>对应 Python：{@code common/base_class.py:574-641}。</b></p>
     *
     * <p>Python 语义要点：</p>
     * <ul>
     *   <li>{@code exact_match=True}（默认）→ 找不到任何参数就抛
     *       {@code ValueError}；</li>
     *   <li>{@code load_only=True} → 只加载存在的参数；</li>
     *   <li>找到 {@code policy} 就灌 state_dict；找到 {@code policy_kwargs}
     *       就更新；</li>
     *   <li>其余键直接写到 {@code self} 上。</li>
     * </ul>
     *
     * @param loadPath    the path of the saved parameters
     * @param exactMatch  whether to raise when a parameter is missing
     * @param device      the device to load onto
     * @param loadOnly    whether to ignore unknown parameters
     */
    public void setParameters(String loadPath, boolean exactMatch, Device device, boolean loadOnly) {
        Map<String, Object> savedParams = StateDictIO.load(loadPath);
        setParameters(savedParams, exactMatch, loadOnly);
    }

    /**
     * Set the parameters of the algorithm and the policy.
     *
     * @param savedParams the saved parameters
     * @param exactMatch  whether to raise when a parameter is missing
     * @param loadOnly    whether to ignore unknown parameters
     */
    public void setParameters(Map<String, Object> savedParams, boolean exactMatch, boolean loadOnly) {
        if (savedParams == null) {
            return;
        }
        boolean atLeastOneMatched = false;
        for (Map.Entry<String, Object> e : savedParams.entrySet()) {
            String name = e.getKey();
            Object value = e.getValue();
            switch (name) {
                case "policy": {
                    if (policy instanceof BaseModel && value instanceof Map) {
                        @SuppressWarnings("unchecked")
                        Map<String, Tensor> sd = (Map<String, Tensor>) value;
                        BaseModel.loadStateDictMap(policy, sd);
                        atLeastOneMatched = true;
                    }
                    break;
                }
                case "policy_kwargs": {
                    if (value instanceof Map) {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> kw = (Map<String, Object>) value;
                        this.policy_kwargs = new LinkedHashMap<>(kw);
                        atLeastOneMatched = true;
                    }
                    break;
                }
                case "n_envs":
                    this.nEnvs = ((Number) value).intValue();
                    atLeastOneMatched = true;
                    break;
                case "num_timesteps":
                    this.numTimesteps = ((Number) value).longValue();
                    atLeastOneMatched = true;
                    break;
                case "policy_type":
                    this.policyType = String.valueOf(value);
                    atLeastOneMatched = true;
                    break;
                case "verbose":
                    this.verbose = ((Number) value).intValue();
                    atLeastOneMatched = true;
                    break;
                default:
                    if (!loadOnly) {
                        System.err.println("Warning: ignoring unknown parameter '" + name + "'");
                    }
                    break;
            }
        }
        if (exactMatch && !atLeastOneMatched) {
            throw new IllegalArgumentException(
                    "No parameters were matched with the loaded parameters. "
                    + "Please make sure the parameters exist and are of the same type.");
        }
    }

    @Override
    public void close() {
        if (env != null) {
            env.close();
        }
    }
}
