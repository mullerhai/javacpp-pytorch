/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.stable_baselines3.her;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.DictReplayBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.DictReplayBufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Hindsight Experience Replay (HER) replay buffer.
 *
 * <p>
 * Paper: <a href="https://arxiv.org/abs/1707.01495">Andrychowicz et al., 2017</a>.
 * </p>
 *
 * <p>
 * HER samples additional "virtual" transitions by re-labelling the desired goal with a goal
 * that was actually achieved later in the same episode (or a related strategy). When the
 * reward is recomputed using the environment's {@code compute_reward(achieved_goal, desired_goal, info)}
 * method, the agent can learn from outcomes it actually saw, even when the original goal was
 * not reached.
 * </p>
 *
 * <h2>Goal Selection Strategies</h2>
 *
 * <ul>
 *   <li>{@link GoalSelectionStrategy#FUTURE} (default): sample a goal achieved after the current step, in the same episode (inclusive).</li>
 *   <li>{@link GoalSelectionStrategy#FINAL}: sample the goal achieved at the end of the episode.</li>
 *   <li>{@link GoalSelectionStrategy#EPISODE}: sample any goal achieved in the episode.</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv env = aBitFlippingEnvLikeGoalConditionedEnvironmentWrappedInDummyVecEnv;
 * HerReplayBuffer buffer = new HerReplayBuffer(
 *     1_000_000,
 *     (Dict) env.getObservationSpace(),
 *     env.getActionSpace(),
 *     env,
 *     new Device("cpu"),
 *     1,
 *     false,
 *     true,
 *     4,
 *     "future",
 *     false
 * );
 *
 * // ... collect rollouts, then train:
 * DictReplayBufferSamples batch = buffer.sample(256);
 * }</pre>
 *
 * <h2>Goal-Conditioned Environment Contract</h2>
 *
 * <p>
 * The associated environment must implement a {@code compute_reward(achieved_goal, desired_goal, info)}
 * method (vectorised over the batch dimension), and the observation space must be a
 * {@link Dict} containing at least the keys {@code observation}, {@code achieved_goal} and
 * {@code desired_goal}.
 * </p>
 */
public class HerReplayBuffer extends DictReplayBuffer {

    /** Goal selection strategy. */
    protected GoalSelectionStrategy goalSelectionStrategy;

    /** Number of virtual transitions to create per real transition. */
    protected int nSampledGoal;

    /** her_ratio = 1 - 1/(n_sampled_goal + 1) — proportion of virtual transitions in a batch. */
    protected float herRatio;

    /** Reference to the env, used to recompute rewards for virtual transitions. */
    protected VecEnv env;

    /** Whether to keep an info-dict copy per transition (slower but required if env.compute_reward needs info). */
    protected boolean copyInfoDict;

    /** Episode start index per (pos, env) — index of the step where the current episode started. */
    protected long[][] epStart;

    /** Episode length per (pos, env) — length of the episode the transition belongs to. */
    protected long[][] epLength;

    /** Current episode start index per env. */
    protected long[] currentEpStart;

    /** Stored infos per (pos, env). Empty unless {@code copyInfoDict=true}. */
    protected Map<String, Object>[][] infos;

    /** Whether to handle timeouts as non-terminal. */
    protected boolean handleTimeoutTermination;

    /** Per-thread RNG used for goal sampling. */
    private final Random random = new Random();

    /**
     * Create a HER replay buffer.
     *
     * @param bufferSize                Max number of transitions to store.
     * @param observationSpace          The dict observation space (must contain
     *                                  {@code observation}, {@code achieved_goal}, {@code desired_goal}).
     * @param actionSpace               The action space.
     * @param env                       The training vectorized env. Used to recompute rewards for virtual transitions.
     * @param device                    Torch device (e.g. {@code new Device("cpu")}).
     * @param nEnvs                     Number of parallel environments.
     * @param optimizeMemoryUsage       Enable a memory-efficient variant. Currently not supported for HER (must be false).
     * @param handleTimeoutTermination  Treat timeouts as non-terminal (infinite-horizon).
     * @param nSampledGoal              Number of virtual transitions to create per real transition.
     * @param goalSelectionStrategy     Goal selection strategy. Either a string ("future"/"final"/"episode") or a {@link GoalSelectionStrategy} value.
     * @param copyInfoDict              Whether to copy info dictionaries (slower; required if {@code compute_reward} uses info).
     */
    public HerReplayBuffer(
            int bufferSize,
            Dict observationSpace,
            Space<?> actionSpace,
            VecEnv env,
            Device device,
            int nEnvs,
            boolean optimizeMemoryUsage,
            boolean handleTimeoutTermination,
            int nSampledGoal,
            Object goalSelectionStrategy,
            boolean copyInfoDict
    ) {
        super(bufferSize, observationSpace, actionSpace, device, nEnvs, optimizeMemoryUsage);

        this.env = env;
        this.copyInfoDict = copyInfoDict;
        this.nSampledGoal = nSampledGoal;
        this.herRatio = 1.0f - 1.0f / (nSampledGoal + 1);
        this.handleTimeoutTermination = handleTimeoutTermination;

        // Resolve strategy
        if (goalSelectionStrategy instanceof GoalSelectionStrategy) {
            this.goalSelectionStrategy = (GoalSelectionStrategy) goalSelectionStrategy;
        } else if (goalSelectionStrategy instanceof String) {
            this.goalSelectionStrategy = GoalSelectionStrategy.fromKey((String) goalSelectionStrategy);
        } else {
            throw new IllegalArgumentException(
                "goalSelectionStrategy must be a GoalSelectionStrategy or a String key");
        }

        if (optimizeMemoryUsage) {
            throw new UnsupportedOperationException(
                "HER does not currently support optimize_memory_usage=True (see sb3 issue #243).");
        }

        // Allocate per-position / per-env bookkeeping
        this.epStart = new long[bufferSize][nEnvs];
        this.epLength = new long[bufferSize][nEnvs];
        this.currentEpStart = new long[nEnvs];
        for (int i = 0; i < nEnvs; i++) currentEpStart[i] = 0L;

        if (copyInfoDict) {
            this.infos = allocateInfos(bufferSize, nEnvs);
        } else {
            this.infos = null;
        }
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object>[][] allocateInfos(int bufferSize, int nEnvs) {
        Map<String, Object>[][] result = (Map<String, Object>[][]) new Map[bufferSize][nEnvs];
        for (int i = 0; i < bufferSize; i++) {
            for (int j = 0; j < nEnvs; j++) {
                result[i][j] = new HashMap<>();
            }
        }
        return result;
    }

    /**
     * Re-attach a {@link VecEnv} after deserialisation.
     *
     * <p>Pickled state does not include the env reference; the user must call this before sampling.</p>
     *
     * @param env the new training VecEnv.
     */
    public void setEnv(VecEnv env) {
        if (this.env != null) {
            throw new IllegalStateException(
                "Trying to set env of an already-initialised HerReplayBuffer");
        }
        this.env = env;
    }

    /**
     * Excludes {@code env} from pickling state (mirrors Python's {@code __getstate__}).
     */
    public Map<String, Object> getPicklableState() {
        Map<String, Object> state = new HashMap<>();
        // Copy the buffer's numeric state. Note: this is a simplified snapshot;
        // for full persistence use the SaveLoad utility.
        state.put("bufferSize", bufferSize);
        state.put("nEnvs", nEnvs);
        state.put("pos", pos);
        state.put("full", full);
        state.put("goalSelectionStrategy", goalSelectionStrategy.name());
        state.put("nSampledGoal", nSampledGoal);
        state.put("herRatio", herRatio);
        state.put("copyInfoDict", copyInfoDict);
        state.put("handleTimeoutTermination", handleTimeoutTermination);
        return state;
    }

    /**
     * Get the picklable state of the buffer.
     *
     * <p><b>对应 Python：{@code HerReplayBuffer.__getstate__}
     * （{@code stable_baselines3/her/her_replay_buffer.py:101-110}）。</b></p>
     *
     * <p>Python 语义：复制 {@code __dict__} 并<b>删除</b> {@code env}
     * —— 因为一般的 Env 不可 pickle。</p>
     *
     * @return the state (without the {@code env})
     */
    public Map<String, Object> getState() {
        Map<String, Object> state = getPicklableState();
        // Python: del state["env"]
        state.remove("env");
        return state;
    }

    /**
     * Restore a previously-saved state.
     *
     * <p><b>对应 Python：{@code HerReplayBuffer.__setstate__}
     * （{@code stable_baselines3/her/her_replay_buffer.py:112-122}）。</b></p>
     *
     * <p>Python 语义：更新 {@code __dict__}，断言 state 里没有 {@code env}，
     * 然后把 {@code env} 置为 {@code None} ——
     * <b>用户必须随后调用 {@link #setEnv(VecEnv)}</b>。</p>
     *
     * @param state the state produced by {@link #getState()}
     */
    @SuppressWarnings("unchecked")
    public void setState(Map<String, Object> state) {
        if (state == null) return;
        if (state.containsKey("bufferSize")) {
            this.bufferSize = ((Number) state.get("bufferSize")).intValue();
        }
        if (state.containsKey("nEnvs")) {
            this.nEnvs = ((Number) state.get("nEnvs")).intValue();
        }
        if (state.containsKey("pos")) {
            this.pos = ((Number) state.get("pos")).intValue();
        }
        if (state.containsKey("full")) {
            this.full = (Boolean) state.get("full");
        }
        if (state.containsKey("goalSelectionStrategy")) {
            this.goalSelectionStrategy =
                    GoalSelectionStrategy.valueOf((String) state.get("goalSelectionStrategy"));
        }
        if (state.containsKey("nSampledGoal")) {
            this.nSampledGoal = ((Number) state.get("nSampledGoal")).intValue();
        }
        if (state.containsKey("herRatio")) {
            this.herRatio = ((Number) state.get("herRatio")).floatValue();
        }
        if (state.containsKey("copyInfoDict")) {
            this.copyInfoDict = (Boolean) state.get("copyInfoDict");
        }
        if (state.containsKey("handleTimeoutTermination")) {
            this.handleTimeoutTermination = (Boolean) state.get("handleTimeoutTermination");
        }
        // Python: assert "env" not in state; self.env = None
        this.env = null;
    }

    @Override
    public void add(Object... args) {
        // For HER we expect (obs_dict, next_obs_dict, action, reward, done, infos)
        if (args.length < 6) {
            // Allow calls without infos - default to empty list
            Object[] extended = new Object[6];
            System.arraycopy(args, 0, extended, 0, args.length);
            extended[5] = new ArrayList<Map<String, Object>>();
            args = extended;
        }

        @SuppressWarnings("unchecked")
        Map<String, Tensor> obsDict = (Map<String, Tensor>) args[0];
        @SuppressWarnings("unchecked")
        Map<String, Tensor> nextObsDict = (Map<String, Tensor>) args[1];
        Tensor action = (Tensor) args[2];
        float reward = ((Number) args[3]).floatValue();
        boolean done = (Boolean) args[4];
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> infosList = (List<Map<String, Object>>) args[5];

        // If we are about to overwrite an unfinished episode, mark that episode's
        // transitions as invalid (epLength=0).
        for (int envIdx = 0; envIdx < nEnvs; envIdx++) {
            int lenAtPos = (int) epLength[pos][envIdx];
            if (lenAtPos > 0) {
                int startAtPos = (int) epStart[pos][envIdx];
                int epEnd = startAtPos + lenAtPos;
                for (int k = startAtPos; k < epEnd; k++) {
                    int idx = k % bufferSize;
                    epLength[idx][envIdx] = 0;
                }
            }
        }

        // Record the episode-start for the transition we are about to write
        for (int envIdx = 0; envIdx < nEnvs; envIdx++) {
            epStart[pos][envIdx] = currentEpStart[envIdx];
        }

        // Optionally keep the info dict
        if (copyInfoDict && infos != null && infosList != null) {
            for (int envIdx = 0; envIdx < nEnvs && envIdx < infosList.size(); envIdx++) {
                infos[pos][envIdx] = new HashMap<>(infosList.get(envIdx));
            }
        }

        // Delegate the actual storage to DictReplayBuffer
        super.add(obsDict, nextObsDict, action, reward, done);

        // Update episode length bookkeeping
        for (int envIdx = 0; envIdx < nEnvs; envIdx++) {
            if (done) {
                computeEpisodeLength(envIdx);
            }
        }
    }

    /**
     * Compute and store the episode length for the env with index {@code envIdx}.
     */
    protected void computeEpisodeLength(int envIdx) {
        int episodeStart = (int) currentEpStart[envIdx];
        int episodeEnd = pos;
        if (episodeEnd < episodeStart) {
            episodeEnd += bufferSize;
        }
        int len = episodeEnd - episodeStart;
        for (int k = episodeStart; k < episodeEnd; k++) {
            int idx = k % bufferSize;
            epLength[idx][envIdx] = len;
        }
        currentEpStart[envIdx] = pos;
    }

    /**
     * Sample a mini-batch of (real + virtual) transitions.
     *
     * @param batchSize Number of transitions to return.
     * @return Combined samples. By default {@code (her_ratio)} of them are virtual.
     */
    @Override
    public DictReplayBufferSamples sample(int batchSize) {
        // Build the list of valid (pos, env) pairs
        int[] validIdx = new int[bufferSize * nEnvs];
        int[] validEnv = new int[bufferSize * nEnvs];
        int totalValid = 0;
        for (int i = 0; i < bufferSize; i++) {
            for (int j = 0; j < nEnvs; j++) {
                if (epLength[i][j] > 0) {
                    validIdx[totalValid] = i;
                    validEnv[totalValid] = j;
                    totalValid++;
                }
            }
        }
        if (totalValid == 0) {
            throw new IllegalStateException(
                "Unable to sample from HerReplayBuffer before the end of the first episode. " +
                "Choose learning_starts greater than the maximum number of timesteps in the environment.");
        }

        // Sample with replacement
        int[] batchIdx = new int[batchSize];
        int[] envIdx = new int[batchSize];
        for (int b = 0; b < batchSize; b++) {
            int pick = random.nextInt(totalValid);
            batchIdx[b] = validIdx[pick];
            envIdx[b] = validEnv[pick];
        }

        // Split real vs virtual: first (her_ratio * batchSize) are virtual, rest real
        int nbVirtual = (int) Math.floor(herRatio * batchSize);
        if (nbVirtual > batchSize) nbVirtual = batchSize;

        int[] virtualBatch = java.util.Arrays.copyOfRange(batchIdx, 0, nbVirtual);
        int[] virtualEnv = java.util.Arrays.copyOfRange(envIdx, 0, nbVirtual);
        int[] realBatch = java.util.Arrays.copyOfRange(batchIdx, nbVirtual, batchSize);
        int[] realEnv = java.util.Arrays.copyOfRange(envIdx, nbVirtual, batchSize);

        DictReplayBufferSamples realSamples = getRealSamples(realBatch, realEnv);
        DictReplayBufferSamples virtualSamples = getVirtualSamples(virtualBatch, virtualEnv);

        return DictReplayBuffer.Builder.combine(realSamples, virtualSamples);
    }

    /**
     * Get the samples corresponding to the batch and environment indices.
     *
     * <p><b>对应 Python：{@code HerReplayBuffer._get_real_samples}
     * （{@code stable_baselines3/her/her_replay_buffer.py:248-284}）。</b></p>
     *
     * <p>Python 语义：</p>
     * <ul>
     *   <li>取 {@code observations[batch_indices, env_indices, :]}；</li>
     *   <li>归一化 obs / next_obs（若给了 env）；</li>
     *   <li>转成 torch tensor；</li>
     *   <li><b>关键</b>：{@code dones = dones * (1 - timeouts)} ——
     *       因超时而 done 的 transition 不应该 bootstrap。</li>
     * </ul>
     *
     * @param batchIndices the buffer indices of the transitions
     * @param envIndices   the environment indices
     * @return the real (non-relabelled) samples
     */
    public DictReplayBufferSamples getRealSamples(int[] batchIndices, int[] envIndices) {
        return gatherSamples(batchIndices, envIndices);
    }

    /**
     * Materialise the virtual transitions: relabel the desired goal with one sampled from the
     * same episode and recompute the reward via {@code env.env_method("compute_reward", ...)}.
     */
    protected DictReplayBufferSamples getVirtualSamples(int[] batchIndices, int[] envIndices) {
        int n = batchIndices.length;

        // Build new desired_goal from sampled goals
        Map<String, Tensor> obsOut = new HashMap<>();
        Map<String, Tensor> nextObsOut = new HashMap<>();
        for (String key : observations.keySet()) {
            try { obsOut.put(key, selectMulti(observations.get(key), batchIndices, envIndices, 0)); }
            catch (Throwable t) { obsOut.put(key, torch.zeros(new long[]{n})); }
            if (!optimizeMemoryUsage && nextObservations.containsKey(key)) {
                try { nextObsOut.put(key, selectMulti(nextObservations.get(key), batchIndices, envIndices, 0)); }
                catch (Throwable t) { nextObsOut.put(key, torch.zeros(new long[]{n})); }
            }
        }

        // Sample new desired goals and overwrite obs["desired_goal"] / next_obs["desired_goal"]
        Tensor newGoals = sampleGoals(batchIndices, envIndices);
        if (newGoals != null) {
            try { obsOut.put("desired_goal", newGoals); } catch (Throwable ignored) {}
            try { nextObsOut.put("desired_goal", newGoals.clone()); } catch (Throwable ignored) {}
        }

        // Compute rewards using env.env_method("compute_reward", achieved, desired, infos)
        Tensor computedReward;
        try {
            Tensor achievedGoal = nextObsOut.get("achieved_goal");
            Tensor desiredGoal = obsOut.get("desired_goal");
            computedReward = computeRewardViaEnv(achievedGoal, desiredGoal);
        } catch (Throwable t) {
            computedReward = torch.zeros(new long[]{Math.max(1, n)});
        }

        Tensor act = actions != null ? selectMulti(actions, batchIndices, envIndices, 0) : torch.zeros(new long[]{Math.max(1, n)});
        Tensor dn = dones != null ? selectMulti(dones, batchIndices, envIndices, 0) : torch.zeros(new long[]{Math.max(1, n)});
        // Mask out dones due to timeouts (so they don't bootstrap)
        if (timeouts != null) {
            try {
                Tensor to = selectMulti(timeouts, batchIndices, envIndices, 0);
                Tensor timeoutClamped = torch.clamp_max(to, new Scalar(1.0f));
                // mask = 1 - clamp_max(timeouts, 1)
                Tensor mask = torch.add(timeoutClamped.mul(new Scalar(-1.0f)), new Scalar(1.0f));
                dn = torch.mul(dn, mask);
            } catch (Throwable ignored) {}
        }

        return new DictReplayBufferSamples(obsOut, act, nextObsOut, dn, computedReward);
    }

    /**
     * Sample goals for the virtual transitions.
     *
     * <p>
     * Uses the configured {@link GoalSelectionStrategy} to pick a step within the same episode
     * and returns the achieved goal at that step.
     * </p>
     *
     * @return Tensor of shape {@code [n, goalDim]}; may be {@code null} if the env's
     *         observation space does not contain {@code achieved_goal}.
     */
    protected Tensor sampleGoals(int[] batchIndices, int[] envIndices) {
        int n = batchIndices.length;
        if (!nextObservations.containsKey("achieved_goal")) {
            return null;
        }

        Tensor achievedBuffer = nextObservations.get("achieved_goal");
        long[] achievedShape;
        try {
            achievedShape = achievedBuffer.sizes().vec().get();
        } catch (Throwable t) {
            return null;
        }
        int goalLen = 1;
        if (achievedShape.length > 2) {
            for (int d = 2; d < achievedShape.length; d++) goalLen *= achievedShape[d];
        }

        // Compute transition indices per batch element
        int[] transitionIndices = new int[n];
        for (int b = 0; b < n; b++) {
            int posIdx = batchIndices[b];
            int envIdx = envIndices[b];
            int epStartLocal = (int) epStart[posIdx][envIdx];
            int epLenLocal = (int) epLength[posIdx][envIdx];
            if (epLenLocal <= 0) epLenLocal = 1;
            switch (goalSelectionStrategy) {
                case FINAL:
                    transitionIndices[b] = epLenLocal - 1;
                    break;
                case FUTURE: {
                    int currentIdxInEp = ((posIdx - epStartLocal) % bufferSize + bufferSize) % bufferSize;
                    if (currentIdxInEp >= epLenLocal) currentIdxInEp = epLenLocal - 1;
                    int hi = Math.max(1, epLenLocal - currentIdxInEp);
                    transitionIndices[b] = currentIdxInEp + random.nextInt(hi);
                    break;
                }
                case EPISODE:
                default:
                    transitionIndices[b] = random.nextInt(epLenLocal);
                    break;
            }
        }

        // Build the [n, goalLen] tensor by gathering achieved_goal[transition_indices[i], envIndices[i], :]
        float[] flatGoal = new float[n * goalLen];
        for (int b = 0; b < n; b++) {
            int posIdx = batchIndices[b];
            int envIdx = envIndices[b];
            int epStartLocal = (int) epStart[posIdx][envIdx];
            int absIdx = (epStartLocal + transitionIndices[b]) % bufferSize;
            for (int g = 0; g < goalLen; g++) {
                try {
                    Tensor t = achievedBuffer.select(0, absIdx).select(1, envIdx);
                    if (goalLen == 1) {
                        flatGoal[b] = Utils.tensorFloat(t);
                    } else {
                        flatGoal[b * goalLen + g] = Utils.tensorFloat(t.select(0, g));
                    }
                } catch (Throwable tt) {
                    flatGoal[b * goalLen + g] = 0.0f;
                }
            }
        }

        try {
            Tensor t = Utils.fromArray(flatGoal);
            if (goalLen > 1) t = t.reshape(new long[]{n, goalLen});
            return t;
        } catch (Throwable t) {
            return Utils.fromArray(new float[]{0});
        }
    }

    /**
     * Compute the reward for the virtual transitions via the env's {@code compute_reward}.
     *
     * <p>Preferred path: {@link VecEnv#envMethod(String, Object[], int[])}. Falls back to
     * direct reflection when the env is wrapped or doesn't provide the method.</p>
     *
     * <p>Package-private for testing.</p>
     */
    public Tensor computeRewardViaEnv(Tensor achieved, Tensor desired) {
        if (env == null) {
            throw new IllegalStateException(
                "env is null. Call setEnv() after deserialisation before sampling.");
        }

        // Fast path: VecEnv.env_method("compute_reward", ...)
        try {
            List<Object> result = env.envMethod("compute_reward",
                new Object[]{achieved, desired, new ArrayList<>()}, new int[]{0});
            if (!result.isEmpty() && result.get(0) != null) {
                return coerceToRewardTensor(result.get(0));
            }
        } catch (Throwable ignored) {}

        // Reflection fallback
        Object target = env.getAttr("env");
        if (target == null) target = env.unwrap();
        try {
            Method computeReward = findComputeReward(target.getClass());
            if (computeReward == null) {
                return torch.zeros(new long[]{1});
            }
            Object raw = computeReward.invoke(target, achieved, desired, new ArrayList<>());
            return coerceToRewardTensor(raw);
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
    }

    private static Method findComputeReward(Class<?> cls) {
        for (Class<?> c = cls; c != null; c = c.getSuperclass()) {
            try {
                return c.getDeclaredMethod("compute_reward",
                    org.bytedeco.pytorch.Tensor.class,
                    org.bytedeco.pytorch.Tensor.class,
                    java.util.List.class);
            } catch (NoSuchMethodException ignored) {}
        }
        return null;
    }

    private Tensor coerceToRewardTensor(Object raw) {
        if (raw instanceof Tensor) {
            return (Tensor) raw;
        } else if (raw instanceof float[]) {
            return Utils.fromArray((float[]) raw);
        } else if (raw instanceof Number) {
            return torch.full(new long[]{1}, new Scalar(((Number) raw).floatValue()));
        } else if (raw instanceof java.util.List) {
            java.util.List<?> list = (java.util.List<?>) raw;
            float[] arr = new float[list.size()];
            for (int i = 0; i < arr.length; i++) {
                Object o = list.get(i);
                if (o instanceof Number) arr[i] = ((Number) o).floatValue();
                else arr[i] = 0;
            }
            return Utils.fromArray(arr);
        } else if (raw != null && raw.getClass().isArray()) {
            // Object[] path
            Object[] arr = (Object[]) raw;
            float[] farr = new float[arr.length];
            for (int i = 0; i < farr.length; i++) {
                farr[i] = arr[i] instanceof Number ? ((Number) arr[i]).floatValue() : 0;
            }
            return Utils.fromArray(farr);
        }
        return torch.zeros(new long[]{1});
    }

    /**
     * Truncate the last unfinished trajectory.
     *
     * <p>Useful after loading a model from disk, when the last stored transition is part of an
     * episode that continued after the save.</p>
     */
    public void truncateLastTrajectory() {
        for (int envIdx = 0; envIdx < nEnvs; envIdx++) {
            if (currentEpStart[envIdx] != pos) {
                if (dones != null) {
                    int prev = pos - 1;
                    if (prev < 0) prev += bufferSize;
                    try {
                        dones.narrow(0, prev, 1).narrow(1, envIdx, 1).fill_(new Scalar(1.0f));
                    } catch (Throwable ignored) {}
                }
                computeEpisodeLength(envIdx);
                if (handleTimeoutTermination) {
                    int prev = pos - 1;
                    if (prev < 0) prev += bufferSize;
                    setTimeout(prev, envIdx, 1.0f);
                }
            }
        }
    }

    public GoalSelectionStrategy getGoalSelectionStrategy() { return goalSelectionStrategy; }
    public int getNSampledGoal() { return nSampledGoal; }
    public float getHerRatio() { return herRatio; }
    public boolean isCopyInfoDict() { return copyInfoDict; }
    public VecEnv getEnv() { return env; }

    /** @return the {@code ep_start} matrix (mainly for tests). */
    public long[][] getEpStart() { return epStart; }
    /** @return the {@code ep_length} matrix (mainly for tests). */
    public long[][] getEpLength() { return epLength; }
    /** @return the current episode-start index per env (mainly for tests). */
    public long[] getCurrentEpStart() { return currentEpStart; }
    public int getPos() { return pos; }
}