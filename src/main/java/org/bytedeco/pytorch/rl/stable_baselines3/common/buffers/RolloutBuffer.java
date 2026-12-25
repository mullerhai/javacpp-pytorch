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
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Rollout buffer for on-policy algorithms.
 *
 * <p>One-to-one port of {@code stable_baselines3/common/buffers.py::RolloutBuffer}.
 * The buffer stores six parallel series — observations, actions, rewards,
 * episode starts, values and log-probs — each shaped
 * {@code [buffer_size, n_envs, ...]}, and derives advantages and returns
 * from them with GAE.</p>
 *
 * <h2>Relation to the module's other buffers</h2>
 * <p>The GAE arithmetic is <b>not</b> re-implemented here: it is delegated to
 * {@link org.bytedeco.pytorch.rl.GAE}, the module's single source of truth.
 * The previous version kept a private copy that simply assigned
 * {@code returns = rewards} and left {@code advantages} at zero, which meant
 * every on-policy algorithm trained on a constant objective.</p>
 *
 * <p>The field names follow Python's {@code episode_starts} rather than
 * {@code dones}: SB3 stores {@code 1} at the <i>start</i> of an episode and
 * {@code 0} at a terminal step, which is the opposite of Gymnasium's
 * {@code done} convention. {@link #computeReturnsAndAdvantage} converts
 * between the two explicitly.</p>
 */
public class RolloutBuffer extends BaseBuffer {

    /** Observations (non-dict observation spaces only)。 */
    protected Tensor observations;

    /**
     * Per-key observations (dict observation spaces only)。
     *
     * <p><b>对应 Python：{@code RolloutBuffer.observations} 在
     * {@code DictRolloutBuffer} 里被覆盖成
     * {@code dict[str, np.ndarray]}。</b></p>
     *
     * <p>Python 通过在子类里重新声明 {@code self.observations} 来实现
     * "dict 版"；Java 没有属性覆盖语义，所以这里用一个显式的 Map 字段，
     * 由 {@link DictRolloutBuffer} 填充。</p>
     */
    protected final java.util.Map<String, Tensor> observationMap = new java.util.LinkedHashMap<>();

    /** Actions */
    protected Tensor actions;

    /** Rewards */
    protected Tensor rewards;

    /**
     * Episode starts: {@code 1} at the first step of an episode, {@code 0} at
     * a terminal step (Python SB3 convention).
     */
    protected Tensor episodeStarts;

    /** Value estimates */
    protected Tensor values;

    /** Log probabilities of the sampled actions */
    protected Tensor logProbs;

    /** Advantages (filled by {@link #computeReturnsAndAdvantage}) */
    protected Tensor advantages;

    /** Returns (filled by {@link #computeReturnsAndAdvantage}) */
    protected Tensor returns;

    /** GAE lambda */
    protected float gaeLambda;

    /** Gamma */
    protected float gamma;

    /** Generator ready flag */
    protected boolean generatorReady = false;

    /**
     * Flat write position, in units of transitions.
     *
     * <p>Python SB3 keeps a flat buffer of {@code buffer_size * n_envs}
     * transitions; this implementation keeps the {@code [bufferSize, nEnvs]}
     * layout but tracks the flat index so that the {@code nEnvs} transitions
     * of one step land in the same row, one per column.</p>
     */
    protected long flatPos = 0;

    /** Random source for sampling. */
    protected Random random = new Random();

    /**
     * The NumPy-compatible random source.
     *
     * <p>Python's {@code RolloutBuffer.get()} draws its mini-batch
     * permutation with {@code np.random.permutation(...)}.  Reproducing
     * that exactly requires NumPy's MT19937 — see
     * {@link org.bytedeco.pytorch.rl.stable_baselines3.common.utils.NumpyRandom}.</p>
     */
    protected org.bytedeco.pytorch.rl.stable_baselines3.common.utils.NumpyRandom numpyRandom =
            new org.bytedeco.pytorch.rl.stable_baselines3.common.utils.NumpyRandom(0);

    /**
     * Create a rollout buffer.
     */
    public RolloutBuffer(
            int bufferSize,
            Space<?> observationSpace,
            Space<?> actionSpace,
            Device device,
            float gamma,
            float gaeLambda,
            int nEnvs
    ) {
        super(bufferSize, observationSpace, actionSpace, device, nEnvs);

        this.gamma = gamma;
        this.gaeLambda = gaeLambda;

        allocateTensors();
    }

    /**
     * Whether this buffer stores per-key (dict) observations.
     *
     * <p><b>对应 Python：{@code DictRolloutBuffer} 把 {@code self.observations}
     * 重新声明成 {@code dict[str, np.ndarray]}</b>。Java 没有属性覆盖语义，
     * 所以由这个方法把两种布局区分开。</p>
     *
     * @return {@code true} for dict observation spaces
     */
    protected boolean hasDictObservations() {
        return false;
    }

    /**
     * Allocate tensors.
     *
     * <p>Unlike the previous version, every series the algorithms consume is
     * allocated here: observations, actions, rewards, episode starts, values
     * and log-probs.</p>
     */
    protected void allocateTensors() {
        TensorOptions opts = new TensorOptions().device(new DeviceOptional(device));
        try { opts.dtype(new ScalarTypeOptional(torch.ScalarType.Float)); } catch (Throwable t) {}

        if (!hasDictObservations()) {
            long[] obsDim = new long[Math.max(1, obsShape.length)];
            for (int i = 0; i < obsDim.length; i++) obsDim[i] = obsShape[i];

            observations = torch.zeros(new long[]{bufferSize, nEnvs, obsDim[0]}, opts);
            if (obsDim.length > 1) {
                observations = torch.zeros(concatDims(bufferSize, nEnvs, obsDim), opts);
            }
        }

        // Discrete actions are stored as a single integer per step; the
        // action dimension of a Discrete space is 1.
        actions = torch.zeros(new long[]{bufferSize, nEnvs, Math.max(1, actionDim)}, opts);
        rewards = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        episodeStarts = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        values = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        logProbs = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        advantages = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        returns = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
    }

    /** Build a shape array {@code [bufferSize, nEnvs, obsDim...]} from the trailing dims. */
    private static long[] concatDims(int bufferSize, int nEnvs, long[] trailing) {
        long[] out = new long[trailing.length + 2];
        out[0] = bufferSize;
        out[1] = nEnvs;
        System.arraycopy(trailing, 0, out, 2, trailing.length);
        return out;
    }

    /**
     * Add one transition per environment to the buffer.
     *
     * <p>Accepts the Python SB3 signature
     * {@code add(obs, action, reward, episode_start, value, log_prob)} and
     * writes <b>every</b> field. The previous implementation read the reward,
     * value and log-prob and then discarded them, so the buffer only ever
     * held observations and actions.</p>
     *
     * <p>Python SB3 stores the rollout in a <b>flat</b> buffer of
     * {@code buffer_size * n_envs} rows and reshapes it to
     * {@code [buffer_size, n_envs]} only when sampling. This implementation
     * keeps the {@code [buffer_size, n_envs]} layout but tracks the flat
     * position, so consecutive {@code add()} calls — one per environment per
     * step — fill consecutive rows of the same step rather than overwriting
     * each other.</p>
     */
    @Override
    public void add(Object... args) {
        if (args == null || args.length < 3) {
            throw new IllegalArgumentException(
                    "add() needs at least (obs, action, reward); got " + args.length + " args");
        }
        Object obsArg = args[0];
        Tensor action = (Tensor) args[1];
        float reward = ((Number) args[2]).floatValue();
        Tensor episodeStart = args.length > 3 ? (Tensor) args[3] : null;
        Tensor value = args.length > 4 ? (Tensor) args[4] : null;
        Tensor logProb = args.length > 5 ? (Tensor) args[5] : null;

        // The caller may pass the environment index as a 7th argument; when it
        // does not, the transitions are assumed to arrive in env order within
        // a step, which is how the collector calls it.
        int env = args.length > 6 && args[6] instanceof Number
                ? ((Number) args[6]).intValue()
                : (int) (flatPos % Math.max(1, nEnvs));
        if (env < 0 || env >= Math.max(1, nEnvs)) {
            env = 0;
        }

        int p = (int) (flatPos / Math.max(1, nEnvs));

        writeObservation(p, env, obsArg);
        writeAction(p, env, action);
        writeScalar(rewards, p, env, reward);
        writeScalar(episodeStarts, p, env,
                episodeStart == null ? 0.0f : Utils0.toFloat(episodeStart));
        writeScalar(values, p, env, value == null ? 0.0f : Utils0.toFloat(value));
        writeScalar(logProbs, p, env, logProb == null ? 0.0f : Utils0.toFloat(logProb));

        flatPos++;
        pos = (int) (flatPos / Math.max(1, nEnvs));
        if (flatPos >= (long) bufferSize * Math.max(1, nEnvs)) {
            full = true;
            flatPos = 0;
            pos = 0;
        }
    }

    /**
     * Write an observation into the slot {@code [p, env]}.
     *
     * <p>接受 {@code Tensor}（非 dict 观测）或 {@code Map<String, Tensor>}
     * （dict 观测）两种形态 —— 后者由 {@link DictRolloutBuffer} 处理。</p>
     */
    protected void writeObservation(int p, int env, Object obsArg) {
        if (obsArg == null) return;
        if (obsArg instanceof java.util.Map) {
            // Dict observation space — handled by DictRolloutBuffer.
            return;
        }
        Tensor obs = (Tensor) obsArg;
        if (observations == null || obs == null) return;
        try (NoGradGuard noGrad = new NoGradGuard()) {
            Tensor slot = observations.select(0, p).select(0, env);
            Tensor src = obs.detach().reshape(new long[]{slot.numel()});
            slot.reshape(new long[]{slot.numel()}).copy_(src);
        } catch (Throwable t) {
            try (NoGradGuard noGrad = new NoGradGuard()) {
                observations.select(0, p).select(0, env).copy_(obs.detach());
            } catch (Throwable ignored) {
            }
        }
    }

    /**
     * Write an action into the slot {@code [p, env]}.
     *
     * <p>★ V2 ★ — see {@link #writeObservation(int, int, Tensor)}: the action
     * is produced by the policy and still carries the actor's autograd
     * graph, so it must be detached before it is copied into the buffer.</p>
     */
    private void writeAction(int p, int env, Tensor action) {
        if (actions == null || action == null) return;
        try (NoGradGuard noGrad = new NoGradGuard()) {
            Tensor slot = actions.select(0, p).select(0, env);
            Tensor detached = action.detach();
            Tensor src = detached.dim() == slot.dim()
                    ? detached
                    : detached.reshape(new long[]{slot.numel()});
            slot.reshape(new long[]{slot.numel()}).copy_(src);
        } catch (Throwable t) {
            try (NoGradGuard noGrad = new NoGradGuard()) {
                actions.select(0, p).select(0, env).copy_(action.detach());
            } catch (Throwable ignored) {
            }
        }
    }

    /** Write a scalar into the slot {@code [p, env]} of a {@code [bufferSize, nEnvs]} series. */
    private void writeScalar(Tensor series, int p, int env, float value) {
        if (series == null) return;
        try {
            series.select(0, p).select(0, env).fill_(new Scalar(value));
        } catch (Throwable ignored) {
        }
    }

    @Override
    public void extend(List<?>... lists) {
        throw new UnsupportedOperationException("Use add() for RolloutBuffer");
    }

    /**
     * Reset the buffer.
     *
     * <p><b>对应 Python：{@code RolloutBuffer.reset()}
     * （{@code stable_baselines3/common/buffers.py:388-399}）。</b></p>
     *
     * <pre>{@code
     * def reset(self) -> None:
     *     self.observations = np.zeros((self.buffer_size, self.n_envs, *self.obs_shape), ...)
     *     self.actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), ...)
     *     self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.generator_ready = False
     *     super().reset()
     * }</pre>
     *
     * <p><b>★ 1:1 修正 ★</b>：Python 的 {@code reset()} 是<b>重新分配</b>数组，
     * 不是把旧数组清零。这一点至关重要 ——
     * {@code get()} 里的 swap-and-flatten 会把
     * {@code [buffer_size, n_envs, ...]} 变成 {@code [buffer_size * n_envs, ...]}，
     * 之后再调 {@code reset()} 如果只是清零，数组的<b>形状</b>仍然是展平后的，
     * 于是下一次 rollout 写入的位置全错位。
     * 之前的 Java 实现只做 {@code zero_()}，导致第 2 个 rollout 之后
     * 观测被写到错误的槽位，训练信号完全失真。</p>
     */
    @Override
    public void reset() {
        super.reset();
        flatPos = 0;
        generatorReady = false;
        // Re-allocate, mirroring Python's `np.zeros(...)` in reset().
        allocateTensors();
    }

    /**
     * Compute returns and advantages using GAE.
     *
     * <p>Mirrors Python's
     * {@code RolloutBuffer.compute_returns_and_advantage(last_values, dones)}:
     * the {@code dones} argument is the episode-start vector, and the last
     * transition bootstraps from {@code last_values}.</p>
     *
     * <p>The arithmetic is delegated to
     * {@link org.bytedeco.pytorch.rl.GAE#compute}, which is vectorised.</p>
     *
     * @param lastValues value estimates for the state following the last
     *                   collected step, shaped {@code [nEnvs]} or {@code [nEnvs, 1]}
     * @param dones      episode-start flags, shaped {@code [nEnvs]}: {@code 1}
     *                   marks the start of a new episode
     */
    public void computeReturnsAndAdvantage(Tensor lastValues, Tensor dones) {
        if (advantages == null || rewards == null || values == null) {
            throw new IllegalStateException("buffer has not been allocated");
        }
        int steps = size();
        if (steps == 0) {
            return;
        }

        // The buffer stores [bufferSize, nEnvs]; the GAE helper works on
        // [T, B] where B is the batch (here: the number of envs).
        Tensor r = rewards.narrow(0, 0, steps);
        Tensor v = values.narrow(0, 0, steps);
        Tensor episodeStart = episodeStarts.narrow(0, 0, steps);

        // GAE wants the *mask* convention (1 = episode continues, 0 = episode
        // end). Python SB3 defines, in
        // `RolloutBuffer.compute_returns_and_advantage`:
        //
        //     next_non_terminal[t] = 1 - episode_starts[t + 1]   (t < T - 1)
        //     next_non_terminal[T - 1] = 1 - dones
        //
        // where `episode_starts[t]` is 1 exactly when step t is the first
        // step of a new episode, and `dones` is the terminal flag of the
        // final collected step.
        //
        // So the mask is built by shifting the episode-start series forward
        // by one and appending the final `dones` flag — T rows in total.
        Tensor nextStarts;
        if (steps > 1) {
            Tensor shifted = episodeStart.narrow(0, 1, steps - 1);
            Tensor finalRow = (dones == null || dones.isNull())
                    ? zerosLike1(1, nEnvs)
                    : dones.reshape(new long[]{1, nEnvs});
            nextStarts = catRows(shifted, finalRow);
        } else {
            nextStarts = (dones == null || dones.isNull())
                    ? zerosLike1(1, nEnvs)
                    : dones.reshape(new long[]{1, nEnvs});
        }
        Tensor mask = nextStarts.neg().add(new Scalar(1.0));

        // Bootstrap value for the state after the last collected step.
        Tensor bootstrap = null;
        if (lastValues != null && !lastValues.isNull()) {
            Tensor lv = lastValues.dim() == 1 ? lastValues.reshape(new long[]{1, nEnvs})
                    : lastValues.reshape(new long[]{1, nEnvs});
            bootstrap = lv;
        }

        Tensor[] computed;
        if (bootstrap != null) {
            // values has T rows, we need T+1 for the bootstrap.
            Tensor vWithBootstrap = catRows(v, bootstrap);
            computed = org.bytedeco.pytorch.rl.GAE.compute(r, vWithBootstrap, mask, gamma, gaeLambda);
        } else {
            computed = org.bytedeco.pytorch.rl.GAE.compute(r, v, mask, gamma, gaeLambda);
        }

        advantages.narrow(0, 0, steps).copy_(computed[0]);
        returns.narrow(0, 0, steps).copy_(computed[1]);
    }

    /** Concatenate two tensors along dim 0. */
    private static Tensor catRows(Tensor a, Tensor b) {
        TensorVector v = new TensorVector();
        v.push_back(a);
        v.push_back(b);
        return torch.cat(v, 0);
    }

    /** A {@code [rows, nEnvs]} zero tensor matching the buffer's dtype/device. */
    private Tensor zerosLike1(int rows, int cols) {
        return torch.zeros(new long[]{rows, cols},
                rewards.options().dtype(new ScalarTypeOptional(torch.ScalarType.Float)));
    }

    /**
     * Sample a random batch of transitions.
     *
     * <p>Mirrors Python's {@code RolloutBuffer.sample(batch_size)}: the
     * {@code [buffer_size, n_envs, ...]} series are flattened to
     * {@code [buffer_size * n_envs, ...]} and {@code batch_size} rows are drawn
     * uniformly at random.</p>
     *
     * <p>The previous implementation computed random indices and then
     * discarded them, returning six all-zero tensors.</p>
     */
    @Override
    public RolloutBufferSamples sample(int batchSize) {
        int total = size() * nEnvs;
        if (total <= 0) {
            throw new IllegalStateException("cannot sample from an empty rollout buffer");
        }
        int n = Math.min(batchSize, total);

        int[] indices = new int[n];
        for (int i = 0; i < n; i++) {
            indices[i] = random.nextInt(total);
        }

        prepareGenerator();

        Tensor idx = Utils0.toLongTensor(indices);
        return gatherSamples(idx);
    }

    /**
     * Flatten every series once, caching the result.
     *
     * <p><b>对应 Python：{@code RolloutBuffer.get} 里的
     * {@code if not self.generator_ready: ... self.generator_ready = True}。</b></p>
     *
     * <p>Python 只在第一次调用 {@code get()} 时做一次 swap-and-flatten，
     * 之后所有 epoch 都复用这份展平后的数据 —— 这样每个 epoch 的样本顺序
     * 完全一致（由同一条 permutation 决定），只有<b>跨 rollout</b>才重新打乱。
     * 之前的 Java 实现每次调用都重新展平，等价于每次 epoch 换一次顺序。</p>
     */
    protected void prepareGenerator() {
        if (generatorReady) {
            return;
        }
        if (hasDictObservations()) {
            // Dict layout — the subclass owns the per-key tensors.
            prepareDictGenerator();
            generatorReady = true;
            return;
        }
        observations = swapAndFlatten(observations, size());
        actions = swapAndFlatten(actions, size());
        values = swapAndFlattenScalar(values, size());
        logProbs = swapAndFlattenScalar(logProbs, size());
        advantages = swapAndFlattenScalar(advantages, size());
        returns = swapAndFlattenScalar(returns, size());
        generatorReady = true;
    }

    /**
     * Hook for the dict layout — overridden by {@link DictRolloutBuffer}.
     */
    protected void prepareDictGenerator() {
        // no-op for the flat layout
    }

    /**
     * Gather the batch at the given flat indices.
     *
     * <p><b>对应 Python：{@code RolloutBuffer._get_samples(batch_inds, env)}。</b></p>
     *
     * @param idx the flat indices
     * @return the samples
     */
    protected RolloutBufferSamples gatherSamples(Tensor idx) {
        return new RolloutBufferSamples(
                observations == null ? null : observations.index_select(0, idx),
                actions == null ? null : actions.index_select(0, idx),
                values == null ? null : values.index_select(0, idx),
                logProbs == null ? null : logProbs.index_select(0, idx),
                advantages == null ? null : advantages.index_select(0, idx),
                returns == null ? null : returns.index_select(0, idx));
    }

    /**
     * Iterate over the buffer in mini-batches.
     *
     * <p><b>对应 Python：{@code RolloutBuffer.get(batch_size)}
     * （{@code stable_baselines3/common/buffers.py:479-511}）。</b></p>
     *
     * <pre>{@code
     * def get(self, batch_size: int | None = None) -> Generator[RolloutBufferSamples, None, None]:
     *     assert self.full, ""
     *     indices = np.random.permutation(self.buffer_size * self.n_envs)
     *     # Prepare the data
     *     if not self.generator_ready:
     *         for tensor in _tensor_names:
     *             self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
     *         self.generator_ready = True
     *
     *     # Return everything, don't create minibatches
     *     if batch_size is None:
     *         batch_size = self.buffer_size * self.n_envs
     *
     *     start_idx = 0
     *     while start_idx < self.buffer_size * self.n_envs:
     *         yield self._get_samples(indices[start_idx : start_idx + batch_size])
     *         start_idx += batch_size
     * }</pre>
     *
     * <p><b>★ 1:1 修正 ★</b>：Python 用 {@code np.random.permutation} 生成
     * <b>打乱后的</b>索引序列，再按顺序切片。之前的 Java 实现返回的是
     * <b>连续不重叠</b>的切片（{@code arange(start, end)}）——
     * 也就是说每个 epoch 看到的样本顺序<b>完全相同</b>，
     * PPO 的多 epoch 训练退化成了单 epoch，样本相关性无法打散。</p>
     *
     * @param batchSize mini-batch size; {@code null} 表示一次性返回全部
     * @return list of batches covering the whole buffer
     */
    public List<RolloutBufferSamples> get(Integer batchSize) {
        int total = size() * nEnvs;
        if (total <= 0) {
            throw new IllegalStateException("cannot read from an empty rollout buffer");
        }
        int bs = (batchSize == null || batchSize <= 0) ? total : batchSize;

        prepareGenerator();

        // Python: indices = np.random.permutation(buffer_size * n_envs)
        //
        // ★ Python parity ★ — the permutation must come from NumPy's
        // legacy `RandomState` (MT19937), not from `java.util.Random`.
        // `java.util.Random` is a 48-bit LCG with a completely different
        // algorithm, seeding scheme and bounded-integer mapping, so the
        // resulting permutations are *completely different* from Python's.
        // PPO then optimises on different mini-batch orders and the
        // learning curves can never line up.
        int[] permutation = numpyRandom.permutation(total);

        List<RolloutBufferSamples> batches = new ArrayList<>();
        int start = 0;
        while (start < total) {
            int end = Math.min(start + bs, total);
            int n = end - start;
            int[] slice = new int[n];
            System.arraycopy(permutation, start, slice, 0, n);
            batches.add(gatherSamples(Utils0.toLongTensor(slice)));
            start = end;
        }
        return batches;
    }

    /**
     * Iterate over the buffer in mini-batches.
     *
     * @param batchSize mini-batch size
     * @return list of batches covering the whole buffer
     */
    public List<RolloutBufferSamples> get(int batchSize) {
        return get(Integer.valueOf(batchSize));
    }

    /**
     * Flatten a {@code [T, nEnvs, ...]} series to {@code [T * nEnvs, ...]}.
     *
     * <p>Python's {@code swap_and_flatten} transposes the first two axes and
     * then merges the rest, so consecutive entries of a batch come from
     * different environments of the same step.</p>
     */
    protected Tensor swapAndFlatten(Tensor t, int steps) {
        if (t == null) return null;
        Tensor used = steps == size() ? t : t.narrow(0, 0, steps);
        long dims = used.dim();
        if (dims < 3) {
            return used.reshape(new long[]{used.size(0) * used.size(1)});
        }
        Tensor swapped = used.transpose(0, 1);
        long[] shape = swapped.sizes().vec().get();
        long[] out = new long[shape.length - 1];
        out[0] = shape[0] * shape[1];
        for (int i = 2; i < shape.length; i++) {
            out[i - 1] = shape[i];
        }
        return swapped.contiguous().reshape(out);
    }

    /** Flatten a {@code [T, nEnvs]} series to {@code [T * nEnvs]}. */
    protected Tensor swapAndFlattenScalar(Tensor t, int steps) {
        if (t == null) return null;
        Tensor used = steps == size() ? t : t.narrow(0, 0, steps);
        return used.transpose(0, 1).reshape(new long[]{used.size(0) * used.size(1)});
    }

    /** Random source, exposed so callers can seed the buffer. */
    public void setRandom(Random random) {
        this.random = random == null ? new Random() : random;
    }

    /**
     * Seed the NumPy-compatible random source used for the mini-batch
     * permutation.
     *
     * <p>Python's {@code np.random.seed(seed)} is called by SB3's
     * {@code set_random_seed()}, and the very next thing the rollout
     * buffer does is draw a permutation with it.  Seeding this generator
     * with the same value therefore reproduces Python's batch order
     * exactly.</p>
     *
     * @param seed the seed
     */
    public void setNumpySeed(long seed) {
        this.numpyRandom =
                new org.bytedeco.pytorch.rl.stable_baselines3.common.utils.NumpyRandom(seed);
    }

    // ── Accessors ──────────────────────────────────────────────────

    /**
     * The observations.
     *
     * <p>For a dict observation space this returns {@code null} — use
     * {@link #getObservationMap()} instead. Python's
     * {@code RolloutBuffer.observations} is a plain array and
     * {@code DictRolloutBuffer.observations} is a {@code dict[str, ndarray]};
     * Java models that difference by returning {@code null} for the
     * single-tensor view and filling the map for the per-key view.</p>
     *
     * @return the observations tensor, or {@code null} for dict spaces
     */
    public Tensor getObservations() { return observations; }

    /**
     * The per-key observations (dict observation spaces only).
     *
     * @return the per-key observation map; empty for non-dict spaces
     */
    public Map<String, Tensor> getObservationMap() { return observationMap; }

    public Tensor getActions() { return actions; }
    public Tensor getRewards() { return rewards; }
    public Tensor getEpisodeStarts() { return episodeStarts; }
    public Tensor getValues() { return values; }
    public Tensor getLogProbs() { return logProbs; }
    public Tensor getAdvantages() { return advantages; }
    public Tensor getReturns() { return returns; }
    public float getGamma() { return gamma; }
    public float getGaeLambda() { return gaeLambda; }
    public boolean isGeneratorReady() { return generatorReady; }
}
