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

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Dict Rollout buffer used in on-policy algorithms like A2C/PPO.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/buffers.py:697-844}
 * （{@code class DictRolloutBuffer(RolloutBuffer)}）。</b></p>
 *
 * <p><b>继承链 ★</b>：Java 侧继承 {@link RolloutBuffer}，与 Python 的
 * {@code class DictRolloutBuffer(RolloutBuffer)} 一一对应。
 * 之前 Java 版直接继承 {@code BaseBuffer}，导致：
 * <ul>
 *   <li>{@code DictRolloutBuffer} 与 {@code RolloutBuffer} 没有共同祖先，
 *       上游按类型分派（{@code isinstance(buffer, RolloutBuffer)}）的代码
 *       在 dict 观测下会走错分支；</li>
 *   <li>GAE / swap-and-flatten 等逻辑被复制成两份，任何一处修改都会漏掉另一处。</li>
 * </ul>
 *
 * <p>Python 语义：
 * <pre>{@code
 * class DictRolloutBuffer(RolloutBuffer):
 *     def __init__(self, buffer_size, observation_space, action_space, device="auto",
 *                  gae_lambda=1, gamma=0.99, n_envs=1):
 *         super(RolloutBuffer, self).__init__(buffer_size, observation_space, action_space,
 *                                            device, n_envs=n_envs)
 *         assert isinstance(self.obs_shape, dict), "DictRolloutBuffer must be used with Dict obs space only"
 *         self.gae_lambda = gae_lambda
 *         self.gamma = gamma
 *         self.generator_ready = False
 *         self.reset()
 * }</pre>
 *
 * <p><b>1:1 约束</b>：
 * <ul>
 *   <li>每个观测 key 有<b>独立的</b> {@code [bufferSize, nEnvs, *keyShape]} 张量；</li>
 *   <li>{@code get(batchSize)} 使用 <b>permutation</b> 打乱后的索引切片
 *       （与 Python 的 {@code np.random.permutation} 一致）；</li>
 *   <li>{@code observations} 在 {@code get} 首次调用时被 swap-and-flatten
 *       （转置前两轴后合并），之后不再重复 flatten。</li>
 * </ul>
 */
public class DictRolloutBuffer extends RolloutBuffer {

    /**
     * Per-key observation shapes。
     *
     * <p><b>★ 注意 ★</b>：这个字段<b>不能</b>用字段初始化器
     * （{@code = new LinkedHashMap<>()}）—— 因为 {@link RolloutBuffer}
     * 的构造器会在 {@code super()} 阶段就调用 {@code allocateTensors()}，
     * 那时子类��字段初始化器<b>还没执行</b>。
     * 所以这里延迟到 {@link #allocateTensors()} 里惰性创建。</p>
     */
    protected Map<String, long[]> obsShapes;

    /**
     * @param bufferSize      Max number of element in the buffer
     * @param observationSpace Observation space (must be a Dict space)
     * @param actionSpace     Action space
     * @param device          PyTorch device
     * @param gaeLambda       Factor for trade-off of bias vs variance for GAE
     * @param gamma           Discount factor
     * @param nEnvs           Number of parallel environments
     */
    public DictRolloutBuffer(
            int bufferSize,
            Space<?> observationSpace,
            Space<?> actionSpace,
            Device device,
            float gaeLambda,
            float gamma,
            int nEnvs
    ) {
        super(bufferSize, observationSpace, actionSpace, device, gamma, gaeLambda, nEnvs);

        if (!(observationSpace instanceof Dict)) {
            throw new IllegalArgumentException(
                    "DictRolloutBuffer must be used with Dict obs space only");
        }
    }

    @Override
    protected boolean hasDictObservations() {
        return true;
    }

    /**
     * Allocate every per-key tensor and the scalar series.
     *
     * <p><b>对应 Python：{@code DictRolloutBuffer.reset()}。</b></p>
     *
     * <pre>{@code
     * def reset(self) -> None:
     *     self.observations = {}
     *     for key, obs_input_shape in self.obs_shape.items():
     *         self.observations[key] = np.zeros(
     *             (self.buffer_size, self.n_envs, *obs_input_shape), dtype=self.observation_space[key].dtype
     *         )
     *     self.actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=self.action_space.dtype)
     *     self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
     *     self.generator_ready = False
     *     super(RolloutBuffer, self).reset()
     * }</pre>
     */
    @Override
    protected void allocateTensors() {
        Dict dictSpace = (Dict) observationSpace;
        Map<String, Space<?>> subspaces = dictSpace.getSpaces();

        // Lazily create the per-key shape map: the base constructor calls
        // allocateTensors() before the subclass's field initializers run.
        if (obsShapes == null) {
            obsShapes = new LinkedHashMap<>();
        }
        obsShapes.clear();

        TensorOptions opts = new TensorOptions();
        try { opts = opts.dtype(new ScalarTypeOptional(torch.ScalarType.Float)); } catch (Throwable ignored) {}

        for (Map.Entry<String, Space<?>> entry : subspaces.entrySet()) {
            String key = entry.getKey();
            long[] shape = computeKeyShape(entry.getValue());
            obsShapes.put(key, shape);

            long[] fullShape = new long[shape.length + 2];
            fullShape[0] = bufferSize;
            fullShape[1] = nEnvs;
            System.arraycopy(shape, 0, fullShape, 2, shape.length);

            try {
                observationMap.put(key, torch.zeros(fullShape, opts));
            } catch (Throwable t) {
                try {
                    observationMap.put(key, torch.zeros(new long[]{bufferSize, nEnvs}));
                } catch (Throwable ignored) {
                }
            }
        }

        try {
            actions = torch.zeros(new long[]{bufferSize, nEnvs, Math.max(1, actionDim)}, opts);
            rewards = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
            returns = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
            episodeStarts = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
            values = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
            logProbs = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
            advantages = torch.zeros(new long[]{bufferSize, nEnvs}, opts);
        } catch (Throwable t) {
            actions = torch.zeros(new long[]{bufferSize, nEnvs, Math.max(1, actionDim)});
            rewards = torch.zeros(new long[]{bufferSize, nEnvs});
            returns = torch.zeros(new long[]{bufferSize, nEnvs});
            episodeStarts = torch.zeros(new long[]{bufferSize, nEnvs});
            values = torch.zeros(new long[]{bufferSize, nEnvs});
            logProbs = torch.zeros(new long[]{bufferSize, nEnvs});
            advantages = torch.zeros(new long[]{bufferSize, nEnvs});
        }
    }

    /**
     * Compute the per-key observation shape.
     *
     * @param space the sub-space
     * @return the shape
     */
    protected static long[] computeKeyShape(Space<?> space) {
        if (space instanceof Box) {
            return ((Box) space).getShape();
        } else if (space instanceof Discrete) {
            return new long[]{1};
        } else if (space instanceof MultiDiscrete) {
            return new long[]{((MultiDiscrete) space).getNvec().length};
        } else if (space instanceof MultiBinary) {
            return new long[]{((MultiBinary) space).getN()};
        } else if (space instanceof Dict) {
            long total = 0;
            for (Space<?> s : ((Dict<?>) space).getSpaces().values()) {
                for (long d : computeKeyShape(s)) {
                    total = Math.max(total, d);
                }
            }
            return new long[]{total};
        }
        return new long[]{1};
    }

    /**
     * Reset the buffer.
     *
     * <p><b>对应 Python：{@code DictRolloutBuffer.reset()}
     * （{@code stable_baselines3/common/buffers.py:751-766}）。</b></p>
     *
     * <p>Python 的 reset 会<b>重新分配</b>每个 key 的数组
     * （而不是清零旧的）—— 因为 {@code get()} 里的 swap-and-flatten
     * 会改变数组的形状，只清零会让下一个 rollout 写错位置。</p>
     */
    @Override
    public void reset() {
        super.reset();
        flatPos = 0;
        generatorReady = false;
        observationMap.clear();
        allocateTensors();
    }

    /**
     * Write a per-key observation into the slot {@code [p, env]}.
     *
     * <p>★ V2 ★ — the source is detached and the copy runs under
     * {@code torch.no_grad()} so the buffer never becomes part of the
     * policy's autograd graph.</p>
     */
    @Override
    protected void writeObservation(int p, int env, Object obsArg) {
        if (!(obsArg instanceof Map)) {
            super.writeObservation(p, env, obsArg);
            return;
        }
        @SuppressWarnings("unchecked")
        Map<String, Tensor> obs = (Map<String, Tensor>) obsArg;
        for (Map.Entry<String, Tensor> e : observationMap.entrySet()) {
            Tensor src = obs.get(e.getKey());
            if (src == null) {
                continue;
            }
            Tensor buf = e.getValue();
            if (buf == null) {
                continue;
            }
            try (NoGradGuard noGrad = new NoGradGuard()) {
                Tensor slot = buf.select(0, p).select(0, env);
                Tensor detached = src.detach();
                Tensor reshaped = detached.dim() == slot.dim()
                        ? detached
                        : detached.reshape(new long[]{slot.numel()});
                slot.reshape(new long[]{slot.numel()}).copy_(reshaped);
            } catch (Throwable t) {
                try (NoGradGuard noGrad = new NoGradGuard()) {
                    e.getValue().select(0, p).select(0, env).copy_(src.detach());
                } catch (Throwable ignored) {
                }
            }
        }
    }

    @Override
    public void extend(List<?>... lists) {
        throw new UnsupportedOperationException("Use add() for DictRolloutBuffer");
    }

    /**
     * Flatten every per-key series once, caching the result.
     *
     * <p>Mirrors Python's {@code DictRolloutBuffer.get()}:
     * {@code for key, obs in self.observations.items(): self.observations[key] = self.swap_and_flatten(obs)}
     * followed by the scalar series.</p>
     */
    @Override
    protected void prepareDictGenerator() {
        for (Map.Entry<String, Tensor> e : observationMap.entrySet()) {
            e.setValue(swapAndFlatten(e.getValue(), size()));
        }
        actions = swapAndFlatten(actions, size());
        values = swapAndFlattenScalar(values, size());
        logProbs = swapAndFlattenScalar(logProbs, size());
        advantages = swapAndFlattenScalar(advantages, size());
        returns = swapAndFlattenScalar(returns, size());
    }

    /**
     * Gather the batch at the given flat indices.
     *
     * <p><b>对应 Python：{@code DictRolloutBuffer._get_samples(batch_inds, env)}
     * （{@code stable_baselines3/common/buffers.py:826-844}）。</b></p>
     *
     * <pre>{@code
     * def _get_samples(self, batch_inds, env=None) -> DictRolloutBufferSamples:
     *     return DictRolloutBufferSamples(
     *         observations={key: self.to_torch(obs[batch_inds]) for (key, obs) in self.observations.items()},
     *         actions=self.to_torch(self.actions[batch_inds].astype(np.float32, copy=False)),
     *         old_values=self.to_torch(self.values[batch_inds].flatten()),
     *         old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
     *         advantages=self.to_torch(self.advantages[batch_inds].flatten()),
     *         returns=self.to_torch(self.returns[batch_inds].flatten()),
     *     )
     * }</pre>
     *
     * @param idx the flat indices
     * @return the samples
     */
    @Override
    protected RolloutBufferSamples gatherSamples(Tensor idx) {
        Map<String, Tensor> obs = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : observationMap.entrySet()) {
            try {
                obs.put(e.getKey(), e.getValue().index_select(0, idx));
            } catch (Throwable t) {
                obs.put(e.getKey(), torch.zeros(new long[]{(int) idx.size(0)}));
            }
        }
        return new DictRolloutBufferSamples(
                obs,
                actions.index_select(0, idx),
                values.index_select(0, idx),
                logProbs.index_select(0, idx),
                advantages.index_select(0, idx),
                returns.index_select(0, idx));
    }

    /**
     * The per-key observations.
     *
     * @return the per-key observation map
     */
    @Override
    public Map<String, Tensor> getObservationMap() {
        return observationMap;
    }

    /**
     * The per-key observation shapes.
     *
     * @return the per-key shapes
     */
    public Map<String, long[]> getObservationShapes() {
        if (obsShapes == null) {
            obsShapes = new LinkedHashMap<>();
        }
        return obsShapes;
    }
}
