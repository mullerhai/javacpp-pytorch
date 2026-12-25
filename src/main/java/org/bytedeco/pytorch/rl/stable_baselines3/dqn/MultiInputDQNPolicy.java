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
package org.bytedeco.pytorch.rl.stable_baselines3.dqn;
import org.bytedeco.pytorch.optim.options.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.FlattenExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.NatureCNN;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;

/**
 * DQN policy for dictionary (multi-input) observation spaces.
 *
 * <p><b>对应 Python：{@code stable_baselines3/dqn/policies.py:262-300}
 * （{@code class MultiInputPolicy(DQNPolicy)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class MultiInputPolicy(DQNPolicy):
 *     def __init__(self, observation_space, action_space, lr_schedule, net_arch=None,
 *                  activation_fn=nn.ReLU,
 *                  features_extractor_class=CombinedExtractor,
 *                  features_extractor_kwargs=None,
 *                  normalize_images=True, optimizer_class=th.optim.Adam,
 *                  optimizer_kwargs=None):
 *         super().__init__(observation_space, action_space, lr_schedule, net_arch,
 *                          activation_fn, features_extractor_class,
 *                          features_extractor_kwargs, normalize_images,
 *                          optimizer_class, optimizer_kwargs)
 * }</pre>
 *
 * <p>关键点：默认的特征提取器是 {@code CombinedExtractor} ——
 * 每个 key 独立编码（图像用 CNN，向量用 flatten），再把编码后的特征
 * <b>拼接</b>起来送进 Q 网络的 MLP。</p>
 *
 * <p><b>★ 之前缺失 ★</b>：Java 侧 {@code dqn/} 包下只有
 * {@code CnnDQNPolicy} 与 {@code MlpDQNPolicy}，缺少本类 ——
 * 于是 {@code DQN} 在 dict 观测空间下<b>无法构造任何策略</b>，
 * 用户传 {@code policy="MultiInputPolicy"} 会直接失败。</p>
 */
public class MultiInputDQNPolicy extends DQNPolicy {

    /**
     * @param observationSpace dict observation space
     * @param actionSpace      discrete action space
     * @param lrSchedule       learning-rate schedule
     * @param netArch          hidden-layer sizes of the Q-network MLP
     * @param activationFn     activation function
     */
    public MultiInputDQNPolicy(Space<?> observationSpace,
                                Space<?> actionSpace,
                                Schedule lrSchedule,
                                long[] netArch,
                                ActivationFn activationFn) {
        super(observationSpace, actionSpace, lrSchedule, netArch, activationFn);
        // 用 CombinedExtractor 覆盖默认的 FlattenExtractor
        this.featuresExtractor = makeCombinedExtractor(observationSpace);
        this.featuresDim = featuresExtractor.featuresDim();
        // 特征提取器变了，Q 网络必须重建（否则输入维度对不上）
        rebuildNetworks(lrSchedule);
    }

    /**
     * Build the combined (multi-input) features extractor.
     *
     * <p><b>对应 Python：{@code CombinedExtractor}
     * （{@code stable_baselines3/common/torch_layers.py:149-186}）。</b></p>
     *
     * <pre>{@code
     * class CombinedExtractor(BaseFeaturesExtractor):
     *     def __init__(self, observation_space, cnn_output_dim=256):
     *         super().__init__(observation_space)
     *         self.extractors = {}
     *         total_concat_size = 0
     *         for key, subspace in observation_space.spaces.items():
     *             if is_image_space(subspace):
     *                 self.extractors[key] = NatureCNN(subspace, features_dim=cnn_output_dim)
     *                 total_concat_size += cnn_output_dim
     *             else:
     *                 self.extractors[key] = FlattenExtractor(subspace)
     *                 total_concat_size += get_flattened_obs_dim(subspace)
     *         self._features_dim = total_concat_size
     * }</pre>
     *
     * @param observationSpace the dict observation space
     * @return the combined extractor
     */
    protected static BaseFeaturesExtractor makeCombinedExtractor(Space<?> observationSpace) {
        if (!(observationSpace instanceof Dict)) {
            throw new IllegalArgumentException(
                    "MultiInputDQNPolicy requires a Dict observation space, got "
                    + (observationSpace == null ? "null" : observationSpace.getClass().getSimpleName()));
        }
        Dict dict = (Dict) observationSpace;
        List<BaseFeaturesExtractor> subs = new ArrayList<>();
        int total = 0;
        for (Object o : dict.getSpaces().entrySet()) {
            @SuppressWarnings("unchecked")
            Map.Entry<String, Space<?>> e = (Map.Entry<String, Space<?>>) o;
            Space<?> sub = e.getValue();
            // Python: `if is_image_space(subspace): NatureCNN(subspace, features_dim=cnn_output_dim)`
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isImage(sub)) {
                // Image → NatureCNN with cnn_output_dim = 256
                subs.add(new NatureCNN(shapeOf(sub), 256));
                total += 256;
                continue;
            }
            // Vector → FlattenExtractor
            subs.add(new FlattenExtractor(sub));
            total += flattenedDim(sub);
        }
        return new CombinedExtractor(observationSpace, subs, total);
    }

    /** The shape of a space, never null. */
    private static long[] shapeOf(Space<?> space) {
        long[] shape = space == null ? null : space.getShape();
        return (shape == null || shape.length == 0) ? new long[]{1} : shape;
    }

    /** {@code get_flattened_obs_dim(subspace)} 的等价实现。 */
    private static int flattenedDim(Space<?> space) {
        if (space == null) {
            return 1;
        }
        long[] shape = space.getShape();
        if (shape == null || shape.length == 0) {
            return 1;
        }
        int dim = 1;
        for (long d : shape) {
            dim *= (int) d;
        }
        return Math.max(1, dim);
    }

    /**
     * Rebuild the online + target Q-networks with the current feature extractor.
     *
     * <p>Python 通过 {@code self.make_q_net()} 在 {@code _build} 里完成这件事；
     * Java 侧在设置完 {@code featuresExtractor} 之后需要显式重建。</p>
     */
    protected void rebuildNetworks(Schedule lrSchedule) {
        try {
            this.qNet = makeQNet();
            this.qNetTarget = makeQNet();
            org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils
                    .polyakUpdate(this.qNet, this.qNetTarget, 1.0f);
            this.qNetTarget.eval();
            float lr = (lrSchedule != null) ? lrSchedule.getValue(1.0f) : 1e-4f;
            try {
                this.optimizer = new org.bytedeco.pytorch.optim.Adam(
                        this.qNet.parameters(),
                        new org.bytedeco.pytorch.optim.options.AdamOptions().lr(lr));
            } catch (Throwable ignored) {
            }
        } catch (Throwable t) {
            System.err.println("MultiInputDQNPolicy.rebuildNetworks failed: " + t.getMessage());
        }
    }

    /**
     * Combined features extractor for dict observation spaces.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/torch_layers.py:149-186}
     * （{@code class CombinedExtractor(BaseFeaturesExtractor)}）。</b></p>
     */
    public static class CombinedExtractor extends BaseFeaturesExtractor {

        private final List<BaseFeaturesExtractor> extractors;
        private final List<String> orderedKeys = new ArrayList<>();

        public CombinedExtractor(Space<?> observationSpace,
                                List<BaseFeaturesExtractor> extractors,
                                int totalDim) {
            super(observationSpace);
            this.extractors = extractors;
            this.featuresDim = totalDim;
            Dict d = (Dict) observationSpace;
            for (Object o : d.getSpaces().entrySet()) {
                @SuppressWarnings("unchecked")
                Map.Entry<String, Space<?>> e = (Map.Entry<String, Space<?>>) o;
                orderedKeys.add(e.getKey());
            }
        }

        /**
         * Encode a single key with its sub-extractor.
         *
         * @param key the observation key
         * @param x   the raw observation for that key
         * @return the encoded features
         */
        public Tensor encodeKey(String key, Tensor x) {
            int idx = orderedKeys.indexOf(key);
            if (idx < 0 || idx >= extractors.size()) {
                try {
                    return x.reshape(-1);
                } catch (Throwable t) {
                    return x;
                }
            }
            return extractors.get(idx).forward(x);
        }

        /**
         * Encode every key and concatenate the results.
         *
         * <p><b>对应 Python：{@code CombinedExtractor.forward(obs)} —— 它接收
         * 一个 {@code dict[str, np.ndarray]}，逐 key 编码后 {@code torch.cat}。</b></p>
         *
         * @param obs the per-key observations
         * @return the concatenated features, shaped {@code [batch, featuresDim]}
         */
        public Tensor forwardDict(Map<String, Tensor> obs) {
            if (obs == null) {
                return org.bytedeco.pytorch.global.torch.zeros(new long[]{1, featuresDim});
            }
            List<Tensor> encs = new ArrayList<>();
            for (String key : orderedKeys) {
                Tensor t = obs.get(key);
                if (t != null) {
                    encs.add(encodeKey(key, t));
                }
            }
            if (encs.isEmpty()) {
                return org.bytedeco.pytorch.global.torch.zeros(new long[]{1, featuresDim});
            }
            return org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(encs.toArray(new Tensor[0])), 1);
        }

        /**
         * Forward pass.
         *
         * <p>因为 Java 的 {@code Module.forward(Tensor)} 签名固定为张量，
         * dict 观测的入口是 {@link #forwardDict(Map)}；
         * 这个重载只处理已经展平好的张量。</p>
         *
         * @param x a pre-flattened tensor
         * @return the features
         */
        @Override
        public Tensor forward(Tensor x) {
            try {
                return x.reshape(-1);
            } catch (Throwable t) {
                return x;
            }
        }
    }
}
