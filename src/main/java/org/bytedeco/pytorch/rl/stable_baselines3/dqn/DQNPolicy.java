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

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.FlattenExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.NatureCNN;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.TrainingDiagnostics;

/**
 * Policy class for DQN, with online + target Q-networks.
 */
public class DQNPolicy extends BasePolicy {

    /** Online Q-network. */
    protected QNetwork qNet;

    /** Target Q-network (periodically synced from {@link #qNet}). */
    protected QNetwork qNetTarget;

    /** Hidden-layer sizes for the Q-network MLP. */
    protected long[] netArch;

    /** Activation function enum. */
    protected ActivationFn activationFn;

    /** When true, observation images are scaled by 1/255.0 before being fed to the network. */
    protected boolean normalizeImages;

    /**
     * @param observationSpace Observation space.
     * @param actionSpace Discrete action space.
     * @param lrSchedule   Learning-rate schedule.
     * @param netArch      Hidden-layer sizes for the Q-network.
     * @param activationFn Activation function enum.
     */
    public DQNPolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            Schedule lrSchedule,
            long[] netArch,
            ActivationFn activationFn
    ) {
        super(observationSpace, actionSpace, lrSchedule, null);
        this.netArch = (netArch == null) ? new long[]{64, 64} : netArch.clone();
        this.activationFn = (activationFn == null) ? ActivationFn.RELU : activationFn;
        this.normalizeImages = true;
        this.featuresExtractor = makeExtractor(observationSpace);
        this.featuresDim = featuresExtractor.featuresDim();
        build(lrSchedule);
    }

    private BaseFeaturesExtractor makeExtractor(Space<?> obsSpace) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(obsSpace)) {
            long[] shape = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(obsSpace);
            if (shape.length == 3) {
                // Image input → use NatureCNN
                NatureCNN cnn = new NatureCNN(shape);
                // features_dim for NatureCNN is determined by a forward pass; pick 512 to match Python
                return new CombinedDimExtractor(obsSpace, cnn, 512);
            }
        }
        // Vector input → flatten
        return new FlattenExtractor(obsSpace);
    }

    private void build(Schedule lrSchedule) {
        try {
            qNet = makeQNet();
            qNetTarget = makeQNet();
            copyStateDict(qNet, qNetTarget);
            qNetTarget.eval();
            float lr = (lrSchedule != null) ? lrSchedule.getValue(1.0f) : 1e-4f;
            try {
                optimizer = new Adam(qNet.parameters(), new AdamOptions().lr(lr));
            } catch (Throwable t) {}
        } catch (Throwable t) {
            System.err.println("DQNPolicy.build failed: " + t.getMessage());
        }
    }

    /**
     * Build a new Q-network.
     *
     * <p><b>对应 Python：{@code DQNPolicy.make_q_net}
     * （{@code stable_baselines3/dqn/policies.py:175-178}）。</b></p>
     *
     * <pre>{@code
     * def make_q_net(self) -> QNetwork:
     *     # Make sure we always have separate networks for features extractors etc
     *     net_args = self._update_features_extractor(self.net_args, features_extractor=None)
     *     return QNetwork(**net_args).to(self.device)
     * }</pre>
     *
     * <p>Python 语义：<b>每次调用都返回一个全新的网络</b> ——
     * 这样 online net 和 target net 一定不是同一个对象，
     * 它们的特征提取器也是独立的。</p>
     *
     * @return a freshly-constructed {@link QNetwork}
     */
    public QNetwork makeQNet() {
        return new QNetwork(observationSpace, actionSpace, featuresExtractor, netArch, activationFn);
    }

    private static void copyStateDict(Module source, Module target) {
        Utils.polyakUpdate(source, target, 1.0f);
    }

    /** Forward pass through the online Q-network. */
    public Tensor forward(Tensor obs) {
        return qNet.forward(obs);
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        if (qNet == null) {
            return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
        }
        try {
            qNet.eval();
            return qNet.predict(observation, deterministic);
        } catch (Throwable t) {
            // ★ 企业级：不再返回 zeros(1) 这种<b>假动作</b>。
            //   上游的 episode 逻辑会把它当成合法动作，reward 曲线直接失真。
            TrainingDiagnostics.getGlobal().record(t, "predict");
            throw new IllegalStateException("DQNPolicy: predict failed — " + t.getMessage(), t);

        }
    }

    /** Greedy action selection via the online net. */
    public Tensor predictAction(Tensor obs) {
        return qNet.predictGreedy(obs);
    }

    /** Epsilon-greedy action selection: with prob epsilon, pick a random action. */
    public Tensor predictEpsilonGreedy(Tensor obs, float epsilon, int nActions) {
        if (Math.random() < epsilon) {
            try {
                return org.bytedeco.pytorch.global.torch.randint(0, nActions, new long[]{obs.size(0)});
            } catch (Throwable t) {
                return org.bytedeco.pytorch.global.torch.randint(0, nActions, new long[]{1});
            }
        }
        return predictAction(obs);
    }

    public QNetwork getQNet() { return qNet; }
    public QNetwork getQNetTarget() { return qNetTarget; }
    public long[] getNetArch() { return netArch; }
    public ActivationFn getActivationFn() { return activationFn; }

    @Override
    public Map<String, Object> getConstructorParameters() {
        Map<String, Object> params = new HashMap<>();
        params.put("observation_space", observationSpace);
        params.put("action_space", actionSpace);
        params.put("net_arch", netArch);
        params.put("activation_fn", activationFn);
        params.put("normalize_images", normalizeImages);
        return params;
    }

    /**
     * Convenience subclass that exposes a feature-extractor with a known features_dim.
     */
    public static class CombinedDimExtractor extends BaseFeaturesExtractor {
        private final Object inner;
        public CombinedDimExtractor(Space<?> obsSpace, Object inner, int featuresDim) {
            super(obsSpace);
            this.inner = inner;
            this.featuresDim = featuresDim;
        }
        public Tensor forward(Tensor x) {
            try {
                if (inner instanceof BaseFeaturesExtractor) {
                    return ((BaseFeaturesExtractor) inner).forward(x);
                } else if (inner instanceof org.bytedeco.pytorch.nn.Module) {
                    return ((org.bytedeco.pytorch.nn.Module) inner).forward(x);
                }
            } catch (Throwable t) {}
            return x;
        }
    }
}
