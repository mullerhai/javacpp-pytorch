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

import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.LeakyReLUImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.SigmoidImpl;
import org.bytedeco.pytorch.nn.modules.TanhImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * Q-Network for DQN-style algorithms.
 *
 * <p>
 * A simple MLP (or CNN when using {@code NatureCNN}) that maps the extracted features to one
 * Q-value per discrete action. Used as the {@code q_net} (online) and {@code q_net_target}
 * (target) inside {@link DQNPolicy}.
 * </p>
 */
public class QNetwork extends BasePolicy {

    protected long[] netArch;
    protected Module qNet;
    protected ActivationFn activationFn;

    /**
     * Build a Q-Network.
     *
     * @param observationSpace observation space (used to infer feature dim).
     * @param actionSpace      discrete action space (number of actions).
     * @param featuresExtractor feature extractor (e.g. FlattenExtractor, NatureCNN).
     * @param netArch           hidden-layer sizes; {@code null} or empty ⇒ linear policy.
     * @param activationFn      activation enum.
     */
    public QNetwork(
            Space<?> observationSpace,
            Space<?> actionSpace,
            BaseFeaturesExtractor featuresExtractor,
            long[] netArch,
            ActivationFn activationFn
    ) {
        super(observationSpace, actionSpace, null, null);
        this.netArch = (netArch == null) ? new long[]{64, 64} : netArch.clone();
        if (activationFn != null) this.activationFn = activationFn;
        this.featuresExtractor = featuresExtractor;

        int nActions = 1;
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
            nActions = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteN(actionSpace);
        }
        int featureDim = featuresExtractor != null
                ? featuresExtractor.featuresDim()
                : (featuresDim > 0 ? featuresDim : 1);
        if (featureDim <= 0) {
            // A Linear layer with in_features = 0 is rejected by LibTorch
            // ("from is out of bounds for float"), so fall back to 1.
            featureDim = 1;
        }

        SequentialImpl net = new SequentialImpl();
        if (this.netArch.length == 0) {
            net.push_back("linear", new LinearImpl(featureDim, nActions));
        } else {
            long in = featureDim;
            for (int i = 0; i < this.netArch.length; i++) {
                // `push_back` wires the modules into the sequential chain so
                // that `forward()` runs them in order. `register_module` only
                // registers a child for parameter discovery — it does NOT
                // execute it, so the network would have produced nothing.
                net.push_back("fc" + i, new LinearImpl(in, this.netArch[i]));
                net.push_back("act" + i, buildActivation(activationFn));
                in = this.netArch[i];
            }
            net.push_back("q_out", new LinearImpl(in, nActions));
        }
        this.qNet = net;
        register_module("q_net", qNet);
    }

    private Module buildActivation(ActivationFn fn) {
        if (fn == null) return new ReLUImpl();
        switch (fn) {
            case TANH:
                return new TanhImpl();
            case SIGMOID:
                return new SigmoidImpl();
            case LEAKY_RELU:
                return new LeakyReLUImpl();
            case RELU:
            default:
                return new ReLUImpl();
        }
    }

    /**
     * Forward pass: extract features then compute Q-values.
     */
    public Tensor forward(Tensor obs) {
        Tensor features = extractFeatures(obs);
        return qNet.forward(features);
    }

    /**
     * Greedy action selection: {@code argmax_a Q(s, a)}.
     */
    public Tensor predictGreedy(Tensor obs) {
        Tensor q = forward(obs);
        try {
            // argmax over the action dimension, dropping that dimension so the
            // result is a flat [batch] vector of action indices.
            return q.argmax(new org.bytedeco.pytorch.LongOptional(1), false).reshape(-1);
        } catch (Throwable t) {
            // Fallback for older JavaCPP API
            return q.argmax();
        }
    }

    @Override
    public Prediction predict(Tensor observation, boolean deterministic) {
        try {
            Tensor obs = observation;
            try {
                if (obs.dim() == 1) obs = obs.unsqueeze(0);
            } catch (Throwable t) {
                obs = obs.unsqueeze(0);
            }
            return new Prediction(predictGreedy(obs));
        } catch (Throwable t) {
            return new Prediction(torch.zeros(new long[]{1}, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
    }

    /**
     * Soft update the parameters of {@code target} towards {@code this} (Polyak averaging).
     */
    public void softUpdate(QNetwork target, float tau) {
        Utils.polyakUpdate(this, target, tau);
    }
}
