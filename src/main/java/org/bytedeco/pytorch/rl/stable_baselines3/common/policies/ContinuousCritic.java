/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.torch_layers.TorchLayers;

/**
 * Critic network(s) for DDPG/SAC/TD3.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/policies.py:912-1000}
 * （{@code class ContinuousCritic(BaseModel)}）。</b></p>
 *
 * <p>It represents the action-state value function (Q-value function).
 * Compared to A2C/PPO critics, this one represents the Q-value
 * and takes the continuous action as input. It is concatenated with the state
 * and then fed to the network which outputs a single value: Q(s, a).
 * For more recent algorithms like SAC/TD3, multiple networks
 * are created to give different estimates.</p>
 *
 * <p>By default, it creates two critic networks used to reduce overestimation
 * thanks to clipped Q-learning (cf TD3 paper).</p>
 *
 * <p><b>Python 1:1 约束</b>：</p>
 * <ul>
 *   <li>{@code q_networks} 是 {@code n_critics} 个 Sequential，名字为
 *       {@code qf0}, {@code qf1}, ...，通过 {@code add_module} 注册；</li>
 *   <li>{@code forward(obs, actions)} 返回 {@code tuple(q_net(cat([features, actions], dim=1)))}；</li>
 *   <li>{@code share_features_extractor=true} 时用 {@code th.no_grad()} 提取特征
 *       （<b>特征提取器只由策略损失更新</b>）；</li>
 *   <li>{@code q1_forward} 只用第一个网络预测，减少 TD3 策略更新时的计算量。</li>
 * </ul>
 */
public class ContinuousCritic extends BaseModel {

    /** The critic networks: {@code qf0}, {@code qf1}, ... */
    protected final List<SequentialImpl> qNetworks = new ArrayList<>();

    /** Whether the features extractor is shared with the actor. */
    protected final boolean shareFeaturesExtractor;

    /** The number of critic networks. */
    protected final int nCritics;

    public ContinuousCritic(Space<?> observationSpace, Space<?> actionSpace,
                            int[] netArch, BaseFeaturesExtractor featuresExtractor,
                            int featuresDim, boolean normalizeImages) {
        this(observationSpace, actionSpace, netArch, featuresExtractor, featuresDim,
                normalizeImages, 2, true, null);
    }

    /**
     * @param observationSpace        Observation space
     * @param actionSpace             Action space (a {@link Box})
     * @param netArch                 Network architecture
     * @param featuresExtractor       Network to extract features
     * @param featuresDim             Number of features
     * @param activationFn            Activation function class
     * @param normalizeImages         Whether to normalize images or not
     * @param nCritics                Number of critic networks to create
     * @param shareFeaturesExtractor  Whether the features extractor is shared or not
     * @param activationFnClass       The activation function (nullable)
     */
    public ContinuousCritic(Space<?> observationSpace, Space<?> actionSpace,
                            int[] netArch, BaseFeaturesExtractor featuresExtractor,
                            int featuresDim, boolean normalizeImages,
                            int nCritics, boolean shareFeaturesExtractor,
                            Class<? extends Module> activationFnClass) {
        super(observationSpace, actionSpace, (java.util.function.Function<Space<?>, BaseFeaturesExtractor>) null,
                new java.util.LinkedHashMap<>(), featuresExtractor, normalizeImages);
        int actionDim = getActionDim(actionSpace);
        this.shareFeaturesExtractor = shareFeaturesExtractor;
        this.nCritics = Math.max(1, nCritics);

        for (int idx = 0; idx < this.nCritics; idx++) {
            List<Module> qNetList = TorchLayers.createMlp(featuresDim + actionDim, 1,
                    netArch, activationFnClass, false);
            SequentialImpl qNet = new SequentialImpl();
            for (int i = 0; i < qNetList.size(); i++) {
                qNet.push_back(String.valueOf(i), qNetList.get(i));
            }
            register_module("qf" + idx, qNet);
            this.qNetworks.add(qNet);
        }
    }

    /**
     * The action dimension used to build the critic input.
     *
     * <p>Mirrors Python's {@code get_action_dim}: a {@link Box} contributes
     * {@code prod(shape)} scalars, everything else contributes 1.</p>
     *
     * @param actionSpace the action space
     * @return the number of action scalars
     */
    protected static int getActionDim(Space<?> actionSpace) {
        if (actionSpace instanceof Box) {
            long[] shape = ((Box) actionSpace).getShape();
            int dim = 1;
            for (long s : shape) {
                dim *= (int) s;
            }
            return dim;
        }
        if (actionSpace instanceof Discrete || actionSpace instanceof MultiDiscrete
                || actionSpace instanceof MultiBinary) {
            return 1;
        }
        return 1;
    }

    /**
     * Forward through all the Q-networks.
     *
     * <p><b>对应 Python：{@code common/policies.py:976-985}。</b></p>
     *
     * <p>Python 的 {@code forward} 返回一个 tuple（每个 critic 一个 Q 值）。
     * Java 的 {@code Module.forward(Tensor, Tensor)} 已被框架占用并返回单个
     * {@link Tensor}，因此 tuple 语义由 {@link #forwardQs(Tensor, Tensor)}
     * 提供，而 {@link #forward(Tensor, Tensor)} 返回第一个 critic 的 Q 值
     * （与 {@link #q1Forward} 等价，便于直接喂给 JavaCPP 的 forward 分派）。</p>
     *
     * @param obs     the observation
     * @param actions the action
     * @return one Q-value per critic network, each shaped {@code [batch, 1]}
     */
    public Tensor[] forwardQs(Tensor obs, Tensor actions) {
        // Learn the features extractor using the policy loss only
        // when the features_extractor is shared with the actor
        Tensor features;
        if (shareFeaturesExtractor) {
            try (NoGradGuard noGrad = new NoGradGuard()) {
                features = extractFeatures(obs, featuresExtractor);
            }
        } else {
            features = extractFeatures(obs, featuresExtractor);
        }
        Tensor qvalueInput = torch.cat(new TensorVector(features, actions), 1);
        Tensor[] out = new Tensor[qNetworks.size()];
        for (int i = 0; i < qNetworks.size(); i++) {
            out[i] = qNetworks.get(i).forward(qvalueInput);
        }
        return out;
    }

    /**
     * Forward through the first Q-network (the JavaCPP {@code forward} shim).
     *
     * @param obs     the observation
     * @param actions the action
     * @return the Q-value of the first critic, shaped {@code [batch, 1]}
     */
    @Override
    public Tensor forward(Tensor obs, Tensor actions) {
        return q1Forward(obs, actions);
    }

    /**
     * Only predict the Q-value using the first network.
     *
     * <p><b>对应 Python：{@code common/policies.py:987-1000}（{@code q1_forward}）。</b></p>
     *
     * @param obs     the observation
     * @param actions the action
     * @return the Q-value of the first critic, shaped {@code [batch, 1]}
     */
    public Tensor q1Forward(Tensor obs, Tensor actions) {
        Tensor features;
        try (NoGradGuard noGrad = new NoGradGuard()) {
            features = extractFeatures(obs, featuresExtractor);
        }
        Tensor qvalueInput = torch.cat(new TensorVector(features, actions), 1);
        return qNetworks.get(0).forward(qvalueInput);
    }

    /** @return the critic networks */
    public List<SequentialImpl> getQNetworks() {
        return qNetworks;
    }

    /** @return the number of critic networks */
    public int getNCritics() {
        return nCritics;
    }

    /** @return whether the features extractor is shared with the actor */
    public boolean isShareFeaturesExtractor() {
        return shareFeaturesExtractor;
    }
}
