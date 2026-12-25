/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.ddpg;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;

/**
 * DDPG Actor network.
 *
 * <p><b>对应 Python：{@code stable_baselines3/ddpg/policies.py:17-63}
 * （{@code class Actor(BasePolicy)}）。</b></p>
 *
 * <p><b>继承链 ★</b>：Java 侧继承
 * {@link org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy}，
 * 与 Python 的 {@code Actor(BasePolicy)} 一一对应。</p>
 */
public class DDPGActor extends BasePolicy {
    protected SequentialImpl network;

    /** Observation dimension. */
    protected long obsDim;
    /** Action dimension. */
    protected long actionDim;

    public DDPGActor(long obsDim, long actionDim) {
        this(obsDim, actionDim, new long[]{400, 300}, ActivationFn.RELU);
    }

    public DDPGActor(long obsDim, long actionDim, long[] netArch, ActivationFn activationFn) {
        super(makeObsSpace(obsDim), makeActionSpace(actionDim), null, null);
        this.obsDim = obsDim;
        this.actionDim = actionDim;
        this.netArch = (netArch == null || netArch.length == 0) ? new long[]{400, 300} : netArch.clone();
        this.activationFn = (activationFn == null) ? ActivationFn.RELU : activationFn;
        // Python: `super().__init__(observation_space, action_space, ...,
        //         squash_output=True)`
        this.squashOutput = true;

        SequentialImpl net = new SequentialImpl();
        net.push_back("fc1", new LinearImpl(obsDim, 400));
        net.push_back("relu1", new ReLUImpl());
        net.push_back("fc2", new LinearImpl(400, 300));
        net.push_back("relu2", new ReLUImpl());
        net.push_back("fc3", new LinearImpl(300, actionDim));
        net.push_back("tanh", new TanhImpl());

        this.network = net;
        register_module("network", net);
    }

    /** The hidden layer sizes of this actor. */
    protected final long[] netArch;

    /** The activation function of this actor. */
    protected final ActivationFn activationFn;

    private static Module buildActivation(ActivationFn fn) {
        if (fn == null) return new ReLUImpl();
        switch (fn) {
            case TANH: return new TanhImpl();
            case SIGMOID: return new SigmoidImpl();
            case LEAKY_RELU: return new LeakyReLUImpl();
            case RELU:
            default: return new ReLUImpl();
        }
    }

    /**
     * Build the synthetic observation space used by the actor.
     *
     * <p>Python 的 {@code Actor} 接收的是真正的 {@code observation_space}；
     * Java 侧的构造器只拿到维度，所以这里构造一个等价的 {@link Box}。</p>
     */
    private static org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?> makeObsSpace(long obsDim) {
        return new org.bytedeco.pytorch.rl.gymnasium.spaces.Box(
                Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, new long[]{Math.max(1, obsDim)});
    }

    /**
     * Build the synthetic action space used by the actor.
     *
     * <p>Python 的 {@code Actor} 接收的是真正的 {@code spaces.Box}；
     * Java 侧的构造器只拿到维度，所以这里构造一个等价的 {@link Box}。</p>
     */
    private static org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?> makeActionSpace(long actionDim) {
        return new org.bytedeco.pytorch.rl.gymnasium.spaces.Box(
                -1.0f, 1.0f, new long[]{Math.max(1, actionDim)});
    }

    public Tensor forward(Tensor obs) {
        return network.forward(obs);
    }

    /**
     * Predict an action (the {@link org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction}
     * flavour required by {@link BasePolicy}).
     *
     * @param observation  the observation
     * @param deterministic ignored — DDPG's actor is always deterministic
     * @return the prediction
     */
    @Override
    public org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction
            predict(Tensor observation, boolean deterministic) {
        return new org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction(
                forward(observation));
    }

    /**
     * Get the constructor parameters of this actor (for checkpointing).
     *
     * <p><b>对应 Python：{@code Actor._get_constructor_parameters}
     * （{@code stable_baselines3/ddpg/policies.py:51-62}）。</b></p>
     *
     * @return the constructor parameters
     */
    @Override
    public java.util.Map<String, Object> getConstructorParameters() {
        java.util.Map<String, Object> data = super.getConstructorParameters();
        data.put("net_arch", netArch);
        data.put("features_dim", obsDim);
        data.put("activation_fn", activationFn);
        return data;
    }
}
