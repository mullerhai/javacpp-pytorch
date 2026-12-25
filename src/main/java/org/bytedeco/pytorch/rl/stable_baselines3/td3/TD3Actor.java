/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.td3;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;

/**
 * TD3 actor network: a deterministic policy with a {@code tanh} output head.
 *
 * <p>Mirrors Python SB3's {@code TD3Policy}:</p>
 * <pre>{@code
 * self.mu = nn.Sequential(
 *     Linear(obs_dim, net_arch[0]), act,
 *     Linear(net_arch[0], net_arch[1]), act,
 *     Linear(net_arch[1], action_dim),
 * )
 * self.soft_update(self.mu, self.mu_target)
 * }</pre>
 *
 * <p>★ Defect fixed here ★</p>
 * <p>The hidden layers were registered with {@code register_module} instead of
 * {@code push_back}, so the sequential chain was empty and the actor produced
 * a tensor of the wrong shape. Every TD3 forward pass was broken.</p>
 */
public class TD3Actor extends BasePolicy {

    protected SequentialImpl network;

    /** Observation dimension. */
    protected long obsDim;
    /** Action dimension. */
    protected long actionDim;

    public TD3Actor(long obsDim, long actionDim) {
        this(obsDim, actionDim, new long[]{256, 256}, ActivationFn.RELU);
    }

    public TD3Actor(long obsDim, long actionDim, long[] netArch, ActivationFn activationFn) {
        super(makeObsSpace(obsDim), makeActionSpace(actionDim), null, null);
        this.obsDim = obsDim;
        this.actionDim = actionDim;
        this.netArch = (netArch == null || netArch.length == 0) ? new long[]{256, 256} : netArch.clone();
        this.activationFn = (activationFn == null) ? ActivationFn.RELU : activationFn;
        // Python: `super().__init__(observation_space, action_space,
        //         features_extractor=features_extractor,
        //         normalize_images=normalize_images, squash_output=True)`
        this.squashOutput = true;

        long[] arch = this.netArch;
        SequentialImpl net = new SequentialImpl();
        long in = obsDim;
        for (int i = 0; i < arch.length; i++) {
            net.push_back("fc" + i, new LinearImpl(in, arch[i]));
            net.push_back("act" + i, buildActivation(this.activationFn));
            in = arch[i];
        }
        net.push_back("action_out", new LinearImpl(in, actionDim));
        net.push_back("tanh", new TanhImpl());

        this.network = net;
        register_module("network", network);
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

    /** The hidden layer sizes of this actor. */
    protected final long[] netArch;

    /** The activation function of this actor. */
    protected final ActivationFn activationFn;

    // ──────────────────────────────────────────────────────────
    // Python: Actor._get_constructor_parameters / _predict
    //         (td3/policies.py:63-84)
    // ──────────────────────────────────────────────────────────

    /**
     * Get the constructor parameters of this actor (for checkpointing).
     *
     * <p><b>对应 Python：{@code Actor._get_constructor_parameters}
     * （{@code stable_baselines3/td3/policies.py:63-75}）。</b></p>
     *
     * <pre>{@code
     * def _get_constructor_parameters(self) -> dict[str, Any]:
     *     data = super()._get_constructor_parameters()
     *     data.update(dict(
     *         net_arch=self.net_arch,
     *         features_dim=self.features_dim,
     *         activation_fn=self.activation_fn,
     *         features_extractor=self.features_extractor,
     *     ))
     *     return data
     * }</pre>
     *
     * @return the constructor parameters
     */
    public java.util.Map<String, Object> getConstructorParameters() {
        java.util.Map<String, Object> data = new java.util.LinkedHashMap<>();
        data.put("observation_space", null);
        data.put("action_space", null);
        data.put("net_arch", netArch);
        data.put("features_dim", obsDim);
        data.put("activation_fn", activationFn);
        data.put("squash_output", true);
        return data;
    }

    /**
     * Predict an action for the given observation.
     *
     * <p><b>对应 Python：{@code Actor._predict}
     * （{@code stable_baselines3/td3/policies.py:80-84}）。</b></p>
     *
     * <pre>{@code
     * def _predict(self, observation, deterministic: bool = False) -> th.Tensor:
     *     # Note: the deterministic parameter is ignored in the case of TD3.
     *     #   Predictions are always deterministic.
     *     return self(observation)
     * }</pre>
     *
     * @param observation  the observation
     * @param deterministic ignored — TD3's actor is always deterministic
     * @return the action
     */
    public Tensor predictTensor(Tensor observation, boolean deterministic) {
        // TD3 的 actor 只输出确定性动作 —— deterministic 参数被忽略
        return forward(observation);
    }

    /**
     * Predict an action (the {@link org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction}
     * flavour required by {@link BasePolicy}).
     *
     * @param observation  the observation
     * @param deterministic ignored — TD3's actor is always deterministic
     * @return the prediction
     */
    @Override
    public org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction
            predict(Tensor observation, boolean deterministic) {
        return new org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction(
                forward(observation));
    }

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

    public Tensor forward(Tensor obs) {
        return network.forward(obs);
    }
}
