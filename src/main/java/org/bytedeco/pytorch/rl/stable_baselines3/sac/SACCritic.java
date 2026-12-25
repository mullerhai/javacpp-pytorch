/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.sac;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;

/**
 * SAC critic network: two independent Q-networks (clipped double Q-learning).
 *
 * <p>Mirrors Python SB3's {@code ContinuousCritic}:</p>
 * <pre>{@code
 * self.q_networks = [
 *     nn.Sequential(Linear(obs_dim + action_dim, net_arch[0]), act, ...),
 *     nn.Sequential(Linear(obs_dim + action_dim, net_arch[0]), act, ...),
 * ]
 * def forward(self, obs, action):
 *     qvalue_input = torch.cat([obs, action], dim=1)
 *     return tuple(q_net(qvalue_input) for q_net in self.q_networks)
 * }</pre>
 *
 * <p>★ Defect fixed here ★</p>
 * <p>The hidden layers were registered with {@code register_module} instead of
 * {@code push_back}, so the sequential chain was empty and the critic
 * returned garbage (or the wrong shape). Every SAC critic update was broken.</p>
 */
public class SACCritic extends Module {

    protected SequentialImpl q1Network;
    protected SequentialImpl q2Network;

    /** Observation dimension. */
    protected long obsDim;
    /** Action dimension. */
    protected long actionDim;

    public SACCritic(long obsDim, long actionDim, Device device, float learningRate) {
        this(obsDim, actionDim, new long[]{256, 256}, ActivationFn.RELU);
    }

    /**
     * Construct a SAC critic with the given architecture and activation.
     */
    public SACCritic(long obsDim, long actionDim, long[] netArch, ActivationFn activationFn) {
        this.obsDim = obsDim;
        this.actionDim = actionDim;

        long[] arch = (netArch == null || netArch.length == 0) ? new long[]{256, 256} : netArch.clone();
        this.q1Network = buildQNetwork(obsDim, actionDim, arch, activationFn);
        this.q2Network = buildQNetwork(obsDim, actionDim, arch, activationFn);

        register_module("q1_network", q1Network);
        register_module("q2_network", q2Network);
    }

    private static SequentialImpl buildQNetwork(long obsDim, long actionDim,
                                                long[] arch, ActivationFn activationFn) {
        SequentialImpl q = new SequentialImpl();
        long in = obsDim + actionDim;
        for (int i = 0; i < arch.length; i++) {
            q.push_back("fc" + i, new LinearImpl(in, arch[i]));
            q.push_back("act" + i, buildActivation(activationFn));
            in = arch[i];
        }
        q.push_back("q_out", new LinearImpl(in, 1));
        return q;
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

    /**
     * Forward through the first Q-network with separate (obs, action) inputs.
     */
    public Tensor forward(Tensor obs, Tensor action) {
        return q1Forward(obs, action);
    }

    public Tensor q1Forward(Tensor obs, Tensor action) {
        Tensor input = torch.cat(new TensorVector(obs, action), 1);
        return q1Network.forward(input);
    }

    public Tensor q2Forward(Tensor obs, Tensor action) {
        Tensor input = torch.cat(new TensorVector(obs, action), 1);
        return q2Network.forward(input);
    }

    public Tensor forward(Tensor input) {
        return q1Network.forward(input);
    }

    /**
     * Forward through both Q-networks.
     *
     * @return {@code [q1, q2]}, each shaped {@code [batch, 1]}
     */
    public Tensor[] forwardBoth(Tensor obs, Tensor action) {
        return new Tensor[]{q1Forward(obs, action), q2Forward(obs, action)};
    }
}
