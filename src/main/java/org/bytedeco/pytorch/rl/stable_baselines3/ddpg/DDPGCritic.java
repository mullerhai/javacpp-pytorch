/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.ddpg;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;

/**
 * DDPG Critic network.
 */
public class DDPGCritic extends Module {
    protected SequentialImpl network;

    public DDPGCritic(long obsDim, long actionDim) {
        this(obsDim, actionDim, new long[]{400, 300}, ActivationFn.RELU);
    }

    public DDPGCritic(long obsDim, long actionDim, long[] netArch, ActivationFn activationFn) {
        SequentialImpl net = new SequentialImpl();
        net.register_module("fc1", new LinearImpl(obsDim + actionDim, 400));
        net.register_module("relu1", new ReLUImpl());
        net.register_module("fc2", new LinearImpl(400, 300));
        net.register_module("relu2", new ReLUImpl());
        net.register_module("fc3", new LinearImpl(300, 1));

        this.network = net;
        register_module("network", net);
    }

    public Tensor forward(Tensor obs, Tensor action) {
        Tensor input = torch.cat(new TensorVector(obs, action), 1);
        return network.forward(input);
    }
}
