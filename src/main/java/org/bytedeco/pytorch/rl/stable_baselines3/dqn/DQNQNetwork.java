/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.dqn;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

/**
 * DQN Q-Network.
 */
public class DQNQNetwork extends Module {
    protected SequentialImpl network;

    public DQNQNetwork(long obsDim, long nActions) {
        SequentialImpl net = new SequentialImpl();
        net.register_module("fc1", new LinearImpl(obsDim, 128));
        net.register_module("relu1", new ReLUImpl());
        net.register_module("fc2", new LinearImpl(128, 128));
        net.register_module("relu2", new ReLUImpl());
        net.register_module("fc3", new LinearImpl(128, nActions));

        this.network = net;
        register_module("network", net);
    }

    public Tensor forward(Tensor x) {
        return network.forward(x);
    }
}
