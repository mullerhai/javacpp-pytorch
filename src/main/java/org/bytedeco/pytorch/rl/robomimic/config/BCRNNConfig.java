/*
 * Copyright (C) 2024 torchMuller Project
 *
 * RNN variant of BC.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

/** RNN variant of BC. */
public final class BCRNNConfig extends BCConfig {
    public BCRNNConfig() {
        network_type = "rnn";
        rnn_hidden_size = 1000;
        rnn_num_layers = 2;
        algo_type = "bc_rnn";
    }
}