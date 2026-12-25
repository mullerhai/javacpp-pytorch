/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's IRIS config.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** IRIS config (transformer-based). */
public class IRISConfig extends BaseConfig {
    public String[] obs_keys;
    public int[] transformer_n_heads = new int[]{8, 8};
    public int transformer_n_layers = 6;
    public int transformer_emb_dim = 768;
    public int transformer_dropout_p = 1;
    public int token_chunk_size = 50;
    public int n_epochs = 200;
    public int batch_size = 64;

    public IRISConfig() { algo_type = "iris"; }

    @Override public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "transformer_emb_dim",
                             "transformer_n_layers", "n_epochs", "batch_size");
    }
    @Override public void validate() {
        if (obs_keys == null) throw new IllegalArgumentException("obs_keys required");
    }
}