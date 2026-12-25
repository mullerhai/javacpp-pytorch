/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's GL config.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** GL config (Generative Latent trajectory). */
public class GLConfig extends BaseConfig {
    public String[] obs_keys;
    public int[] latent_arch = new int[]{128, 128};
    public int latent_dim = 32;
    public int n_epochs = 200;
    public int batch_size = 64;

    public GLConfig() { algo_type = "gl"; }

    @Override public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "latent_dim", "n_epochs", "batch_size");
    }
    @Override public void validate() {
        if (obs_keys == null) throw new IllegalArgumentException("obs_keys required");
    }
}