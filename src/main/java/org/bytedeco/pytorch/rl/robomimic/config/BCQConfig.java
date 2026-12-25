/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's BCQ config.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** BCQ config (Batch-Constrained Q-Learning). */
public class BCQConfig extends BaseConfig {
    public String[] obs_keys;
    public String[] action_keys = new String[]{"actions"};
    public int[] critic_arch = new int[]{1024, 1024};
    public int[] actor_arch  = new int[]{1024, 1024};
    public float tau = 0.005f;
    public float discount = 0.99f;
    public float phi = 0.05f;
    public int n_perturbed_samples = 100;
    public int n_epochs = 200;
    public int n_steps_per_epoch = 1000;
    public int batch_size = 256;

    public BCQConfig() { algo_type = "bcq"; }

    @Override public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "tau", "discount", "phi",
                             "n_epochs", "batch_size");
    }
    @Override public void validate() {
        if (obs_keys == null) throw new IllegalArgumentException("obs_keys required");
    }
}