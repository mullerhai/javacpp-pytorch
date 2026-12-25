/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's HBC config.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** HBC config (Hierarchical Behavior Cloning). */
public class HBCConfig extends BaseConfig {
    public String[] obs_keys;
    public int[] high_actor_arch = new int[]{1024, 1024};
    public int[] low_actor_arch  = new int[]{1024, 1024};
    public int subgoal_dim = 10;
    public int horizon = 10;
    public int n_epochs = 200;
    public int n_steps_per_epoch = 1000;
    public int batch_size = 256;

    public HBCConfig() { algo_type = "hbc"; }

    @Override public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "subgoal_dim", "horizon",
                             "n_epochs", "batch_size");
    }
    @Override public void validate() {
        if (obs_keys == null) throw new IllegalArgumentException("obs_keys required");
    }
}