/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's CQL config.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** CQL config (Conservative Q-Learning). */
public class CQLConfig extends BaseConfig {
    public String[] obs_keys;
    public String[] action_keys = new String[]{"actions"};
    public int[] critic_arch = new int[]{1024, 1024};
    public int[] actor_arch  = new int[]{1024, 1024};
    public float cql_weight = 5.0f;
    public float cql_alpha = 10.0f;
    public float cql_n_samples = 10;
    public float tau = 0.005f;
    public float discount = 0.99f;
    public int target_update_period = 1;
    public float actor_log_std_min = -5.0f;
    public float actor_log_std_max = 2.0f;
    public int n_epochs = 200;
    public int n_steps_per_epoch = 1000;
    public int batch_size = 256;

    public CQLConfig() { algo_type = "cql"; }

    @Override public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "cql_weight", "cql_alpha",
                             "tau", "discount", "n_epochs", "batch_size");
    }
    @Override public void validate() {
        if (obs_keys == null) throw new IllegalArgumentException("obs_keys required");
    }
}