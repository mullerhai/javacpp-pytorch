/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's IQL config.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** IQL config (Implicit Q-Learning). */
public class IQLConfig extends BaseConfig {
    public String[] obs_keys;
    public String[] action_keys = new String[]{"actions"};
    public String actor_type = "gaussian";
    public String critic_type = "lstm_critic";
    public int[] critic_arch = new int[]{1024, 1024};
    public int[] actor_arch  = new int[]{1024, 1024};

    public float expectile_tau = 0.7f;
    public float beta = 3.0f;
    public float tau = 0.005f;
    public float discount = 0.99f;
    public float policy_weight_decay = 1.0e-4f;
    public int target_update_period = 1;
    public int critic_target_update_period = 2;
    public int n_critic_samples = 1;
    public float actor_log_std_min = -5.0f;
    public float actor_log_std_max = 2.0f;

    public int n_epochs = 200;
    public int n_steps_per_epoch = 1000;
    public int batch_size = 256;

    public IQLConfig() { algo_type = "iql"; }

    @Override public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "actor_type", "critic_type",
                             "expectile_tau", "beta", "tau",
                             "discount", "n_epochs", "batch_size");
    }
    @Override public void validate() {
        if (obs_keys == null) throw new IllegalArgumentException("obs_keys required");
    }
}