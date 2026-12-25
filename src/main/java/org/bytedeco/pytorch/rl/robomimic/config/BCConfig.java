/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's BCConfig.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/** BCConfig mirrors {@code robomimic/config/bc_config.py}. */
public class BCConfig extends BaseConfig {

    public String[] obs_keys;
    public String[] action_keys = new String[]{"actions"};
    public String[] goal_keys;

    public String actor_type = "gaussian";
    public String network_type = "mlp";
    public int[] network_arch = new int[]{1024, 1024};
    public int rnn_hidden_size = 1000;
    public int rnn_num_layers = 2;
    public float weight_decay = 0.0f;

    public int n_epochs = 600;
    public int n_steps_per_epoch = 100;
    public int batch_size = 100;
    public int num_demos = 75;

    public boolean get_action_noise = true;
    public boolean get_action_deterministic = false;
    public boolean use_actor_goal_conditioned = false;
    public boolean use_image_encoder = false;

    public int vae_latent_dim = 14;
    public int[] vae_encoder_layer_dims = new int[]{512, 256, 128};
    public int[] vae_decoder_layer_dims = new int[]{128, 256, 512};
    public int vae_beta = 1;
    public float kl_weight = 0.5f;

    public BCConfig() { algo_type = "bc"; }

    @Override
    public List<String> relevant_keys() {
        return Arrays.asList("obs_keys", "action_keys", "actor_type",
                             "network_type", "network_arch", "batch_size",
                             "n_epochs", "num_demos");
    }

    @Override
    public void validate() {
        if (obs_keys == null || obs_keys.length == 0) {
            throw new IllegalArgumentException("obs_keys required");
        }
        if (batch_size <= 0) throw new IllegalArgumentException("batch_size must be > 0");
        if (n_epochs <= 0)     throw new IllegalArgumentException("n_epochs must be > 0");
    }
}