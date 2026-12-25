/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's TD3_BC configuration.
 * Based on: https://arxiv.org/abs/1812.02900
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.Arrays;
import java.util.List;

/**
 * TD3_BC Configuration.
 *
 * <p>
 * Configuration for the TD3-BC (Twin Delayed DDPG with Behavior Cloning) algorithm.
 * Based on the paper "Combining Policy-Based and Value-Based Reinforcement Learning
 * Using Trust Region Methods" (Fujimoto et al., 2018).
 *
 * <h2>Key Parameters</h2>
 *
 * <ul>
 *   <li>actor_layer_dims: Architecture for the policy network</li>
 *   <li>critic_layer_dims: Architecture for the Q-network</li>
 *   <li>gamma: Discount factor</li>
 *   <li>tau: Target network soft update rate</li>
 *   <li>bc_alpha: Behavior cloning regularization weight</li>
 *   <li>policy_delay: Delayed policy updates (TD3 style)</li>
 * </ul>
 *
 * @see <a href="https://arxiv.org/abs/1812.02900">TD3-BC Paper</a>
 */
public class TD3_BCConfig extends BaseConfig {

    /** Observation keys to use */
    public String[] obs_keys = new String[]{"obs"};

    /** Action keys to use */
    public String[] action_keys = new String[]{"actions"};

    /** Goal keys to use */
    public String[] goal_keys = new String[]{};

    // ========== Network Architecture ==========

    /** Actor (policy) network layer dimensions */
    public int[] actor_layer_dims = new int[]{256, 256, 256};

    /** Critic (Q-network) layer dimensions */
    public int[] critic_layer_dims = new int[]{256, 256, 256};

    /** Observation encoder layer dimensions (for image observations) */
    public int[] obs_encoder_layer_dims = new int[]{1024, 512};

    // ========== Algorithm Hyperparameters ==========

    /** Discount factor */
    public double gamma = 0.99;

    /** Target network soft update rate (tau) */
    public double tau = 0.005;

    /** Behavior cloning regularization weight (alpha) */
    public double bc_alpha = 2.5;

    /** Target policy noise standard deviation */
    public double policy_noise = 0.2;

    /** Target policy noise clipping range */
    public double noise_clip = 0.5;

    /** Policy update delay (TD3 style) */
    public int policy_delay = 2;

    /** Exploration noise standard deviation */
    public double exploration_noise = 0.1;

    // ========== Training Parameters ==========

    /** Number of training epochs */
    public int n_epochs = 1000;

    /** Number of training steps per epoch */
    public int n_steps_per_epoch = 1000;

    /** Batch size */
    public int batch_size = 256;

    /** Number of demonstrations to use */
    public int num_demos = 1000;

    // ========== Optimizer Parameters ==========

    /** Actor learning rate */
    public double actor_lr = 3e-4;

    /** Critic learning rate */
    public double critic_lr = 3e-4;

    /** Weight decay for optimizers */
    public double weight_decay = 0.0;

    /** Learning rate schedule */
    public String lr_schedule = "constant";

    /** Steps before starting updates */
    public int learning_starts = 1000;

    // ========== Model Parameters ==========

    /** Whether to use image observations */
    public boolean use_image = false;

    /** Image encoder type */
    public String encoder_type = "conv";

    /** RNN hidden size (for recurrent policies) */
    public int rnn_hidden_size = 100;

    /** Number of RNN layers */
    public int rnn_num_layers = 2;

    /** Action noise type */
    public String action_noise_type = "gaussian";

    /** Clip actions to valid range */
    public boolean clip_actions = true;

    /** Clip action lower bound */
    public double clip_action_low = -1.0;

    /** Clip action upper bound */
    public double clip_action_high = 1.0;

    /** Normalize observations */
    public boolean normalize_obs = true;

    /** Normalize actions */
    public boolean normalize_actions = false;

    /** Use HER (Hindsight Experience Replay) */
    public boolean use_her = false;

    /** HER goal sampling strategy */
    public String her_k = "future";

    /** Number of HER goals to sample */
    public int her_goals = 4;

    /**
     * Default constructor with algorithm type.
     */
    public TD3_BCConfig() {
        algo_type = "td3_bc";
    }

    @Override
    public List<String> relevant_keys() {
        return Arrays.asList(
            "obs_keys", "action_keys", "goal_keys",
            "actor_layer_dims", "critic_layer_dims",
            "gamma", "tau", "bc_alpha",
            "policy_delay", "batch_size", "n_epochs",
            "actor_lr", "critic_lr"
        );
    }

    @Override
    public void validate() {
        if (obs_keys == null || obs_keys.length == 0) {
            throw new IllegalArgumentException("obs_keys required");
        }

        if (actor_layer_dims == null || actor_layer_dims.length == 0) {
            throw new IllegalArgumentException("actor_layer_dims required");
        }

        if (critic_layer_dims == null || critic_layer_dims.length == 0) {
            throw new IllegalArgumentException("critic_layer_dims required");
        }

        if (gamma < 0 || gamma > 1) {
            throw new IllegalArgumentException("gamma must be in [0, 1]");
        }

        if (tau <= 0 || tau > 1) {
            throw new IllegalArgumentException("tau must be in (0, 1]");
        }

        if (bc_alpha < 0) {
            throw new IllegalArgumentException("bc_alpha must be >= 0");
        }

        if (policy_delay < 1) {
            throw new IllegalArgumentException("policy_delay must be >= 1");
        }

        if (batch_size <= 0) {
            throw new IllegalArgumentException("batch_size must be > 0");
        }

        if (n_epochs <= 0) {
            throw new IllegalArgumentException("n_epochs must be > 0");
        }

        if (actor_lr <= 0) {
            throw new IllegalArgumentException("actor_lr must be > 0");
        }

        if (critic_lr <= 0) {
            throw new IllegalArgumentException("critic_lr must be > 0");
        }
    }

    @Override
    public TD3_BCConfig clone() {
        TD3_BCConfig copy = new TD3_BCConfig();
        copy.algo_type = this.algo_type;
        copy.obs_keys = this.obs_keys.clone();
        copy.action_keys = this.action_keys.clone();
        copy.goal_keys = this.goal_keys.clone();
        copy.actor_layer_dims = this.actor_layer_dims.clone();
        copy.critic_layer_dims = this.critic_layer_dims.clone();
        copy.obs_encoder_layer_dims = this.obs_encoder_layer_dims.clone();
        copy.gamma = this.gamma;
        copy.tau = this.tau;
        copy.bc_alpha = this.bc_alpha;
        copy.policy_noise = this.policy_noise;
        copy.noise_clip = this.noise_clip;
        copy.policy_delay = this.policy_delay;
        copy.exploration_noise = this.exploration_noise;
        copy.n_epochs = this.n_epochs;
        copy.n_steps_per_epoch = this.n_steps_per_epoch;
        copy.batch_size = this.batch_size;
        copy.num_demos = this.num_demos;
        copy.actor_lr = this.actor_lr;
        copy.critic_lr = this.critic_lr;
        copy.weight_decay = this.weight_decay;
        copy.lr_schedule = this.lr_schedule;
        copy.learning_starts = this.learning_starts;
        copy.use_image = this.use_image;
        copy.encoder_type = this.encoder_type;
        copy.rnn_hidden_size = this.rnn_hidden_size;
        copy.rnn_num_layers = this.rnn_num_layers;
        copy.action_noise_type = this.action_noise_type;
        copy.clip_actions = this.clip_actions;
        copy.clip_action_low = this.clip_action_low;
        copy.clip_action_high = this.clip_action_high;
        copy.normalize_obs = this.normalize_obs;
        copy.normalize_actions = this.normalize_actions;
        copy.use_her = this.use_her;
        copy.her_k = this.her_k;
        copy.her_goals = this.her_goals;
        return copy;
    }

    @Override
    public String toString() {
        return String.format(
            "TD3_BCConfig(actor_dims=%s, critic_dims=%s, gamma=%.2f, tau=%.4f, " +
            "bc_alpha=%.2f, policy_delay=%d, batch_size=%d, n_epochs=%d)",
            Arrays.toString(actor_layer_dims),
            Arrays.toString(critic_layer_dims),
            gamma, tau, bc_alpha, policy_delay, batch_size, n_epochs
        );
    }
}
