/*
 * Copyright (C) 2024 torchMuller Project
 *
 * VAE variant of BC.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

/** VAE-BC variant. */
public final class BCVAEConfig extends BCConfig {
    public BCVAEConfig() {
        network_type = "vae";
        vae_latent_dim = 14;
        algo_type = "bc_vae";
    }
}