/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's config registry.
 */
package org.bytedeco.pytorch.rl.robomimic.config;

import java.util.HashMap;
import java.util.Map;
import java.util.function.Supplier;

/**
 * Algorithmic config registry. Maps algo-name -> {@code BaseConfig}
 * factory, used to instantiate configs by algorithm key.
 */
public final class ConfigRegistry {

    private static final Map<String, Supplier<BaseConfig>> MAP = new HashMap<>();
    static {
        MAP.put("bc",     BCConfig::new);
        MAP.put("bc_rnn", BCRNNConfig::new);
        MAP.put("bc_vae", BCVAEConfig::new);
        MAP.put("bcq",    BCQConfig::new);
        MAP.put("cql",    CQLConfig::new);
        MAP.put("iql",    IQLConfig::new);
        MAP.put("hbc",    HBCConfig::new);
        MAP.put("iris",   IRISConfig::new);
        MAP.put("gl",     GLConfig::new);
    }

    public static BaseConfig create(String algoName) {
        Supplier<BaseConfig> s = MAP.get(algoName);
        if (s == null) throw new IllegalArgumentException("Unknown algo: " + algoName);
        return s.get();
    }

    public static java.util.Set<String> registered() { return MAP.keySet(); }

    public static void register(String name, Supplier<BaseConfig> factory) {
        MAP.put(name, factory);
    }

    private ConfigRegistry() {}
}