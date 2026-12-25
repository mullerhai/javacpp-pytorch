/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.utils;

import java.util.function.Supplier;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Helper utility for creating VecEnv from a single environment.
 */
public final class VecEnvFactory {

    private VecEnvFactory() {}

    /**
     * Wrap an Env<Tensor, Tensor> in a single-env VecEnv (DummyVecEnv with 1 env).
     */
    public static VecEnv fromTensorEnv(Env<Tensor, Tensor> env) {
        Supplier<Env<Tensor, Tensor>>[] factories = new Supplier[1];
        factories[0] = () -> env;
        return new DummyVecEnv(factories);
    }

    /**
     * Wrap a TensorEnvWrapper in a VecEnv.
     */
    public static VecEnv fromDiscreteEnv(Env<float[], Integer> env) {
        TensorEnvWrapper wrapped = new TensorEnvWrapper(env);
        return fromTensorEnv(wrapped);
    }

    /**
     * Wrap a ContinuousTensorEnvWrapper in a VecEnv.
     */
    public static VecEnv fromContinuousEnv(Env<float[], float[]> env) {
        ContinuousTensorEnvWrapper wrapped = new ContinuousTensorEnvWrapper(env);
        return fromTensorEnv(wrapped);
    }
}