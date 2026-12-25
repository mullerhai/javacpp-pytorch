/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.envs.env_base.EnvBase.
 */
package org.bytedeco.pytorch.rl.robomimic.envs;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.robomimic.utils.ObsUtils;

/**
 * Pure-Java port of robomimic.envs.env_base.EnvBase.
 *
 * Wraps a generic gymnasium-style Env and adapts its API to the
 * dict-observation interface expected by robomimic algorithms.
 */
public abstract class EnvBase {

    public String name = "EnvBase";
    public Map<String, Object> currentObs;
    public double[] currentAction;
    public List<String> obsKeys = new ArrayList<>();

    public abstract Map<String, Object> reset(int seed, Options options);
    public abstract Map<String, Double> step(double[] action);
    public abstract int actionDim();
    public abstract int obsDim();

    /** Combined "step" that returns dict observation + reward + done. */
    public StepBundle stepBundle(double[] action) {
        Map<String, Double> result = step(action);
        return new StepBundle(
            currentObs,
            result.getOrDefault("reward", 0.0),
            result.getOrDefault("terminated", 0.0) > 0.5,
            result.getOrDefault("truncated", 0.0) > 0.5);
    }

    public double[] getFlatObs() {
        return ObsUtils.dictToFlat(currentObs, obsKeys);
    }

    /** Helper to package a single step result. */
    public static final class StepBundle {
        public final Map<String, Object> obs;
        public final double reward;
        public final boolean terminated;
        public final boolean truncated;
        public StepBundle(Map<String, Object> obs, double reward,
                          boolean terminated, boolean truncated) {
            this.obs = obs; this.reward = reward;
            this.terminated = terminated; this.truncated = truncated;
        }
    }

    /** Build an empty obs dict with the requested keys set to zeros. */
    protected Map<String, Object> emptyObsFor(List<String> keys, int dim) {
        Map<String, Object> out = new HashMap<>();
        for (String k : keys) out.put(k, new double[dim]);
        return out;
    }
}