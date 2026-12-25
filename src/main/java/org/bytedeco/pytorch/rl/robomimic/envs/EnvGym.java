/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.envs.env_gym.EnvGym.
 */
package org.bytedeco.pytorch.rl.robomimic.envs;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Pure-Java port of robomimic.envs.env_gym.EnvGym. Wraps a gymnasium
 * Env (with array-style observations and integer actions) and adapts
 * to robomimic's dict-obs / double-action interface.
 */
public class EnvGym extends EnvBase {

    private final Env<float[], Integer> gym;
    private final String[] obsKeysArr;
    private final int obsDim;
    private final int actionDim;

    public EnvGym(Env<float[], Integer> gym, String[] obsKeys,
                  int obsDim, int actionDim) {
        this.gym = gym;
        this.obsKeysArr = (obsKeys != null && obsKeys.length > 0)
            ? obsKeys : new String[]{"obs"};
        this.obsDim = obsDim;
        this.actionDim = actionDim;
        this.name = "EnvGym";
    }

    @Override
    public Map<String, Object> reset(int seed, Options options) {
        ObsResult<float[]> r = gym.reset(seed, options);
        currentObs = new HashMap<>();
        currentObs.put(obsKeysArr[0], toDouble(r.observation()));
        return currentObs;
    }

    @Override
    public Map<String, Double> step(double[] action) {
        // Round to nearest valid action (assume Discrete small).
        int a = (int) Math.round(action[0]);
        a = Math.max(0, Math.min(actionDim - 1, a));
        StepResult<float[]> r = gym.step(a);
        currentObs.put(obsKeysArr[0], toDouble(r.observation()));
        Map<String, Double> out = new HashMap<>();
        out.put("reward", r.reward());
        out.put("terminated", r.terminated() ? 1.0 : 0.0);
        out.put("truncated",  r.truncated()  ? 1.0 : 0.0);
        return out;
    }

    @Override public int actionDim() { return actionDim; }
    @Override public int obsDim() { return obsDim; }

    public Env<float[], Integer> getGym() { return gym; }

    private static double[] toDouble(float[] v) {
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) out[i] = v[i];
        return out;
    }
}