/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.utils;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * Adapter that wraps an Env<float[], float[]> (e.g., PendulumEnv)
 * into an Env<Tensor, Tensor> for continuous control.
 */
@SuppressWarnings({"unchecked", "rawtypes"})
public class ContinuousTensorEnvWrapper implements Env<Tensor, Tensor> {

    private final Env<float[], float[]> env;
    private final int obsDim;
    private final int actionDim;
    private final Space obsSpace;
    private final Space actSpace;

    public ContinuousTensorEnvWrapper(Env<float[], float[]> env) {
        this.env = env;
        Space<?> obsS = env.getObservationSpace();
        if (obsS instanceof Box) {
            long[] shape = ((Box) obsS).getShape();
            int dim = 1;
            for (long s : shape) dim *= s;
            this.obsDim = dim;
        } else {
            this.obsDim = 1;
        }
        Space<?> actS = env.getActionSpace();
        if (actS instanceof Box) {
            this.actionDim = ((Box) actS).getDim();
        } else {
            this.actionDim = 1;
        }
        this.obsSpace = (Space) obsS;
        this.actSpace = (Space) actS;
    }

    @Override
    public ObsResult<Tensor> reset(int seed, Options options) {
        try {
            ObsResult<float[]> result = env.reset(seed, options);
            return new ObsResult<>(toTensor(result.observation()), result.info());
        } catch (Throwable t) {
            return new ObsResult<>(org.bytedeco.pytorch.global.torch.zeros(new long[]{obsDim}), new HashMap<>());
        }
    }

    @Override
    public StepResult<Tensor> step(Tensor action) {
        try {
            float[] actionArr = tensorToArray(action);
            StepResult<float[]> result = env.step(actionArr);
            return new StepResult<>(
                toTensor(result.observation()),
                result.reward(),
                result.terminated(),
                result.truncated(),
                result.info()
            );
        } catch (Throwable t) {
            return StepResult.terminated(toTensor(null), 0.0);
        }
    }

    private float[] tensorToArray(Tensor t) {
        if (t == null) return new float[actionDim];
        float[] arr = new float[actionDim];
        try {
            int n = actionDim;
            for (int i = 0; i < n; i++) {
                try {
                    arr[i] = Utils.tensorToFloat(t.select(0, i));
                } catch (Throwable e) {}
            }
        } catch (Throwable e) {
            try {
                int n = (int) t.size(0);
                if (n < actionDim) n = actionDim;
                for (int i = 0; i < n && i < actionDim; i++) {
                    try { arr[i] = Utils.tensorToFloat(t.select(0, i)); } catch (Throwable ex) {}
                }
            } catch (Throwable ex) {}
        }
        return arr;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    @Override
    public Space<Tensor> getObservationSpace() {
        return (Space<Tensor>) obsSpace;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    @Override
    public Space<Tensor> getActionSpace() {
        return (Space<Tensor>) actSpace;
    }

    @Override
    public Object render() {
        try { return env.render(); } catch (Throwable t) { return null; }
    }

    @Override
    public void close() {
        env.close();
    }

    private Tensor toTensor(float[] arr) {
        if (arr == null) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{obsDim});
        }
        try {
            return Utils.fromArray(arr);
        } catch (Throwable t) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{arr.length});
        }
    }

    public int getObsDim() { return obsDim; }
    public int getActionDim() { return actionDim; }
}