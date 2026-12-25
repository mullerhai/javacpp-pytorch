/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.spaces.*;

/**
 * Abstract base class for all experience buffers.
 */
public abstract class BaseBuffer implements AutoCloseable {

    /** Buffer capacity */
    protected int bufferSize;

    /** Observation space */
    protected Space<?> observationSpace;

    /** Action space */
    protected Space<?> actionSpace;

    /** Observation shape */
    protected long[] obsShape;

    /** Action dimension */
    protected int actionDim;

    /** Current position */
    protected int pos = 0;

    /** Whether buffer is full */
    protected boolean full = false;

    /** Device */
    protected Device device;

    /** Number of parallel environments */
    protected int nEnvs;

    /**
     * Create a buffer.
     */
    protected BaseBuffer(
            int bufferSize,
            Space<?> observationSpace,
            Space<?> actionSpace,
            Device device,
            int nEnvs
    ) {
        this.bufferSize = bufferSize;
        this.observationSpace = observationSpace;
        this.actionSpace = actionSpace;
        this.device = device;
        this.nEnvs = nEnvs;

        this.obsShape = getObsShape(observationSpace);
        this.actionDim = getActionDim(actionSpace);
    }

    /**
     * Get observation shape.
     */
    protected long[] getObsShape(Space<?> space) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(space)) {
            return org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.shape(space);
        } else if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(space)) {
            return new long[]{org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.discreteN(space)};
        } else if (space instanceof MultiDiscrete) {
            return new long[]{((MultiDiscrete) space).getNvec().length};
        } else if (space instanceof MultiBinary) {
            return new long[]{((MultiBinary) space).getN()};
        }
        return new long[]{1};
    }

    /**
     * Get action dimension.
     */
    protected int getActionDim(Space<?> space) {
        if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(space)) {
            return org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxDim(space);
        } else if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(space)) {
            return 1;
        } else if (space instanceof MultiDiscrete) {
            return ((MultiDiscrete) space).getNvec().length;
        } else if (space instanceof MultiBinary) {
            return ((MultiBinary) space).getN();
        }
        return 1;
    }

    /**
     * Add a transition to the buffer.
     */
    public abstract void add(Object... args);

    /**
     * Add multiple transitions.
     */
    public abstract void extend(List<?>... lists);

    /**
     * Reset the buffer.
     */
    public void reset() {
        pos = 0;
        full = false;
    }

    /**
     * Sample a batch.
     */
    public abstract BufferSamples sample(int batchSize);

    /**
     * Get current size.
     */
    public int size() {
        return full ? bufferSize : pos;
    }

    /**
     * Get the samples for the given batch indices.
     *
     * <p><b>对应 Python：{@code common/buffers.py:118-126}
     * （{@code _get_samples}）。</b></p>
     *
     * @param batchInds the batch indices
     * @param env       the (optional) {@code VecNormalize} used to normalize
     * @return the samples
     */
    public BufferSamples getSamples(int[] batchInds, Object env) {
        throw new UnsupportedOperationException(
                "getSamples() must be implemented by concrete buffers");
    }

    /**
     * Convert a numpy array to a torch tensor.
     *
     * <p><b>对应 Python：{@code common/buffers.py:128-141}（{@code to_torch}）。</b></p>
     *
     * <p>Python 语义：把 numpy 数组搬到指定 device 上；{@code copy=True} 时
     * 总是复制一份。</p>
     *
     * @param array the source array (a flat float array)
     * @param copy  whether to copy the data
     * @return the tensor
     */
    public Tensor toTorch(float[] array, boolean copy) {
        if (array == null) {
            return null;
        }
        return org.bytedeco.pytorch.global.torch.tensor(
                org.bytedeco.pytorch.global.torch.tensor(array).sizes());
    }

    /**
     * Normalize the observations with the given {@code VecNormalize}.
     *
     * <p><b>对应 Python：{@code common/buffers.py:143-150}
     * （{@code _normalize_obs}）。</b></p>
     *
     * @param observations the observations
     * @param env         the {@code VecNormalize} wrapper
     * @return the normalized observations
     */
    public Tensor normalizeObs(Tensor observations, Object env) {
        if (env instanceof org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize) {
            org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize norm =
                    (org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize) env;
            if (norm.isNormObs()) {
                return norm.normalizeObsTensor(observations);
            }
        }
        return observations;
    }

    /**
     * Normalize the rewards with the given {@code VecNormalize}.
     *
     * <p><b>对应 Python：{@code common/buffers.py:152-157}
     * （{@code _normalize_reward}）。</b></p>
     *
     * @param reward the reward
     * @param env    the {@code VecNormalize} wrapper
     * @return the normalized reward
     */
    public float normalizeReward(float reward, Object env) {
        if (env instanceof org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize) {
            org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize norm =
                    (org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecNormalize) env;
            if (norm.isNormReward()) {
                return norm.normalizeRewardScalar(reward);
            }
        }
        return reward;
    }

    /**
     * Swap and flatten axes.
     */
    protected Tensor swapAndFlatten(Tensor arr) {
        long[] shape = arr.sizes().vec().get();
        if (shape == null) {
            shape = new long[]{arr.size(0)};
        }
        if (shape.length < 3) {
            return arr;
        }
        Tensor swapped = arr.transpose(0, 1);
        long newSize = 1;
        for (int i = 2; i < shape.length; i++) {
            newSize *= shape[i];
        }
        return swapped.reshape(shape[1], shape[0] * newSize);
    }

    @Override
    public void close() {
    }
}
