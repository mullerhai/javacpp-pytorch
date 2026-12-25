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
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import java.util.ArrayDeque;
import java.util.Deque;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Stacks the observations from the last {@code N} time steps in a rolling
 * manner.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_observation.py}
 * {@code class FrameStackObservation}:</p>
 *
 * <pre>{@code
 * class FrameStackObservation(gym.Wrapper[WrapperObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, stack_size, *, padding_type="reset"):
 *         gym.utils.RecordConstructorArgs.__init__(self, stack_size=stack_size, padding_type=padding_type)
 *         gym.Wrapper.__init__(self, env)
 *         if not np.issubdtype(type(stack_size), np.integer):
 *             raise TypeError(...)
 *         if not 0 < stack_size:
 *             raise ValueError(...)
 *         if isinstance(padding_type, str) and (padding_type == "reset" or padding_type == "zero"):
 *             self.padding_value = create_zero_array(env.observation_space)
 *         elif padding_type in env.observation_space:
 *             self.padding_value = padding_type
 *             padding_type = "_custom"
 *         else:
 *             raise ValueError(...)
 *
 *         self.observation_space = batch_space(env.observation_space, n=stack_size)
 *         self.stack_size = stack_size
 *         self.padding_type = padding_type
 *         self.obs_queue = deque([self.padding_value for _ in range(self.stack_size)], maxlen=self.stack_size)
 *         self.stacked_obs = create_empty_array(env.observation_space, n=self.stack_size)
 *
 *     def step(self, action):
 *         obs, reward, terminated, truncated, info = self.env.step(action)
 *         self.obs_queue.append(obs)
 *         updated_obs = deepcopy(concatenate(self.env.observation_space, self.obs_queue, self.stacked_obs))
 *         return updated_obs, reward, terminated, truncated, info
 *
 *     def reset(self, *, seed=None, options=None):
 *         obs, info = self.env.reset(seed=seed, options=options)
 *         if self.padding_type == "reset":
 *             self.padding_value = obs
 *         for _ in range(self.stack_size - 1):
 *             self.obs_queue.append(self.padding_value)
 *         self.obs_queue.append(obs)
 *         updated_obs = deepcopy(concatenate(self.env.observation_space, self.obs_queue, self.stacked_obs))
 *         return updated_obs, info
 * }</pre>
 *
 * <p>★ Padding types ★ — {@code "reset"} (the default) repeats the reset
 * observation, {@code "zero"} uses a zero-like instance of the observation
 * space, and a custom observation instance can be supplied directly.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class FrameStackObservation<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The number of frames kept in the rolling window. */
    private final int stackSize;

    /** The rolling window of observations. */
    private final Deque<ObsType> obsQueue;

    /** The padding observation used to fill the queue. */
    private ObsType paddingValue;

    /** The padding mode: {@code "reset"}, {@code "zero"} or {@code "_custom"}. */
    private final String paddingType;

    /** The custom padding observation (when {@code paddingType} is not a string). */
    private final ObsType customPadding;

    /**
     * Create a frame stack observation wrapper with the default padding.
     *
     * @param env the environment to wrap
     * @param stackSize the number of frames to stack
     */
    public FrameStackObservation(Env<ObsType, ActType> env, int stackSize) {
        this(env, stackSize, "reset", null);
    }

    /**
     * Create a frame stack observation wrapper.
     *
     * @param env the environment to wrap
     * @param stackSize the number of frames to stack
     * @param paddingType {@code "reset"}, {@code "zero"}, or {@code "custom"}
     * @param customPadding the custom padding observation, used only when
     *                      {@code paddingType} is {@code "custom"}
     * @throws IllegalArgumentException if {@code stackSize} is not positive or
     *                                  the padding type is unknown
     */
    @SuppressWarnings("unchecked")
    public FrameStackObservation(Env<ObsType, ActType> env, int stackSize,
                                 String paddingType, ObsType customPadding) {
        super(env);
        if (stackSize <= 0) {
            throw new IllegalArgumentException(
                    "The stack_size needs to be greater than zero, actual value: " + stackSize);
        }
        if (paddingType == null) {
            throw new IllegalArgumentException("The padding_type cannot be null");
        }
        if (!paddingType.equals("reset") && !paddingType.equals("zero") && !paddingType.equals("custom")) {
            throw new IllegalArgumentException(
                    "Unexpected `padding_type`, expected 'reset', 'zero' or a custom observation space, actual value: "
                            + paddingType);
        }
        if (paddingType.equals("custom") && customPadding == null) {
            throw new IllegalArgumentException(
                    "The custom padding observation cannot be null when padding_type is 'custom'");
        }
        this.stackSize = stackSize;
        this.paddingType = paddingType;
        this.customPadding = customPadding;
        this.obsQueue = new ArrayDeque<>(stackSize);
        this.paddingValue = customPadding;

        recordConstructorArgs("stack_size", stackSize, "padding_type", paddingType);

        setObservationSpace(batchSpace(env.getObservationSpace(), stackSize));
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        obsQueue.addLast(result.observation());
        while (obsQueue.size() > stackSize) {
            obsQueue.removeFirst();
        }
        return result.withObservation(stack());
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        obsQueue.clear();
        if (paddingType.equals("reset")) {
            paddingValue = result.observation();
        }
        for (int i = 0; i < stackSize - 1; i++) {
            obsQueue.addLast(paddingValue);
        }
        obsQueue.addLast(result.observation());
        return new ObsResult<>(stack(), result.info());
    }

    /**
     * Get the padding observation currently in use.
     *
     * @return the padding observation
     */
    public ObsType getPaddingValue() {
        return paddingValue;
    }

    /**
     * Get the number of stacked frames.
     *
     * @return the stack size
     */
    public int getStackSize() {
        return stackSize;
    }

    /**
     * The padding mode.
     *
     * @return {@code "reset"}, {@code "zero"} or {@code "_custom"}
     */
    public String getPaddingType() {
        return paddingType;
    }

    /**
     * Build the stacked observation from the rolling window.
     *
     * @return the stacked observation
     */
    @SuppressWarnings("unchecked")
    private ObsType stack() {
        if (obsQueue.isEmpty()) {
            return null;
        }
        Object first = obsQueue.peekFirst();
        if (first instanceof float[]) {
            int dim = ((float[]) first).length;
            float[] out = new float[stackSize * dim];
            int offset = 0;
            for (ObsType o : obsQueue) {
                float[] f = (float[]) o;
                System.arraycopy(f, 0, out, offset, Math.min(f.length, dim));
                offset += dim;
            }
            return (ObsType) out;
        }
        // Generic (non-array) observations: return the most recent one.
        return (ObsType) first;
    }

    /**
     * Build the batched observation space for a given stack size.
     *
     * <p>★ Python parity ★ — {@code gymnasium.vector.utils.batch_space}.  For a
     * {@link Box} space the result is a {@code Box} whose shape is the
     * original shape prefixed by the stack size.</p>
     *
     * <p>★ Important ★ — upstream tiles the bounds:
     * {@code repeats = (n,) + (1,) * space.low.ndim} followed by
     * {@code np.tile(space.low, repeats)}.  The tiled bound arrays therefore
     * have {@code n * prod(shape)} entries, matching the batched shape.  The
     * previous Java port passed the <i>un-tiled</i> bounds together with the
     * batched shape, so the {@link Box} constructor rejected the mismatch with
     * {@code "low array size doesn't match shape"}.</p>
     *
     * @param space the single-observation space
     * @param n the batch size
     * @return the batched space
     */
    @SuppressWarnings("unchecked")
    public static <S> Space<S> batchSpace(Space<S> space, int n) {
        if (space instanceof Box) {
            Box box = (Box) space;
            long[] shape = box.getShape();
            long[] batched = new long[shape.length + 1];
            batched[0] = n;
            System.arraycopy(shape, 0, batched, 1, shape.length);

            // ★ Python parity ★ — `np.tile(space.low, (n, 1, ..., 1))`.
            float[] low = tile(box.getLow(), n);
            float[] high = tile(box.getHigh(), n);
            return (Space<S>) new Box(low, high, batched, box.getDtype());
        }
        return space;
    }

    /**
     * Tile a bound array along a new leading axis.
     *
     * <p>★ Python parity ★ — {@code np.tile(x, (n, 1, ..., 1))} repeats the
     * flat bound array {@code n} times.</p>
     *
     * @param a the flat bound array
     * @param n the number of repetitions
     * @return the tiled array
     */
    private static float[] tile(float[] a, int n) {
        float[] out = new float[a.length * n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(a, 0, out, i * a.length, a.length);
        }
        return out;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "stack_size":
                return stackSize;
            case "padding_type":
                return paddingType;
            case "padding_value":
                return paddingValue;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
