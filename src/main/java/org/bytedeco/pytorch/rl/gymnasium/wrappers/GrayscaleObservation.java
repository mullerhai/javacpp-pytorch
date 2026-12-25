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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Converts an image observation computed by {@code reset} and {@code step}
 * from RGB to grayscale.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class GrayscaleObservation}:</p>
 *
 * <pre>{@code
 * class GrayscaleObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, keep_dim=False):
 *         if not isinstance(env.observation_space, spaces.Box):
 *             raise TypeError(...)
 *         if len(env.observation_space.shape) != 3 or env.observation_space.shape[-1] != 3:
 *             raise ValueError(...)
 *         if not (np.all(env.observation_space.low == 0) and np.all(env.observation_space.high == 255)
 *                 and env.observation_space.dtype == np.uint8):
 *             raise ValueError("GrayscaleObservation requires observation bounds 0 to 255 and dtype uint8")
 *         self.keep_dim = keep_dim
 *         if keep_dim:
 *             new_observation_space = spaces.Box(low=0, high=255, shape=env.observation_space.shape[:2] + (1,), dtype=np.uint8)
 *             TransformObservation.__init__(self, env=env,
 *                 func=lambda obs: np.expand_dims(
 *                     np.sum(np.multiply(obs, np.array([0.2125, 0.7154, 0.0721])), axis=-1).astype(np.uint8),
 *                     axis=-1),
 *                 observation_space=new_observation_space)
 *         else:
 *             new_observation_space = spaces.Box(low=0, high=255, shape=env.observation_space.shape[:2], dtype=np.uint8)
 *             TransformObservation.__init__(self, env=env,
 *                 func=lambda obs: np.sum(np.multiply(obs, np.array([0.2125, 0.7154, 0.0721])), axis=-1).astype(np.uint8),
 *                 observation_space=new_observation_space)
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the luminance weights are the sRGB ones
 * ({@code 0.2125, 0.7154, 0.0721}) and the sum is <b>truncated</b> to
 * {@code uint8} afterwards, <i>not</i> before.  This ordering matters: it is
 * what makes the Java output bit-identical to Python's.</p>
 *
 * @param <ActType> the action type
 */
public class GrayscaleObservation<ActType> extends TransformObservation<float[], ActType, float[]> {

    /** The sRGB luminance weights. */
    private static final float[] WEIGHTS = {0.2125f, 0.7154f, 0.0721f};

    /** Whether the channel dimension is kept. */
    private final boolean keepDim;

    /**
     * Create a grayscale observation wrapper.
     *
     * @param env the environment to wrap
     * @param keepDim if {@code true}, the channel dimension is kept
     * @throws IllegalArgumentException if the observation space is not an
     *                                  RGB {@code uint8} image
     */
    @SuppressWarnings("unchecked")
    public GrayscaleObservation(Env<?, ActType> env, boolean keepDim) {
        super((Env<float[], ActType>) env, o -> null, (Space<float[]>) null);
        if (!(env.getObservationSpace() instanceof Box)) {
            throw new IllegalArgumentException("GrayscaleObservation requires a Box observation space, got "
                    + env.getObservationSpace().getClass().getSimpleName());
        }
        Box obsSpace = (Box) env.getObservationSpace();
        long[] shape = obsSpace.getShape();
        if (shape.length != 3 || shape[shape.length - 1] != 3) {
            throw new IllegalArgumentException(
                    "GrayscaleObservation requires an image with 3 channels, got shape " + java.util.Arrays.toString(shape));
        }
        if (!allEqual(obsSpace.getLow(), 0f) || !allEqual(obsSpace.getHigh(), 255f)) {
            throw new IllegalArgumentException(
                    "GrayscaleObservation requires observation bounds 0 to 255 and dtype uint8");
        }
        this.keepDim = keepDim;

        long[] newShape = keepDim
                ? new long[]{shape[0], shape[1], 1}
                : new long[]{shape[0], shape[1]};
        setObservationSpace(new Box(0f, 255f, newShape, obsSpace.getDtype()));
    }

    /**
     * Create a grayscale observation wrapper without keeping the channel.
     *
     * @param env the environment to wrap
     */
    public GrayscaleObservation(Env<?, ActType> env) {
        this(env, false);
    }

    @Override
    public float[] observation(float[] observation) {
        if (observation == null) {
            return null;
        }
        Box space = (Box) getObservationSpace();
        long[] shape = space.getShape();
        int height = (int) shape[0];
        int width = (int) shape[1];
        int pixels = height * width;
        float[] out = new float[keepDim ? pixels : pixels];
        for (int p = 0; p < pixels; p++) {
            float r = observation[p * 3];
            float g = observation[p * 3 + 1];
            float b = observation[p * 3 + 2];
            // Truncate towards zero, like NumPy's `.astype(np.uint8)`.
            float sum = r * WEIGHTS[0] + g * WEIGHTS[1] + b * WEIGHTS[2];
            out[p] = (float) (int) sum;
        }
        return out;
    }

    /**
     * Whether the channel dimension is kept.
     *
     * @return {@code true} if the channel dimension is kept
     */
    public boolean isKeepDim() {
        return keepDim;
    }

    /**
     * Whether every element of an array equals a value.
     *
     * @param values the array
     * @param value the value
     * @return {@code true} if all elements match
     */
    private static boolean allEqual(float[] values, float value) {
        for (float v : values) {
            if (v != value) {
                return false;
            }
        }
        return true;
    }
}
