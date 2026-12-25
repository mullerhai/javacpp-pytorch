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
 * Reshapes array-based observations to a specified shape.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class ReshapeObservation}:</p>
 *
 * <pre>{@code
 * class ReshapeObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, shape):
 *         if not isinstance(env.observation_space, spaces.Box):
 *             raise TypeError(...)
 *         if not all(x > 0 or x == -1 for x in shape):
 *             raise ValueError(...)
 *         if shape.count(-1) > 1:
 *             raise ValueError(...)
 *         original_size = int(np.prod(env.observation_space.shape))
 *         new_shape = tuple(int(x) for x in shape)
 *         if -1 in new_shape:
 *             known_size = int(np.prod([x for x in new_shape if x != -1]))
 *             if original_size % known_size == 0:
 *                 new_shape = tuple(original_size // known_size if x == -1 else x for x in new_shape)
 *             else:
 *                 raise ValueError(...)
 *         if int(np.prod(new_shape)) != original_size:
 *             raise ValueError(...)
 *         new_observation_space = spaces.Box(low=np.reshape(np.ravel(env.observation_space.low), new_shape),
 *                                           high=np.reshape(np.ravel(env.observation_space.high), new_shape),
 *                                           shape=new_shape, dtype=env.observation_space.dtype)
 *         TransformObservation.__init__(self, env=env, func=lambda obs: np.reshape(obs, new_shape),
 *                                      observation_space=new_observation_space)
 * }</pre>
 *
 * <p>★ Key behaviour ★ — a single dimension may be {@code -1}, in which case
 * its size is inferred from the original observation's total size.  The
 * observation's flat data is <i>not</i> reordered: only the shape metadata
 * changes.</p>
 *
 * @param <ActType> the action type
 */
public class ReshapeObservation<ActType> extends TransformObservation<float[], ActType, float[]> {

    /** The resolved shape of the observation. */
    private final long[] newShape;

    /**
     * Create a reshape observation wrapper.
     *
     * @param env the environment to wrap
     * @param shape the new shape; at most one element may be {@code -1}
     * @throws IllegalArgumentException if the observation space is not a
     *                                  {@link Box}, if more than one element is
     *                                  {@code -1}, or if the total size does not
     *                                  match
     */
    @SuppressWarnings("unchecked")
    public ReshapeObservation(Env<?, ActType> env, long[] shape) {
        super((Env<float[], ActType>) env, o -> null, (Space<float[]>) null);
        if (!(env.getObservationSpace() instanceof Box)) {
            throw new IllegalArgumentException("ReshapeObservation requires a Box observation space, got "
                    + env.getObservationSpace().getClass().getSimpleName());
        }
        Box obsSpace = (Box) env.getObservationSpace();
        int minusOne = 0;
        for (long s : shape) {
            if (s == -1) {
                minusOne++;
            } else if (s <= 0) {
                throw new IllegalArgumentException(
                        "ReshapeObservation requires shape elements to be greater than 0 or -1, got "
                                + java.util.Arrays.toString(shape));
            }
        }
        if (minusOne > 1) {
            throw new IllegalArgumentException(
                    "ReshapeObservation requires at most one shape element to be -1, got "
                            + java.util.Arrays.toString(shape));
        }

        long originalSize = 1;
        for (long s : obsSpace.getShape()) {
            originalSize *= s;
        }
        long[] resolved = shape.clone();
        if (minusOne == 1) {
            long known = 1;
            for (long s : resolved) {
                if (s != -1) {
                    known *= s;
                }
            }
            if (known == 0 || originalSize % known != 0) {
                throw new IllegalArgumentException("ReshapeObservation cannot infer the -1 dimension of the new shape, "
                        + "the original size (" + originalSize + ") is not divisible by the product of the other dimensions ("
                        + known + ")");
            }
            for (int i = 0; i < resolved.length; i++) {
                if (resolved[i] == -1) {
                    resolved[i] = originalSize / known;
                }
            }
        }
        long newSize = 1;
        for (long s : resolved) {
            newSize *= s;
        }
        if (newSize != originalSize) {
            throw new IllegalArgumentException("ReshapeObservation requires the product of the new shape to match "
                    + "the original shape, original shape: " + java.util.Arrays.toString(obsSpace.getShape())
                    + ", new shape: " + java.util.Arrays.toString(shape));
        }
        this.newShape = resolved;

        float[] low = reshape(obsSpace.getLow(), resolved);
        float[] high = reshape(obsSpace.getHigh(), resolved);
        setObservationSpace(new Box(low, high, resolved, obsSpace.getDtype()));
    }

    @Override
    public float[] observation(float[] observation) {
        // The flat data is unchanged — only the advertised shape differs.
        return observation;
    }

    /**
     * The resolved shape of the observation.
     *
     * @return the shape
     */
    public long[] getNewShape() {
        return newShape.clone();
    }

    /**
     * Reshape a flat bound array into a new shape.
     *
     * <p>Since the Java port stores the bounds as a flat array, the "reshape"
     * is a no-op on the data; the shape metadata is carried by the space.</p>
     *
     * @param values the flat values
     * @param shape the target shape
     * @return the values (unchanged)
     */
    private static float[] reshape(float[] values, long[] shape) {
        return values.clone();
    }
}
