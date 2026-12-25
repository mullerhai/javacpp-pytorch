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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Modifies the dtype of an observation array to a specified dtype.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class DtypeObservation}:</p>
 *
 * <pre>{@code
 * class DtypeObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, dtype):
 *         if not isinstance(env.observation_space, (spaces.Box, spaces.Discrete, spaces.MultiDiscrete, spaces.MultiBinary)):
 *             raise TypeError(...)
 *         if isinstance(env.observation_space, spaces.Box):
 *             new_observation_space = spaces.Box(low=..., high=..., shape=..., dtype=self.dtype)
 *         elif isinstance(env.observation_space, spaces.Discrete):
 *             new_observation_space = spaces.Box(low=env.observation_space.start,
 *                                                high=env.observation_space.start + env.observation_space.n - 1,
 *                                                shape=(), dtype=self.dtype)
 *         elif isinstance(env.observation_space, spaces.MultiDiscrete):
 *             new_observation_space = spaces.MultiDiscrete(env.observation_space.nvec, dtype=dtype, start=env.observation_space.start)
 *         elif isinstance(env.observation_space, spaces.MultiBinary):
 *             new_observation_space = spaces.Box(low=0, high=1, shape=env.observation_space.shape, dtype=self.dtype)
 *         TransformObservation.__init__(self, env=env,
 *                                      func=lambda obs: new_observation_space.dtype.type(obs),
 *                                      observation_space=new_observation_space)
 * }</pre>
 *
 * <p>★ Key behaviour ★ — a {@code Discrete} observation space becomes a
 * scalar-shaped {@code Box} (not a {@code Discrete}), because the values
 * themselves are cast to the new dtype rather than being re-indexed.</p>
 *
 * @param <ActType> the action type
 */
public class DtypeObservation<ActType> extends TransformObservation<Object, ActType, Object> {

    /** The new dtype of the observation. */
    private final String dtype;

    /**
     * Create a dtype observation wrapper.
     *
     * @param env the environment to wrap
     * @param dtype the new dtype of the observation, e.g. {@code "float32"}
     * @throws IllegalArgumentException if the observation space is not a
     *                                  {@link Box}, {@link Discrete},
     *                                  {@link MultiDiscrete} or {@link MultiBinary}
     */
    @SuppressWarnings("unchecked")
    public DtypeObservation(Env<?, ActType> env, String dtype) {
        super((Env<Object, ActType>) env, o -> null, (Space<Object>) null);
        this.dtype = dtype;
        Space<?> obsSpace = env.getObservationSpace();
        Space<?> newSpace;
        if (obsSpace instanceof Box) {
            Box box = (Box) obsSpace;
            newSpace = new Box(box.getLow(), box.getHigh(), box.getShape(), dtype);
        } else if (obsSpace instanceof Discrete) {
            Discrete d = (Discrete) obsSpace;
            newSpace = new Box(d.getStart(), d.getStart() + d.getN() - 1, new long[]{}, dtype);
        } else if (obsSpace instanceof MultiDiscrete) {
            MultiDiscrete md = (MultiDiscrete) obsSpace;
            newSpace = new MultiDiscrete(md.getNvec(), md.getStartvec());
            ((MultiDiscrete) newSpace).setDtype(dtype);
        } else if (obsSpace instanceof MultiBinary) {
            MultiBinary mb = (MultiBinary) obsSpace;
            newSpace = new Box(0f, 1f, mb.getShape(), dtype);
        } else {
            throw new IllegalArgumentException(
                    "DtypeObservation requires a Box, Discrete, MultiDiscrete, or MultiBinary space, got "
                            + obsSpace.getClass().getSimpleName());
        }
        setObservationSpace((Space<Object>) newSpace);
    }

    @Override
    public Object observation(Object observation) {
        return cast(observation);
    }

    /**
     * Cast an observation to the wrapper's dtype.
     *
     * @param value the observation
     * @return the cast observation
     */
    private Object cast(Object value) {
        if (value == null) {
            return null;
        }
        if ("float64".equals(dtype)) {
            if (value instanceof float[]) {
                float[] f = (float[]) value;
                double[] out = new double[f.length];
                for (int i = 0; i < f.length; i++) {
                    out[i] = f[i];
                }
                return out;
            }
            if (value instanceof int[]) {
                int[] i = (int[]) value;
                double[] out = new double[i.length];
                for (int k = 0; k < i.length; k++) {
                    out[k] = i[k];
                }
                return out;
            }
            if (value instanceof Number) {
                return ((Number) value).doubleValue();
            }
        } else if ("int64".equals(dtype) || "int32".equals(dtype)) {
            if (value instanceof float[]) {
                float[] f = (float[]) value;
                int[] out = new int[f.length];
                for (int i = 0; i < f.length; i++) {
                    out[i] = (int) f[i];
                }
                return out;
            }
            if (value instanceof Number) {
                return ((Number) value).intValue();
            }
        }
        return value;
    }

    /**
     * The new dtype of the observation.
     *
     * @return the dtype string
     */
    public String getDtype() {
        return dtype;
    }
}
