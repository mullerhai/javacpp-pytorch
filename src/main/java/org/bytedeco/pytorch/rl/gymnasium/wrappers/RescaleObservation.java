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
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.WrapperUtils;

/**
 * Affinely (linearly) rescales a {@link Box} observation space of the
 * environment to within the range of {@code [minObs, maxObs]}.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class RescaleObservation}:</p>
 *
 * <pre>{@code
 * class RescaleObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, min_obs, max_obs):
 *         if not isinstance(env.observation_space, spaces.Box):
 *             raise TypeError(f"RescaleObservation requires a Box observation space, got {type(env.observation_space)}")
 *         obs_space, func, _ = rescale_box(env.observation_space, min_obs, max_obs)
 *         TransformObservation.__init__(self, env=env, func=func, observation_space=obs_space)
 * }</pre>
 *
 * <p>For unbounded components in the original observation space, the
 * corresponding target bounds must also be infinite and vice versa — this is
 * enforced by {@link WrapperUtils#rescaleBox(Box, float[], float[])}.</p>
 *
 * @param <ActType> the action type
 */
public class RescaleObservation<ActType> extends TransformObservation<float[], ActType, float[]> {

    /** The gradient of the forward transformation. */
    private final float[] gradient;

    /** The intercept of the forward transformation. */
    private final float[] intercept;

    /**
     * Create a rescale observation wrapper.
     *
     * @param env the environment to wrap; its observation space must be a {@link Box}
     * @param minObs the new minimum observation bound (scalar or per-element array)
     * @param maxObs the new maximum observation bound (scalar or per-element array)
     * @throws IllegalArgumentException if the observation space is not a {@link Box}
     */
    @SuppressWarnings("unchecked")
    public RescaleObservation(Env<?, ActType> env, float[] minObs, float[] maxObs) {
        super((Env<float[], ActType>) env, o -> null, (Space<float[]>) null);
        if (!(env.getObservationSpace() instanceof Box)) {
            throw new IllegalArgumentException("RescaleObservation requires a Box observation space, got "
                    + env.getObservationSpace().getClass().getSimpleName());
        }
        Box obsSpace = (Box) env.getObservationSpace();
        WrapperUtils.RescaledBox rescaled = WrapperUtils.rescaleBox(obsSpace, minObs, maxObs);
        this.gradient = extractGradient(obsSpace, minObs, maxObs);
        this.intercept = extractIntercept(obsSpace, minObs, maxObs);
        setObservationSpace(rescaled.getNewBox());
    }

    /**
     * Create a rescale observation wrapper with scalar bounds.
     *
     * @param env the environment to wrap; its observation space must be a {@link Box}
     * @param minObs the new minimum observation bound
     * @param maxObs the new maximum observation bound
     */
    public RescaleObservation(Env<?, ActType> env, float minObs, float maxObs) {
        this(env, new float[]{minObs}, new float[]{maxObs});
    }

    @Override
    public float[] observation(float[] observation) {
        if (observation == null) {
            return null;
        }
        float[] out = new float[observation.length];
        for (int i = 0; i < observation.length; i++) {
            float g = i < gradient.length ? gradient[i] : 1f;
            float b = i < intercept.length ? intercept[i] : 0f;
            out[i] = g * observation[i] + b;
        }
        return out;
    }

    /**
     * Compute the gradient of the forward transformation.
     *
     * @param box the original observation space
     * @param minObs the new minimum bound
     * @param maxObs the new maximum bound
     * @return the gradient array
     */
    private static float[] extractGradient(Box box, float[] minObs, float[] maxObs) {
        int size = box.getDim();
        float[] low = box.getLow();
        float[] high = box.getHigh();
        float[] min = expand(minObs, size);
        float[] max = expand(maxObs, size);
        float[] gradient = new float[size];
        for (int i = 0; i < size; i++) {
            boolean bothFinite = Float.isFinite(min[i]) && Float.isFinite(max[i]);
            gradient[i] = bothFinite ? (max[i] - min[i]) / (high[i] - low[i]) : 1f;
        }
        return gradient;
    }

    /**
     * Compute the intercept of the forward transformation.
     *
     * @param box the original observation space
     * @param minObs the new minimum bound
     * @param maxObs the new maximum bound
     * @return the intercept array
     */
    private static float[] extractIntercept(Box box, float[] minObs, float[] maxObs) {
        int size = box.getDim();
        float[] low = box.getLow();
        float[] high = box.getHigh();
        float[] min = expand(minObs, size);
        float[] max = expand(maxObs, size);
        float[] gradient = extractGradient(box, minObs, maxObs);
        float[] intercept = new float[size];
        for (int i = 0; i < size; i++) {
            boolean maxFinite = Float.isFinite(max[i]);
            boolean minFinite = Float.isFinite(min[i]);
            intercept[i] = 0f;
            if (maxFinite) {
                intercept[i] = max[i] - high[i];
            }
            if (minFinite) {
                intercept[i] = gradient[i] * -low[i] + min[i];
            }
        }
        return intercept;
    }

    /**
     * Expand a scalar-or-array bound to a per-element array.
     *
     * @param value the bound
     * @param size the expected number of elements
     * @return the expanded bound
     */
    private static float[] expand(float[] value, int size) {
        if (value.length == 1 && size > 1) {
            float[] out = new float[size];
            java.util.Arrays.fill(out, value[0]);
            return out;
        }
        return value;
    }
}
