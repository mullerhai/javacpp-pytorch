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
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.WrapperUtils;

/**
 * Affinely (linearly) rescales a {@link Box} action space of the environment
 * to within the range of {@code [minAction, maxAction]}.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_action.py}
 * {@code class RescaleAction}:</p>
 *
 * <pre>{@code
 * class RescaleAction(TransformAction[ObsType, WrapperActType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, min_action, max_action):
 *         if not isinstance(env.action_space, Box):
 *             raise TypeError(f"RescaleAction requires a Box action space, got {type(env.action_space)}")
 *         act_space, _, func = rescale_box(env.action_space, min_action, max_action)
 *         if np.any(act_space.low == act_space.high):
 *             raise InvalidBound(...)
 *         TransformAction.__init__(self, env=env, func=func, action_space=act_space)
 * }</pre>
 *
 * <p>★ Important ★ — upstream applies the <b>inverse</b> rescaling: the
 * agent supplies an action in {@code [minAction, maxAction]} and the wrapper
 * maps it onto the environment's original bounds.  A component rescaled onto a
 * single point has no inverse and is rejected with
 * {@link InvalidBound}.</p>
 *
 * @param <ObsType> the observation type
 */
public class RescaleAction<ObsType> extends TransformAction<ObsType, float[], float[]> {

    /** The gradient of the forward transformation. */
    private final float[] gradient;

    /** The intercept of the forward transformation. */
    private final float[] intercept;

    /**
     * Create a rescale action wrapper.
     *
     * @param env the environment to wrap; its action space must be a {@link Box}
     * @param minAction the minimum action value (scalar or per-element array)
     * @param maxAction the maximum action value (scalar or per-element array)
     * @throws IllegalArgumentException if the action space is not a {@link Box}
     * @throws InvalidBound if a component of {@code minAction} equals the
     *                      matching component of {@code maxAction}
     */
    public RescaleAction(Env<ObsType, ?> env, float[] minAction, float[] maxAction) {
        super(env, (Space<float[]>) null);
        Box actionSpace = ClipAction.requireBoxActionSpace(env);
        WrapperUtils.RescaledBox rescaled = WrapperUtils.rescaleBox(actionSpace, minAction, maxAction);
        float[] newLow = rescaled.getNewBox().getLow();
        float[] newHigh = rescaled.getNewBox().getHigh();
        for (int i = 0; i < newLow.length; i++) {
            if (newLow[i] == newHigh[i]) {
                throw new InvalidBound("Min action (" + java.util.Arrays.toString(minAction)
                        + ") must be strictly smaller than max action ("
                        + java.util.Arrays.toString(maxAction)
                        + "), the rescaling has no inverse where they are equal");
            }
        }
        this.gradient = extractGradient(actionSpace, minAction, maxAction);
        this.intercept = extractIntercept(actionSpace, minAction, maxAction);
        setActionSpace(rescaled.getNewBox());
    }

    /**
     * Create a rescale action wrapper with scalar bounds.
     *
     * @param env the environment to wrap; its action space must be a {@link Box}
     * @param minAction the minimum action value
     * @param maxAction the maximum action value
     */
    public RescaleAction(Env<ObsType, ?> env, float minAction, float maxAction) {
        this(env, new float[]{minAction}, new float[]{maxAction});
    }

    @Override
    public float[] action(float[] action) {
        if (action == null) {
            return null;
        }
        float[] out = new float[action.length];
        for (int i = 0; i < action.length; i++) {
            float g = i < gradient.length ? gradient[i] : 1f;
            float b = i < intercept.length ? intercept[i] : 0f;
            out[i] = g * action[i] + b;
        }
        return out;
    }

    /**
     * Compute the gradient of the forward transformation.
     *
     * <p>★ Python parity ★ — mirrors {@code rescale_box}'s
     * {@code gradient = (new_max - new_min) / (box.high - box.low)} for
     * components that are finite on both sides.</p>
     *
     * @param box the original action space
     * @param minAction the new minimum bound
     * @param maxAction the new maximum bound
     * @return the gradient array
     */
    private static float[] extractGradient(Box box, float[] minAction, float[] maxAction) {
        int size = box.getDim();
        float[] low = box.getLow();
        float[] high = box.getHigh();
        float[] min = expand(minAction, size);
        float[] max = expand(maxAction, size);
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
     * @param box the original action space
     * @param minAction the new minimum bound
     * @param maxAction the new maximum bound
     * @return the intercept array
     */
    private static float[] extractIntercept(Box box, float[] minAction, float[] maxAction) {
        int size = box.getDim();
        float[] low = box.getLow();
        float[] high = box.getHigh();
        float[] min = expand(minAction, size);
        float[] max = expand(maxAction, size);
        float[] gradient = extractGradient(box, minAction, maxAction);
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
