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
 * Clips the {@code action} passed to {@code step} to be within the
 * environment's action space.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_action.py}
 * {@code class ClipAction}:</p>
 *
 * <pre>{@code
 * class ClipAction(TransformAction):
 *     def __init__(self, env):
 *         if not isinstance(env.action_space, Box):
 *             raise TypeError(...)
 *         TransformAction.__init__(
 *             self,
 *             env=env,
 *             func=lambda action: np.clip(action, env.action_space.low, env.action_space.high),
 *             action_space=Box(-np.inf, np.inf, shape=env.action_space.shape, dtype=env.action_space.dtype),
 *         )
 * }</pre>
 *
 * <p>★ Important ★ — the wrapper advertises an <b>unbounded</b> action space:
 * the agent may legitimately emit any value and the wrapper silently clips it
 * before the environment sees it.  Upstream does the same ("the action space
 * is updated to infinite bounds as is technically correct").</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * Env<float[], float[]> clipped = new ClipActionWrapper<>(env);
 * }</pre>
 *
 * @param <ObsType> the observation type
 */
public class ClipActionWrapper<ObsType> extends TransformActionWrapper<ObsType, float[], float[]> {

    /** The true lower bounds of the inner action space. */
    private final float[] boundLow;

    /** The true upper bounds of the inner action space. */
    private final float[] boundHigh;

    /**
     * Create a clip action wrapper.
     *
     * @param env the environment to wrap; its action space must be a {@link Box}
     * @throws IllegalArgumentException if the action space is not a {@link Box}
     */
    public ClipActionWrapper(Env<ObsType, ?> env) {
        super(env, (Space< float[]>) null);
        Box actionSpace = requireBoxActionSpace(env);
        this.boundLow = actionSpace.getLow();
        this.boundHigh = actionSpace.getHigh();
        setActionSpace(new Box(
                unboundedLow(actionSpace.getDim()),
                unboundedHigh(actionSpace.getDim()),
                actionSpace.getShape(),
                actionSpace.getDtype()));
    }

    /**
     * Build an array of unbounded lower bounds.
     *
     * <p>★ Python parity ★ — upstream uses {@code -np.inf}.  A finite
     * stand-in such as {@code -Float.MAX_VALUE} would make the advertised
     * space look <i>bounded</i>, so {@code Box.isBoundedBelow()} would wrongly
     * return {@code true}.</p>
     *
     * @param dim the number of elements
     * @return the bounds
     */
    private static float[] unboundedLow(int dim) {
        float[] out = new float[dim];
        java.util.Arrays.fill(out, Float.NEGATIVE_INFINITY);
        return out;
    }

    /**
     * Build an array of unbounded upper bounds.
     *
     * @param dim the number of elements
     * @return the bounds
     */
    private static float[] unboundedHigh(int dim) {
        float[] out = new float[dim];
        java.util.Arrays.fill(out, Float.POSITIVE_INFINITY);
        return out;
    }

    /**
     * Extract the {@link Box} action space of an environment.
     *
     * @param env the environment
     * @return the action space
     * @throws IllegalArgumentException if the action space is not a {@link Box}
     */
    static Box requireBoxActionSpace(Env<?, ?> env) {
        if (!(env.getActionSpace() instanceof Box)) {
            throw new IllegalArgumentException("ClipAction requires a Box action space, got "
                    + env.getActionSpace().getClass().getSimpleName());
        }
        return (Box) env.getActionSpace();
    }

    @Override
    public float[] action(float[] action) {
        if (action == null) {
            return null;
        }
        float[] clipped = new float[action.length];
        for (int i = 0; i < action.length; i++) {
            float lo = i < boundLow.length ? boundLow[i] : Float.NEGATIVE_INFINITY;
            float hi = i < boundHigh.length ? boundHigh[i] : Float.POSITIVE_INFINITY;
            clipped[i] = Math.max(lo, Math.min(hi, action[i]));
        }
        return clipped;
    }
}
