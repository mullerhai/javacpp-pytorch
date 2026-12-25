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
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Uniformly discretizes a continuous {@link Box} action space into a single
 * {@link Discrete} space.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_action.py}
 * {@code class DiscretizeAction}:</p>
 *
 * <pre>{@code
 * class DiscretizeAction(TransformAction[ObsType, WrapperActType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, bins, multidiscrete=False):
 *         if not isinstance(env.action_space, Box):
 *             raise TypeError("DiscretizeAction is only compatible with Box continuous actions.")
 *         self.low = np.ravel(env.action_space.low)
 *         self.high = np.ravel(env.action_space.high)
 *         self.n_dims = int(self.low.size)
 *         if np.any(np.isinf(self.low)) or np.any(np.isinf(self.high)):
 *             raise ValueError("Discretization requires action space to be finite. ...")
 *         if isinstance(bins, int):
 *             self.bins = np.array([bins] * self.n_dims)
 *         else:
 *             if len(bins) != self.n_dims:
 *                 raise ValueError(...)
 *             self.bins = np.array(bins)
 *         self.bin_centers = [
 *             0.5 * (np.linspace(self.low[i], self.high[i], self.bins[i] + 1)[:-1]
 *                    + np.linspace(self.low[i], self.high[i], self.bins[i] + 1)[1:])
 *             for i in range(self.n_dims)
 *         ]
 *         if self.multidiscrete:
 *             self.action_space = MultiDiscrete(self.bins)
 *         else:
 *             self.action_space = Discrete(np.prod(self.bins))
 *
 *     def action(self, act):
 *         if self.multidiscrete:
 *             indices = np.asarray(act, dtype=int)
 *         else:
 *             indices = self._unflatten_index(act)
 *         centers = [self.bin_centers[i][min(max(idx, 0), self.bins[i] - 1)]
 *                    for i, idx in enumerate(indices)]
 *         return np.array(centers, dtype=self.env.action_space.dtype).reshape(self.env.action_space.shape)
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the discrete action is mapped to the <b>centre</b>
 * of the corresponding bin, so the continuous action the environment receives
 * is the bin's midpoint, not its lower edge.  This is what makes a DQN agent
 * on a discretised Pendulum behave like the upstream implementation.</p>
 *
 * @param <ObsType> the observation type
 */
public class DiscretizeAction<ObsType> extends TransformAction<ObsType, float[], Object> {

    /** The lower bound of each action dimension. */
    private final float[] low;

    /** The upper bound of each action dimension. */
    private final float[] high;

    /** The number of action dimensions. */
    private final int nDims;

    /** The number of bins per action dimension. */
    private final int[] bins;

    /** The centre of each bin, per dimension. */
    private final float[][] binCenters;

    /** Whether a {@link MultiDiscrete} action space is used instead of a {@link Discrete} one. */
    private final boolean multidiscrete;

    /**
     * Create a discretize action wrapper.
     *
     * @param env the environment to wrap; its action space must be a {@link Box}
     * @param bins the number of bins per dimension, or a per-dimension array
     * @throws IllegalArgumentException if the action space is not a {@link Box},
     *                                  is unbounded, or if the number of bins
     *                                  does not match the number of dimensions
     */
    public DiscretizeAction(Env<ObsType, ?> env, int bins) {
        this(env, new int[]{bins}, false);
    }

    /**
     * Create a discretize action wrapper.
     *
     * @param env the environment to wrap; its action space must be a {@link Box}
     * @param bins the number of bins per dimension, or a per-dimension array
     * @param multidiscrete whether to use a {@link MultiDiscrete} action space
     *                      instead of flattening to a {@link Discrete} one
     * @throws IllegalArgumentException if the action space is not a {@link Box},
     *                                  is unbounded, or if the number of bins
     *                                  does not match the number of dimensions
     */
    public DiscretizeAction(Env<ObsType, ?> env, int[] bins, boolean multidiscrete) {
        super(env, (Space<Object>) null);
        if (!(env.getActionSpace() instanceof Box)) {
            throw new IllegalArgumentException(
                    "DiscretizeAction is only compatible with Box continuous actions.");
        }
        Box actionSpace = (Box) env.getActionSpace();
        this.low = actionSpace.getLow();
        this.high = actionSpace.getHigh();
        this.nDims = this.low.length;
        for (int i = 0; i < nDims; i++) {
            if (Float.isInfinite(low[i]) || Float.isInfinite(high[i])) {
                throw new IllegalArgumentException(
                        "Discretization requires action space to be finite. Found: low="
                                + java.util.Arrays.toString(low) + ", high=" + java.util.Arrays.toString(high));
            }
        }
        if (bins.length != nDims) {
            throw new IllegalArgumentException("bins must match action dimensions: expected "
                    + nDims + ", got " + bins.length);
        }
        this.bins = bins.clone();
        this.multidiscrete = multidiscrete;

        this.binCenters = new float[nDims][];
        for (int i = 0; i < nDims; i++) {
            this.binCenters[i] = new float[bins[i]];
            double step = (high[i] - (double) low[i]) / bins[i];
            for (int b = 0; b < bins[i]; b++) {
                // centre = 0.5 * (edge[b] + edge[b + 1])
                double edge0 = low[i] + b * step;
                double edge1 = low[i] + (b + 1) * step;
                this.binCenters[i][b] = (float) (0.5 * (edge0 + edge1));
            }
        }

        if (multidiscrete) {
            setActionSpaceUnchecked(new MultiDiscrete(this.bins));
        } else {
            int product = 1;
            for (int b : this.bins) {
                product *= b;
            }
            setActionSpaceUnchecked(new Discrete(product));
        }
    }

    /**
     * Set the action space with an unchecked cast.
     *
     * <p>The wrapper's exposed action type is {@code Object} because the
     * discrete action is either an {@code Integer} (flattened) or an
     * {@code int[]} (multidiscrete), while the inner environment consumes a
     * {@code float[]}.  Java's generics cannot express that widening, so the
     * cast is done here rather than weakening the whole class signature.</p>
     *
     * @param space the new action space
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private void setActionSpaceUnchecked(Space<?> space) {
        setActionSpace((Space) space);
    }

    @Override
    public float[] action(Object act) {
        int[] indices;
        if (multidiscrete) {
            indices = toIntArray(act);
        } else {
            indices = unflattenIndex(((Number) act).intValue());
        }
        float[] centers = new float[nDims];
        for (int i = 0; i < nDims; i++) {
            int idx = Math.min(Math.max(indices[i], 0), bins[i] - 1);
            centers[i] = binCenters[i][idx];
        }
        return centers;
    }

    /**
     * Converts a discretized action back to the closest continuous action
     * (the centre of the closest bin).
     *
     * <p>★ Python parity ★ — direct port of {@code DiscretizeAction.revert_action}.</p>
     *
     * @param action the discrete action
     * @return the continuous action
     */
    public Object revertAction(Object action) {
        float[] continuous = toFloatArray(action);
        int[] indices = new int[nDims];
        for (int i = 0; i < nDims; i++) {
            int best = 0;
            float bestDist = Float.MAX_VALUE;
            for (int b = 0; b < bins[i]; b++) {
                float d = Math.abs(binCenters[i][b] - continuous[i]);
                if (d < bestDist) {
                    bestDist = d;
                    best = b;
                }
            }
            indices[i] = best;
        }
        if (multidiscrete) {
            return indices;
        }
        return flattenIndex(indices);
    }

    /**
     * Flatten a per-dimension index array into a single index.
     *
     * @param indices the per-dimension indices
     * @return the flat index
     */
    private int flattenIndex(int[] indices) {
        int flat = 0;
        for (int i = 0; i < nDims; i++) {
            flat *= bins[i];
            flat += indices[i];
        }
        return flat;
    }

    /**
     * Unflatten a single index into per-dimension indices.
     *
     * @param flatIndex the flat index
     * @return the per-dimension indices
     */
    private int[] unflattenIndex(int flatIndex) {
        int[] indices = new int[nDims];
        int remaining = flatIndex;
        for (int i = nDims - 1; i >= 0; i--) {
            indices[i] = remaining % bins[i];
            remaining /= bins[i];
        }
        return indices;
    }

    /**
     * The number of bins per action dimension.
     *
     * @return the bins
     */
    public int[] getBins() {
        return bins.clone();
    }

    /**
     * Whether the wrapper advertises a {@link MultiDiscrete} action space.
     *
     * @return {@code true} for multidiscrete mode
     */
    public boolean isMultidiscrete() {
        return multidiscrete;
    }

    private static int[] toIntArray(Object value) {
        if (value instanceof int[]) {
            return (int[]) value;
        }
        if (value instanceof float[]) {
            float[] f = (float[]) value;
            int[] out = new int[f.length];
            for (int i = 0; i < f.length; i++) {
                out[i] = (int) f[i];
            }
            return out;
        }
        if (value instanceof Number) {
            return new int[]{((Number) value).intValue()};
        }
        throw new IllegalArgumentException("Cannot interpret " + value + " as an action array");
    }

    private static float[] toFloatArray(Object value) {
        if (value instanceof float[]) {
            return (float[]) value;
        }
        if (value instanceof int[]) {
            int[] i = (int[]) value;
            float[] out = new float[i.length];
            for (int k = 0; k < i.length; k++) {
                out[k] = i[k];
            }
            return out;
        }
        if (value instanceof Number) {
            return new float[]{((Number) value).floatValue()};
        }
        throw new IllegalArgumentException("Cannot interpret " + value + " as an action array");
    }
}
