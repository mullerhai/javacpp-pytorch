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
 * Uniformly discretizes a continuous {@link Box} observation space into a
 * single {@link Discrete} space.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class DiscretizeObservation}:</p>
 *
 * <pre>{@code
 * class DiscretizeObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, bins, multidiscrete=False):
 *         if not isinstance(env.observation_space, spaces.Box):
 *             raise TypeError("DiscretizeObservation is only compatible with Box continuous observations.")
 *         self.low = np.ravel(env.observation_space.low)
 *         self.high = np.ravel(env.observation_space.high)
 *         self.n_dims = int(self.low.size)
 *         if np.any(np.isinf(self.low)) or np.any(np.isinf(self.high)):
 *             raise ValueError("Discretization requires observation space to be finite. ...")
 *         if isinstance(bins, int):
 *             self.bins = np.array([bins] * self.n_dims)
 *         else:
 *             if len(bins) != self.n_dims:
 *                 raise ValueError(...)
 *             self.bins = np.array(bins)
 *         self.bin_edges = [np.linspace(self.low[i], self.high[i], self.bins[i] + 1)[1:-1] for i in range(self.n_dims)]
 *         if self.multidiscrete:
 *             self.observation_space = spaces.MultiDiscrete(self.bins)
 *         else:
 *             self.observation_space = spaces.Discrete(np.prod(self.bins))
 *
 *     def observation(self, observation):
 *         clipped = np.clip(np.ravel(observation), self.low, self.high)
 *         indices = [int(np.digitize(clipped[i], self.bin_edges[i])) for i in range(self.n_dims)]
 *         if self.multidiscrete:
 *             return np.array(indices, dtype=np.int64)
 *         else:
 *             return int(self._flatten_indices(indices))
 * }</pre>
 *
 * <p>★ Key behaviour ★ — only the <b>internal</b> bin edges are used, so the
 * upper bound maps into the last bin (rather than one past it).  The
 * flattened index is computed with the first dimension as the most
 * significant, matching NumPy's row-major flattening.</p>
 *
 * @param <ActType> the action type
 */
public class DiscretizeObservation<ActType> extends TransformObservation<float[], ActType, Object> {

    /** The lower bound of each observation dimension. */
    private final float[] low;

    /** The upper bound of each observation dimension. */
    private final float[] high;

    /** The number of observation dimensions. */
    private final int nDims;

    /** The number of bins per observation dimension. */
    private final int[] bins;

    /** The internal bin edges per dimension. */
    private final double[][] binEdges;

    /** Whether a {@link MultiDiscrete} observation space is used instead of a {@link Discrete} one. */
    private final boolean multidiscrete;

    /**
     * Create a discretize observation wrapper.
     *
     * @param env the environment to wrap
     * @param bins the number of bins per dimension
     * @throws IllegalArgumentException if the observation space is not a
     *                                  finite {@link Box}
     */
    public DiscretizeObservation(Env<?, ActType> env, int bins) {
        this(env, new int[]{bins}, false);
    }

    /**
     * Create a discretize observation wrapper.
     *
     * @param env the environment to wrap
     * @param bins the number of bins per dimension, or a per-dimension array
     * @param multidiscrete whether to use a {@link MultiDiscrete} observation
     *                      space instead of flattening to a {@link Discrete} one
     * @throws IllegalArgumentException if the observation space is not a
     *                                  finite {@link Box}, or if the number of
     *                                  bins does not match the number of
     *                                  dimensions
     */
    @SuppressWarnings("unchecked")
    public DiscretizeObservation(Env<?, ActType> env, int[] bins, boolean multidiscrete) {
        super((Env<float[], ActType>) env, o -> null, (Space<Object>) null);
        if (!(env.getObservationSpace() instanceof Box)) {
            throw new IllegalArgumentException(
                    "DiscretizeObservation is only compatible with Box continuous observations.");
        }
        Box obsSpace = (Box) env.getObservationSpace();
        this.low = obsSpace.getLow();
        this.high = obsSpace.getHigh();
        this.nDims = this.low.length;
        for (int i = 0; i < nDims; i++) {
            if (Float.isInfinite(low[i]) || Float.isInfinite(high[i])) {
                throw new IllegalArgumentException("Discretization requires observation space to be finite. Found: low="
                        + java.util.Arrays.toString(low) + ", high=" + java.util.Arrays.toString(high));
            }
        }
        if (bins.length != nDims) {
            throw new IllegalArgumentException("bins must match observation dimensions: expected "
                    + nDims + ", got " + bins.length);
        }
        this.bins = bins.clone();
        this.multidiscrete = multidiscrete;

        this.binEdges = new double[nDims][];
        for (int i = 0; i < nDims; i++) {
            double[] edges = new double[bins[i] - 1];
            double step = (high[i] - (double) low[i]) / bins[i];
            for (int b = 0; b < bins[i] - 1; b++) {
                edges[b] = low[i] + (b + 1) * step;
            }
            this.binEdges[i] = edges;
        }

        if (multidiscrete) {
            setObservationSpaceUnchecked(new MultiDiscrete(this.bins));
        } else {
            int product = 1;
            for (int b : this.bins) {
                product *= b;
            }
            setObservationSpaceUnchecked(new Discrete(product));
        }
    }

    /**
     * Set the observation space without a generic type check.
     *
     * <p>★ Python parity ★ — upstream's {@code self.observation_space} is a
     * plain attribute, so assigning a {@code Discrete} / {@code MultiDiscrete}
     * space to a wrapper whose generic parameter is {@code Object} is legal
     * there.  Java's type system is stricter, so the raw cast is done here,
     * in one place, rather than at every call site.</p>
     *
     * @param space the new observation space
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private void setObservationSpaceUnchecked(Space<?> space) {
        setObservationSpace((Space) space);
    }

    @Override
    public Object observation(float[] observation) {
        if (observation == null) {
            return null;
        }
        int[] indices = new int[nDims];
        for (int i = 0; i < nDims; i++) {
            double v = observation[i];
            if (v < low[i]) {
                v = low[i];
            } else if (v > high[i]) {
                v = high[i];
            }
            indices[i] = digitize(v, binEdges[i]);
        }
        if (multidiscrete) {
            return indices;
        }
        return flattenIndices(indices);
    }

    /**
     * Reverts the discretization, returning the edges of the bin the
     * discretized observation belongs to.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code DiscretizeObservation.revert_observation}.</p>
     *
     * @param obs the discretized observation
     * @return a two-element array with the lower and upper edges
     */
    public float[][] revertObservation(Object obs) {
        int[] indices;
        if (multidiscrete) {
            indices = toIntArray(obs);
        } else {
            indices = unflattenIndex(((Number) obs).intValue());
        }
        float[] lows = new float[nDims];
        float[] highs = new float[nDims];
        for (int i = 0; i < nDims; i++) {
            double step = (high[i] - (double) low[i]) / bins[i];
            lows[i] = (float) (low[i] + indices[i] * step);
            highs[i] = (float) (low[i] + (indices[i] + 1) * step);
        }
        return new float[][]{lows, highs};
    }

    /**
     * Find the index of the bin a value falls into.
     *
     * @param value the value
     * @param edges the internal bin edges
     * @return the bin index
     */
    private static int digitize(double value, double[] edges) {
        int index = 0;
        for (double edge : edges) {
            if (value > edge) {
                index++;
            } else {
                break;
            }
        }
        return index;
    }

    /**
     * Flatten a per-dimension index array into a single index.
     *
     * @param indices the per-dimension indices
     * @return the flat index
     */
    private int flattenIndices(int[] indices) {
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
     * The number of bins per observation dimension.
     *
     * @return the bins
     */
    public int[] getBins() {
        return bins.clone();
    }

    /**
     * Whether the wrapper advertises a {@link MultiDiscrete} observation space.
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
        throw new IllegalArgumentException("Cannot interpret " + value + " as an observation array");
    }
}
