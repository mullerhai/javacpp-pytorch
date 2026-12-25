/*
 * Copyright (C) 2024-2025 torchMuller Project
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
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.Arrays;
import java.util.Objects;

/**
 * A (possibly bounded) box in R^n with <b>float64</b> elements.
 *
 * <p>This is the {@code dtype=np.float64} sibling of {@link Box}, which is
 * float32.  Python's MuJoCo environments declare their observation and
 * action spaces as float64:</p>
 *
 * <pre>{@code
 * observation_space = Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float64)
 * action_space      = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float64)
 * }</pre>
 *
 * <p>Using float32 there would silently round every observation, so the
 * bit-exact trajectory parity with Python would be lost.  This class keeps
 * the full double precision.</p>
 *
 * @see Box
 */
public class DoubleBox extends Space<double[]> {

    /** Lower bound (broadcast to all elements if scalar) */
    private final double[] low;

    /** Upper bound (broadcast to all elements if scalar) */
    private final double[] high;

    /** Whether the bounds are shared (scalar broadcast) */
    private final boolean isBounded;

    /** Dtype string */
    private final String dtype;

    /**
     * Create a float64 Box space with the given bounds.
     *
     * @param low  lower bound (scalar or array)
     * @param high upper bound (scalar or array)
     * @param shape the shape of the space
     */
    public DoubleBox(double low, double high, long[] shape) {
        super(shape);
        Objects.requireNonNull(shape, "shape cannot be null");

        int size = (int) computeSize(shape);
        this.low = new double[size];
        this.high = new double[size];
        Arrays.fill(this.low, low);
        Arrays.fill(this.high, high);
        this.isBounded = true;
        this.dtype = "float64";

        validateBounds();
    }

    /**
     * Create a float64 Box space with array bounds.
     *
     * @param low  lower bounds for each element
     * @param high upper bounds for each element
     * @param shape the shape of the space
     */
    public DoubleBox(double[] low, double[] high, long[] shape) {
        super(shape);
        Objects.requireNonNull(low, "low cannot be null");
        Objects.requireNonNull(high, "high cannot be null");
        Objects.requireNonNull(shape, "shape cannot be null");

        int size = (int) computeSize(shape);
        this.low = (low.length == 1 && size > 1) ? fill(low[0], size) : low.clone();
        this.high = (high.length == 1 && size > 1) ? fill(high[0], size) : high.clone();

        if (this.low.length != size || this.high.length != size) {
            throw new IllegalArgumentException("low/high array size doesn't match shape");
        }

        this.isBounded = true;
        this.dtype = "float64";

        validateBounds();
    }

    /**
     * Create a 1D float64 Box space.
     *
     * @param n    the number of dimensions
     * @param low  the lower bound
     * @param high the upper bound
     */
    public DoubleBox(int n, double low, double high) {
        this(low, high, new long[]{n});
    }

    private static double[] fill(double v, int size) {
        double[] out = new double[size];
        Arrays.fill(out, v);
        return out;
    }

    private void validateBounds() {
        for (int i = 0; i < low.length; i++) {
            if (low[i] > high[i]) {
                throw new IllegalArgumentException(String.format(
                        "Invalid bounds: low[%d]=%f > high[%d]=%f", i, low[i], i, high[i]));
            }
        }
    }

    /**
     * Sample a random point uniformly from the box.
     *
     * @return a random sample in [low, high)
     */
    @Override
    public double[] sample() {
        double[] result = new double[low.length];
        for (int i = 0; i < low.length; i++) {
            result[i] = low[i] + npRandom.nextDouble(low[i], high[i]);
        }
        return result;
    }

    /**
     * Check if a value is within the box bounds.
     *
     * @param x the value to check
     * @return true if {@code x} is in [low, high] for all elements
     */
    @Override
    public boolean contains(double[] x) {
        if (x == null || x.length != low.length) {
            return false;
        }
        for (int i = 0; i < low.length; i++) {
            if (x[i] < low[i] || x[i] > high[i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * Get the lower bounds.
     *
     * @return a copy of the low array
     */
    public double[] getLow() {
        return low.clone();
    }

    /**
     * Get the upper bounds.
     *
     * @return a copy of the high array
     */
    public double[] getHigh() {
        return high.clone();
    }

    /**
     * Get the lower bound for a specific index.
     *
     * @param index the element index
     * @return the lower bound
     */
    public double getLow(int index) {
        return low[index];
    }

    /**
     * Get the upper bound for a specific index.
     *
     * @param index the element index
     * @return the upper bound
     */
    public double getHigh(int index) {
        return high[index];
    }

    @Override
    public int getDim() {
        return low.length;
    }

    @Override
    public String getDtype() {
        return dtype;
    }

    /**
     * Clamp a value to the box bounds.
     *
     * @param x the value to clamp
     * @return the clamped value
     */
    public double[] clip(double[] x) {
        if (x == null) return null;
        double[] result = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            result[i] = Math.max(low[i], Math.min(high[i], x[i]));
        }
        return result;
    }

    @Override
    public String toString() {
        if (shape.length == 1 && shape[0] == low.length) {
            return String.format("Box(%.2f, %.2f, shape=(%d,), dtype=%s)",
                    low[0], high[0], low.length, dtype);
        }
        return String.format("Box(low=%s, high=%s, shape=%s, dtype=%s)",
                Arrays.toString(low), Arrays.toString(high), Arrays.toString(shape), dtype);
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof DoubleBox)) return false;
        DoubleBox other = (DoubleBox) obj;
        return Arrays.equals(low, other.low)
                && Arrays.equals(high, other.high)
                && Arrays.equals(shape, other.shape);
    }

    @Override
    public int hashCode() {
        int result = 31 + Arrays.hashCode(shape);
        result = 31 * result + Arrays.hashCode(low);
        result = 31 * result + Arrays.hashCode(high);
        return result;
    }

    private static long computeSize(long[] shape) {
        long size = 1;
        for (long dim : shape) {
            size *= dim;
        }
        return size;
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — always {@code true}.</p>
     *
     * @return {@code true}
     */
    @Override
    public boolean isNpFlattenable() {
        return true;
    }

}
