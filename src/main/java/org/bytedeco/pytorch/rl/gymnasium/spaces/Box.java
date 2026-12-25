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
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.error.Error;

/**
 * A (possibly unbounded) box in ℝⁿ.
 *
 * <p>
 * Represents a continuous vector space where each dimension has independent
 * lower and upper bounds.  This is the most common space for continuous
 * control environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/spaces/box.py}.  The upstream class is
 * <i>not</i> restricted to bounded boxes: each interval may be
 * {@code [a, b]}, {@code (-∞, b]}, {@code [a, ∞)} or {@code (-∞, ∞)}, and
 * the sampling distribution is chosen accordingly:</p>
 *
 * <ul>
 *   <li>{@code [a, b]} — uniform</li>
 *   <li>{@code [a, ∞)} — shifted exponential</li>
 *   <li>{@code (-∞, b]} — shifted negative exponential</li>
 *   <li>{@code (-∞, ∞)} — normal</li>
 * </ul>
 *
 * <p>The previous Java port used {@code Float.MAX_VALUE} as a stand-in for
 * infinity and always sampled uniformly, so an unbounded box produced
 * garbage values and an unbounded side was indistinguishable from a bounded
 * one.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // 4D continuous space with bounds [-1, 1] for all dimensions
 * Space<float[]> space = new Box(-1.0f, 1.0f, new long[]{4});
 *
 * // Sample a random point
 * float[] sample = space.sample();
 *
 * // Check if a point is in the space
 * boolean inSpace = space.contains(sample);
 * }</pre>
 *
 * @see Discrete
 * @see MultiDiscrete
 */
public class Box extends Space<float[]> {

    /** Lower bound (broadcast to all elements if scalar). */
    private float[] low;

    /** Upper bound (broadcast to all elements if scalar). */
    private float[] high;

    /** Whether each dimension has a finite lower bound. */
    private final boolean[] boundedBelow;

    /** Whether each dimension has a finite upper bound. */
    private final boolean[] boundedAbove;

    /** Dtype string. */
    private final String boxDtype;

    /**
     * Create a Box space with the given bounds.
     *
     * @param low Lower bound (scalar or array)
     * @param high Upper bound (scalar or array)
     * @param shape The shape of the space
     * @throws IllegalArgumentException if bounds don't match or are invalid
     */
    public Box(float low, float high, long[] shape) {
        this(low, high, shape, "float32");
    }

    /**
     * Create a Box space with the given bounds and dtype.
     *
     * @param low Lower bound (scalar or array)
     * @param high Upper bound (scalar or array)
     * @param shape The shape of the space
     * @param dtype the numpy dtype string (e.g. {@code "float32"}, {@code "float64"})
     * @throws IllegalArgumentException if bounds don't match or are invalid
     */
    public Box(float low, float high, long[] shape, String dtype) {
        super(shape, dtype);
        Objects.requireNonNull(shape, "shape cannot be null");

        int size = (int) computeSize(shape);
        this.low = new float[size];
        this.high = new float[size];
        Arrays.fill(this.low, low);
        Arrays.fill(this.high, high);
        this.boxDtype = dtype;

        this.boundedBelow = new boolean[size];
        this.boundedAbove = new boolean[size];
        for (int i = 0; i < size; i++) {
            boundedBelow[i] = Float.isFinite(low);
            boundedAbove[i] = Float.isFinite(high);
        }

        validateBounds();
    }

    /**
     * Create a Box space with array bounds.
     *
     * @param low Lower bounds for each element
     * @param high Upper bounds for each element
     * @param shape The shape of the space
     */
    public Box(float[] low, float[] high, long[] shape) {
        this(low, high, shape, "float32");
    }

    /**
     * Create a Box space with array bounds and dtype.
     *
     * @param low Lower bounds for each element
     * @param high Upper bounds for each element
     * @param shape The shape of the space
     * @param dtype the numpy dtype string
     */
    public Box(float[] low, float[] high, long[] shape, String dtype) {
        super(shape, dtype);
        Objects.requireNonNull(low, "low cannot be null");
        Objects.requireNonNull(high, "high cannot be null");
        Objects.requireNonNull(shape, "shape cannot be null");

        int size = (int) computeSize(shape);
        this.low = new float[size];
        this.high = new float[size];

        if (low.length == 1 && size > 1) {
            Arrays.fill(this.low, low[0]);
        } else if (low.length != size) {
            throw new IllegalArgumentException("low array size doesn't match shape");
        } else {
            System.arraycopy(low, 0, this.low, 0, size);
        }

        if (high.length == 1 && size > 1) {
            Arrays.fill(this.high, high[0]);
        } else if (high.length != size) {
            throw new IllegalArgumentException("high array size doesn't match shape");
        } else {
            System.arraycopy(high, 0, this.high, 0, size);
        }

        this.boxDtype = dtype;
        this.boundedBelow = new boolean[size];
        this.boundedAbove = new boolean[size];
        for (int i = 0; i < size; i++) {
            boundedBelow[i] = Float.isFinite(this.low[i]);
            boundedAbove[i] = Float.isFinite(this.high[i]);
        }

        validateBounds();
    }

    /**
     * Create a Box space from double bounds (converted to float).
     *
     * @param low Lower bound
     * @param high Upper bound
     * @param shape The shape of the space
     */
    public Box(double low, double high, long[] shape) {
        this((float) low, (float) high, shape, "float32");
    }

    /**
     * Create a Box space from double bounds with an explicit dtype.
     *
     * @param low Lower bound
     * @param high Upper bound
     * @param shape The shape of the space
     * @param dtype the numpy dtype string
     */
    public Box(double low, double high, long[] shape, String dtype) {
        this((float) low, (float) high, shape, dtype);
    }

    /**
     * Create a Box space from double array bounds.
     *
     * @param low Lower bounds
     * @param high Upper bounds
     * @param shape The shape of the space
     */
    public Box(double[] low, double[] high, long[] shape) {
        super(shape, "float32");
        Objects.requireNonNull(low, "low cannot be null");
        Objects.requireNonNull(high, "high cannot be null");

        int size = (int) computeSize(shape);
        this.low = new float[size];
        this.high = new float[size];

        if (low.length == 1 && size > 1) {
            Arrays.fill(this.low, (float) low[0]);
        } else {
            for (int i = 0; i < Math.min(low.length, size); i++) {
                this.low[i] = (float) low[i];
            }
        }

        if (high.length == 1 && size > 1) {
            Arrays.fill(this.high, (float) high[0]);
        } else {
            for (int i = 0; i < Math.min(high.length, size); i++) {
                this.high[i] = (float) high[i];
            }
        }

        this.boxDtype = "float32";
        this.boundedBelow = new boolean[size];
        this.boundedAbove = new boolean[size];
        for (int i = 0; i < size; i++) {
            boundedBelow[i] = Float.isFinite(this.low[i]);
            boundedAbove[i] = Float.isFinite(this.high[i]);
        }

        validateBounds();
    }

    /**
     * Create a 1D Box space.
     *
     * @param n Dimensions
     * @param low Lower bound
     * @param high Upper bound
     */
    public Box(int n, float low, float high) {
        this(low, high, new long[]{n});
    }

    /**
     * Create a 1D Box space with an explicit dtype.
     *
     * @param n Dimensions
     * @param low Lower bound
     * @param high Upper bound
     * @param dtype the numpy dtype string
     */
    public Box(int n, float low, float high, String dtype) {
        this(low, high, new long[]{n}, dtype);
    }

    /**
     * Validate that bounds are valid.
     */
    private void validateBounds() {
        for (int i = 0; i < low.length; i++) {
            if (low[i] > high[i]) {
                throw new IllegalArgumentException(
                    String.format("Invalid bounds: low[%d]=%f > high[%d]=%f", i, low[i], i, high[i]));
            }
        }
    }

    /**
     * Sample a random point from the box.
     *
     * <p>★ Python parity ★ — the distribution depends on the interval type of
     * each dimension, exactly like {@code gymnasium/spaces/box.py}:</p>
     *
     * <pre>{@code
     *   sample[unbounded]  = self.np_random.normal(size=...)
     *   sample[low_bounded] = self.np_random.exponential(size=...) + self.low[...]
     *   sample[upp_bounded] = -self.np_random.exponential(size=...) + high[...]
     *   sample[bounded]     = self.np_random.uniform(low=..., high=..., size=...)
     * }</pre>
     *
     * @return A random sample in the box
     */
    @Override
    public float[] sample() {
        NPRandomGen.Generator rng = npRandom;
        float[] result = new float[low.length];

        for (int i = 0; i < low.length; i++) {
            boolean below = boundedBelow[i];
            boolean above = boundedAbove[i];
            if (!below && !above) {
                // (-inf, inf) — standard normal.
                result[i] = (float) rng.nextGaussian();
            } else if (below && !above) {
                // [a, inf) — shifted exponential.
                result[i] = (float) (rng.nextExponential() + low[i]);
            } else if (!below && above) {
                // (-inf, b] — shifted negative exponential.
                result[i] = (float) (high[i] - rng.nextExponential());
            } else {
                // [a, b] — uniform.
                result[i] = (float) rng.nextDouble(low[i], high[i]);
            }
        }
        return result;
    }

    /**
     * Sample with optional mask for partially available actions.
     *
     * <p>
     * ★ Python parity ★ — {@code Box.sample} <b>rejects</b> a mask in Python
     * ({@code raise gym.error.Error("Box.sample cannot be provided a mask")}).
     * The Java port therefore throws instead of silently ignoring it, so a
     * masking mistake cannot go unnoticed.
     * </p>
     *
     * @param mask the mask — must be {@code null}
     * @return A random sample
     * @throws Error if a mask is supplied
     */
    public float[] sample(float[] mask) {
        if (mask != null) {
            throw new Error("Box.sample cannot be provided a mask, actual value: "
                    + Arrays.toString(mask));
        }
        return sample();
    }

    /**
     * Check if a value is within the box bounds.
     *
     * @param x The value to check
     * @return true if x is in [low, high] for all elements
     */
    @Override
    public boolean contains(float[] x) {
        if (x == null || x.length != low.length) {
            return false;
        }
        for (int i = 0; i < low.length; i++) {
            if (boundedBelow[i] && x[i] < low[i]) {
                return false;
            }
            if (boundedAbove[i] && x[i] > high[i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * Check if a value is within bounds with tolerance.
     *
     * @param x The value to check
     * @param tolerance The tolerance for floating point comparison
     * @return true if x is approximately in the space
     */
    public boolean contains(float[] x, float tolerance) {
        if (x == null || x.length != low.length) {
            return false;
        }
        for (int i = 0; i < low.length; i++) {
            if (boundedBelow[i] && x[i] < low[i] - tolerance) {
                return false;
            }
            if (boundedAbove[i] && x[i] > high[i] + tolerance) {
                return false;
            }
        }
        return true;
    }

    /**
     * Get the lower bounds.
     *
     * @return Copy of the low array
     */
    public float[] getLow() {
        return low.clone();
    }

    /**
     * Get the upper bounds.
     *
     * @return Copy of the high array
     */
    public float[] getHigh() {
        return high.clone();
    }

    /**
     * Get the lower bound for a specific index.
     *
     * @param index the element index
     * @return the lower bound
     */
    public float getLow(int index) {
        return low[index];
    }

    /**
     * Get the upper bound for a specific index.
     *
     * @param index the element index
     * @return the upper bound
     */
    public float getHigh(int index) {
        return high[index];
    }

    /**
     * Whether each dimension has a finite lower bound.
     *
     * <p>★ Python parity ★ — {@code Box.bounded_below}.</p>
     *
     * @return a copy of the bounded-below mask
     */
    public boolean[] getBoundedBelow() {
        return boundedBelow.clone();
    }

    /**
     * Whether each dimension has a finite upper bound.
     *
     * <p>★ Python parity ★ — {@code Box.bounded_above}.</p>
     *
     * @return a copy of the bounded-above mask
     */
    public boolean[] getBoundedAbove() {
        return boundedAbove.clone();
    }

    /**
     * Whether the whole box is bounded below.
     *
     * @return {@code true} if every dimension has a finite lower bound
     */
    public boolean isBoundedBelow() {
        for (boolean b : boundedBelow) {
            if (!b) {
                return false;
            }
        }
        return true;
    }

    /**
     * Whether the whole box is bounded above.
     *
     * @return {@code true} if every dimension has a finite upper bound
     */
    public boolean isBoundedAbove() {
        for (boolean b : boundedAbove) {
            if (!b) {
                return false;
            }
        }
        return true;
    }

    /**
     * Whether the box is fully bounded.
     *
     * @return {@code true} if every dimension has finite bounds on both sides
     */
    public boolean isBounded() {
        return isBoundedBelow() && isBoundedAbove();
    }

    /**
     * Get a flattened dimension.
     *
     * @return The total number of elements
     */
    @Override
    public int getDim() {
        return low.length;
    }

    @Override
    public String getDtype() {
        return boxDtype;
    }

    @Override
    public boolean isNpFlattenable() {
        return true;
    }

    /**
     * Clamp a value to the box bounds.
     *
     * @param x The value to clamp
     * @return Clamped value
     */
    public float[] clip(float[] x) {
        if (x == null) return null;
        float[] result = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            float v = x[i];
            if (boundedBelow[i] && v < low[i]) v = low[i];
            if (boundedAbove[i] && v > high[i]) v = high[i];
            result[i] = v;
        }
        return result;
    }

    /**
     * In-place clamp operation for efficiency.
     *
     * @param x The array to clamp (modified in place)
     */
    public void clampInPlace(float[] x) {
        for (int i = 0; i < x.length; i++) {
            float v = x[i];
            if (boundedBelow[i] && v < low[i]) v = low[i];
            if (boundedAbove[i] && v > high[i]) v = high[i];
            x[i] = v;
        }
    }

    /**
     * Rescale a value from [0, 1] to [low, high].
     *
     * @param x Value in [0, 1]
     * @return Rescaled value in [low, high]
     */
    public float[] rescale(float[] x) {
        if (x == null) return null;
        float[] result = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            result[i] = low[i] + x[i] * (high[i] - low[i]);
        }
        return result;
    }

    /**
     * Normalize a value from [low, high] to [0, 1].
     *
     * @param x Value in [low, high]
     * @return Normalized value in [0, 1]
     */
    public float[] normalize(float[] x) {
        if (x == null) return null;
        float[] result = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            result[i] = (x[i] - low[i]) / (high[i] - low[i]);
        }
        return result;
    }

    /**
     * Convert a batch of samples to a JSON-serialisable form.
     *
     * <p>★ Python parity ★ — {@code Box.to_jsonable} returns
     * {@code [sample.tolist() for sample in sample_n]}.</p>
     *
     * @param samples the samples to convert
     * @return a list of lists of floats
     */
    @Override
    public Object toJsonable(Iterable<float[]> samples) {
        java.util.List<float[]> out = new java.util.ArrayList<>();
        for (float[] s : samples) {
            out.add(s.clone());
        }
        return out;
    }

    /**
     * Convert a JSON-serialisable form back into a batch of samples.
     *
     * @param samples the JSON-serialisable samples
     * @return the deserialised samples
     */
    @Override
    @SuppressWarnings("unchecked")
    public List<float[]> fromJsonable(List<?> samples) {
        java.util.List<float[]> out = new java.util.ArrayList<>();
        for (Object o : samples) {
            if (o instanceof float[]) {
                out.add(((float[]) o).clone());
            } else if (o instanceof double[]) {
                double[] d = (double[]) o;
                float[] f = new float[d.length];
                for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
                out.add(f);
            } else if (o instanceof Number) {
                out.add(new float[]{(float) ((Number) o).doubleValue()});
            } else if (o instanceof java.util.List) {
                java.util.List<?> l = (java.util.List<?>) o;
                float[] f = new float[l.size()];
                for (int i = 0; i < l.size(); i++) {
                    f[i] = ((Number) l.get(i)).floatValue();
                }
                out.add(f);
            } else {
                throw new Error("Cannot convert " + o + " to a Box sample");
            }
        }
        return out;
    }

    @Override
    public String toString() {
        if (shape.length == 1 && shape[0] == low.length && isBounded()) {
            boolean uniformLow = true;
            boolean uniformHigh = true;
            for (int i = 1; i < low.length; i++) {
                if (low[i] != low[0]) uniformLow = false;
                if (high[i] != high[0]) uniformHigh = false;
            }
            if (uniformLow && uniformHigh) {
                return String.format("Box(%s, %s, %s, %s)",
                        fmt(low[0]), fmt(high[0]), Arrays.toString(shape), boxDtype);
            }
        }
        return String.format("Box(low=%s, high=%s, shape=%s, dtype=%s)",
                Arrays.toString(low), Arrays.toString(high), Arrays.toString(shape), boxDtype);
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Box)) return false;
        Box other = (Box) obj;
        return Arrays.equals(low, other.low) &&
               Arrays.equals(high, other.high) &&
               Arrays.equals(shape, other.shape) &&
               Objects.equals(boxDtype, other.boxDtype);
    }

    @Override
    public int hashCode() {
        int result = 31 + Arrays.hashCode(shape);
        result = 31 * result + Arrays.hashCode(low);
        result = 31 * result + Arrays.hashCode(high);
        result = 31 * result + Objects.hashCode(boxDtype);
        return result;
    }

    /**
     * Cast the low bound into the space's dtype and report boundedness.
     *
     * <h2>★ Python parity ★</h2>
     *
     * <p>Direct port of {@code gymnasium/spaces/box.py}
     * {@code Box._cast_low}:</p>
     *
     * <pre>{@code
     * def _cast_low(self, low, dtype_min):
     *     if is_float_integer(low):
     *         bounded_below = np.full(self.shape, -np.inf < low)
     *         if np.isnan(low):
     *             raise ValueError(f"No low value can be equal to `np.nan`, low={low}")
     *         elif np.isneginf(low):
     *             if self.dtype.kind == "i":  # signed int
     *                 low = dtype_min
     *             elif self.dtype.kind in {"u", "b"}:
     *                 raise ValueError(...)
     *         elif low < dtype_min:
     *             raise ValueError(
     *                 f"Box low is out of bounds of the dtype range, low={low}, min dtype={dtype_min}"
     *             )
     *         low = np.full(self.shape, low, dtype=self.dtype)
     *         return low, bounded_below
     *     else:  # cast for low - array
     *         ...
     *         bounded_below = -np.inf < low
     *         ...
     *         return low.astype(self.dtype), bounded_below
     * }</pre>
     *
     * <p>★ Key behaviours ★</p>
     * <ul>
     *   <li>{@code -inf} is <b>clamped</b> to the dtype minimum for signed
     *       integer dtypes, but is a <b>hard error</b> for unsigned /
     *       boolean dtypes.</li>
     *   <li>{@code NaN} is always an error.</li>
     *   <li>A finite value below the dtype minimum is an error.</li>
     *   <li>{@code bounded_below} is {@code -inf < low}, i.e. an infinite
     *       bound is <i>not</i> bounded even for signed integer dtypes.</li>
     * </ul>
     *
     * @param low the low bound to cast
     * @param dtypeMin the minimum value representable by the dtype
     * @return the cast low bound and the per-element boundedness flags
     * @throws IllegalArgumentException if the bound is invalid for the dtype
     */
    public Object[] castLow(Object low, double dtypeMin) {
        int size = lowBoundSize(low);
        float[] out = new float[size];
        boolean[] bounded = new boolean[size];
        String kind = dtypeKind(boxDtype);

        if (low instanceof Number) {
            double v = ((Number) low).doubleValue();
            if (Double.isNaN(v)) {
                throw new IllegalArgumentException("No low value can be equal to `np.nan`, low=" + low);
            }
            boolean boundedBelow = Double.NEGATIVE_INFINITY < v;
            if (v == Double.NEGATIVE_INFINITY) {
                if (kind.equals("i")) {
                    v = dtypeMin;
                } else if (kind.equals("u") || kind.equals("b")) {
                    throw new IllegalArgumentException(
                            "Box unsigned int dtype don't support `-np.inf`, low=" + low);
                }
            } else if (v < dtypeMin) {
                throw new IllegalArgumentException(
                        "Box low is out of bounds of the dtype range, low=" + low + ", min dtype=" + dtypeMin);
            }
            Arrays.fill(out, (float) v);
            Arrays.fill(bounded, boundedBelow);
        } else if (low instanceof float[]) {
            float[] src = (float[]) low;
            for (int i = 0; i < size; i++) {
                float v = src[i];
                if (Float.isNaN(v)) {
                    throw new IllegalArgumentException("No low value can be equal to `np.nan`, low=" + low);
                }
                bounded[i] = Float.NEGATIVE_INFINITY < v;
                if (v == Float.NEGATIVE_INFINITY) {
                    if (kind.equals("i")) {
                        v = (float) dtypeMin;
                    } else if (kind.equals("u") || kind.equals("b")) {
                        throw new IllegalArgumentException(
                                "Box unsigned int dtype don't support `-np.inf`, low=" + low);
                    }
                } else if (v < dtypeMin && !kind.equals("f")) {
                    throw new IllegalArgumentException(
                            "Box low is out of bounds of the dtype range, low=" + low + ", min dtype=" + dtypeMin);
                }
                out[i] = v;
            }
        } else {
            throw new IllegalArgumentException(
                    "Box low must be a np.ndarray, integer, or float, actual type="
                            + low.getClass().getSimpleName());
        }
        return new Object[]{out, bounded};
    }

    /**
     * Cast the high bound into the space's dtype and report boundedness.
     *
     * <h2>★ Python parity ★</h2>
     *
     * <p>Direct port of {@code gymnasium/spaces/box.py}
     * {@code Box._cast_high}:</p>
     *
     * <pre>{@code
     * def _cast_high(self, high, dtype_max):
     *     if is_float_integer(high):
     *         bounded_above = np.full(self.shape, high < np.inf)
     *         if np.isnan(high):
     *             raise ValueError(...)
     *         elif np.isposinf(high):
     *             if self.dtype.kind == "i":
     *                 high = dtype_max
     *             elif self.dtype.kind in {"u", "b"}:
     *                 raise ValueError(...)
     *         elif high > dtype_max:
     *             raise ValueError(...)
     *         high = np.full(self.shape, high, dtype=self.dtype)
     *         return high, bounded_above
     *     else:
     *         bounded_above = high < np.inf
     *         ...
     *         return high.astype(self.dtype), bounded_above
     * }</pre>
     *
     * @param high the high bound to cast
     * @param dtypeMax the maximum value representable by the dtype
     * @return the cast high bound and the per-element boundedness flags
     * @throws IllegalArgumentException if the bound is invalid for the dtype
     */
    public Object[] castHigh(Object high, double dtypeMax) {
        int size = lowBoundSize(high);
        float[] out = new float[size];
        boolean[] bounded = new boolean[size];
        String kind = dtypeKind(boxDtype);

        if (high instanceof Number) {
            double v = ((Number) high).doubleValue();
            if (Double.isNaN(v)) {
                throw new IllegalArgumentException("No high value can be equal to `np.nan`, high=" + high);
            }
            boolean boundedAbove = v < Double.POSITIVE_INFINITY;
            if (v == Double.POSITIVE_INFINITY) {
                if (kind.equals("i")) {
                    v = dtypeMax;
                } else if (kind.equals("u") || kind.equals("b")) {
                    throw new IllegalArgumentException(
                            "Box unsigned int dtype don't support `np.inf`, high=" + high);
                }
            } else if (v > dtypeMax && !kind.equals("f")) {
                throw new IllegalArgumentException(
                        "Box high is out of bounds of the dtype range, high=" + high + ", max dtype=" + dtypeMax);
            }
            Arrays.fill(out, (float) v);
            Arrays.fill(bounded, boundedAbove);
        } else if (high instanceof float[]) {
            float[] src = (float[]) high;
            for (int i = 0; i < size; i++) {
                float v = src[i];
                if (Float.isNaN(v)) {
                    throw new IllegalArgumentException("No high value can be equal to `np.nan`, high=" + high);
                }
                bounded[i] = v < Float.POSITIVE_INFINITY;
                if (v == Float.POSITIVE_INFINITY) {
                    if (kind.equals("i")) {
                        v = (float) dtypeMax;
                    } else if (kind.equals("u") || kind.equals("b")) {
                        throw new IllegalArgumentException(
                                "Box unsigned int dtype don't support `np.inf`, high=" + high);
                    }
                } else if (v > dtypeMax && !kind.equals("f")) {
                    throw new IllegalArgumentException(
                            "Box high is out of bounds of the dtype range, high=" + high + ", max dtype=" + dtypeMax);
                }
                out[i] = v;
            }
        } else {
            throw new IllegalArgumentException(
                    "Box high must be a np.ndarray, integer, or float, actual type="
                            + high.getClass().getSimpleName());
        }
        return new Object[]{out, bounded};
    }

    @Override
    public void setState(java.util.Map<String, Object> state) {
        super.setState(state);
        if (state == null) {
            return;
        }
        // Legacy support: re-add the "low_repr" / "high_repr" entries if they
        // are missing from the pickled state.
        if (state.containsKey("_low") && low == null) {
            Object v = state.get("_low");
            if (v instanceof float[]) {
                low = (float[]) v;
            }
        }
        if (state.containsKey("_high") && high == null) {
            Object v = state.get("_high");
            if (v instanceof float[]) {
                high = (float[]) v;
            }
        }
    }

    /**
     * The number of elements in a bound.
     *
     * <p>★ Python parity ★ — a scalar bound is broadcast to the shape of the
     * space, while an array bound must already have the right length.</p>
     *
     * @param bound the bound value
     * @return the number of elements the bound expands to
     */
    private int lowBoundSize(Object bound) {
        if (bound instanceof float[]) {
            return ((float[]) bound).length;
        }
        if (bound instanceof Number) {
            return (int) computeSize(shape);
        }
        throw new IllegalArgumentException(
                "Box bound must be a np.ndarray, integer, or float, actual type="
                        + bound.getClass().getSimpleName());
    }

    /**
     * The dtype kind of a numpy-style dtype string.
     *
     * <p>★ Python parity ★ — upstream uses {@code np.dtype.kind}, which is
     * {@code "f"} for floating point, {@code "i"} for signed integers,
     * {@code "u"} for unsigned integers and {@code "b"} for booleans.</p>
     *
     * @param dtypeString the dtype string
     * @return the kind character
     */
    private static String dtypeKind(String dtypeString) {
        if (dtypeString == null || dtypeString.isEmpty()) {
            return "f";
        }
        String d = dtypeString.toLowerCase();
        if (d.startsWith("float") || d.startsWith("f")) {
            return "f";
        }
        if (d.startsWith("uint") || d.startsWith("u")) {
            return "u";
        }
        if (d.startsWith("bool") || d.startsWith("b")) {
            return "b";
        }
        if (d.startsWith("int") || d.startsWith("i")) {
            return "i";
        }
        return "f";
    }

    /**
     * Format a bound the way Python's {@code array_short_repr} does.
     */
    private static String fmt(float v) {
        if (Float.isInfinite(v)) {
            return v > 0 ? "inf" : "-inf";
        }
        return String.valueOf(v);
    }

    private static long computeSize(long[] shape) {
        long size = 1;
        for (long dim : shape) {
            size *= dim;
        }
        return size;
    }
}
