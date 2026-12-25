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

import java.util.List;
import java.util.Objects;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.error.Error;

/**
 * A discrete space.
 *
 * <p>
 * Represents a finite set of integers {start, start + 1, ..., start + n - 1}.
 * This is the most common space for discrete action environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/spaces/discrete.py}.  The sampling is
 * bit-exact with Python:</p>
 *
 * <pre>{@code
 *   # uniform sampling
 *   return self.start + self.np_random.integers(self.n, dtype=self.dtype.type)
 *
 *   # mask sampling
 *   return self.start + self.np_random.choice(np.where(valid_action_mask)[0])
 *
 *   # probability sampling
 *   return self.start + self.np_random.choice(np.arange(self.n), p=probability)
 * }</pre>
 *
 * <p>The previous Java port sampled with {@code java.util.SplittableRandom},
 * so {@code space.sample()} returned a completely different sequence than
 * Python's for the same seed.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // 2D discrete space (like CartPole actions)
 * Space<Integer> space = new Discrete(2);
 *
 * // Sample a random action
 * Integer action = space.sample();
 *
 * // Check if valid
 * boolean valid = space.contains(action);
 * }</pre>
 *
 * @see Box
 * @see MultiDiscrete
 */
public class Discrete extends Space<Integer> {

    /** The number of possible values. */
    private final int n;

    /** The starting value (default 0). */
    private final int start;

    /** The dtype string. */
    private final String discreteDtype;

    /**
     * Create a Discrete space from 0 to n-1.
     *
     * @param n The number of possible values
     * @throws IllegalArgumentException if n <= 0
     */
    public Discrete(int n) {
        this(n, 0);
    }

    /**
     * Create a Discrete space from 0 to n-1 with an explicit dtype.
     *
     * @param n The number of possible values
     * @param dtype the numpy dtype string (e.g. {@code "int64"}, {@code "int32"})
     * @throws IllegalArgumentException if n <= 0
     */
    public Discrete(int n, String dtype) {
        this(n, 0, dtype);
    }

    /**
     * Create a Discrete space from start to start + n - 1.
     *
     * @param n The number of possible values
     * @param start The starting value
     * @throws IllegalArgumentException if n <= 0
     */
    public Discrete(int n, int start) {
        this(n, start, "int64");
    }

    /**
     * Create a Discrete space from start to start + n - 1 with an explicit dtype.
     *
     * @param n The number of possible values
     * @param start The starting value
     * @param dtype the numpy dtype string
     * @throws IllegalArgumentException if n <= 0
     */
    public Discrete(int n, int start, String dtype) {
        super(new long[]{1}, dtype);
        if (n <= 0) {
            throw new IllegalArgumentException("n (counts) have to be positive, actual value: " + n);
        }
        this.n = n;
        this.start = start;
        this.discreteDtype = dtype;
    }

    /**
     * Sample a random value from the space.
     *
     * <p>★ Python parity ★ — {@code self.start + self.np_random.integers(self.n,
     * dtype=self.dtype.type)}.</p>
     *
     * @return A random integer in [start, start + n)
     */
    @Override
    public Integer sample() {
        return start + npRandom.nextInt(n);
    }

    /**
     * Sample with mask for partially available actions.
     *
     * <p>★ Python parity ★ — Python samples uniformly from the indices where
     * the mask is {@code 1} using {@code np_random.choice(np.where(mask)[0])},
     * and returns {@code start} when no action is available.</p>
     *
     * @param mask Array of 0s and 1s indicating available actions
     * @return A random available action
     */
    public Integer sample(int[] mask) {
        if (mask == null || mask.length != n) {
            return sample();
        }

        int count = 0;
        for (int m : mask) {
            if (m != 0) count++;
        }

        if (count == 0) {
            // Python returns `self.start` when no action is available.
            return start;
        }

        // `np_random.choice(np.where(valid_action_mask)[0])` draws the index
        // uniformly and then maps it to the k-th valid position.
        int choice = npRandom.nextInt(count);
        int idx = 0;
        for (int i = 0; i < n; i++) {
            if (mask[i] != 0) {
                if (idx == choice) {
                    return start + i;
                }
                idx++;
            }
        }

        return start + n - 1; // Fallback (shouldn't reach here)
    }

    /**
     * Sample from a probability distribution.
     *
     * <p>★ Python parity ★ — Python validates that the probabilities lie in
     * {@code [0, 1]} and sum to 1, normalises them and then calls
     * {@code np_random.choice(np.arange(self.n), p=probability)}.</p>
     *
     * @param probabilities Array of probabilities for each action
     * @return A sampled action based on probabilities
     * @throws Error if the probabilities are invalid
     */
    public Integer sample(double[] probabilities) {
        if (probabilities == null || probabilities.length != n) {
            return sample();
        }
        double sum = 0.0;
        for (double p : probabilities) {
            if (p < 0.0 || p > 1.0) {
                throw new Error("All values of the sample probability should be between 0 and 1, actual values: "
                        + java.util.Arrays.toString(probabilities));
            }
            sum += p;
        }
        if (Math.abs(sum - 1.0) > 1e-8) {
            throw new Error("The sum of the sample probability should be equal to 1, actual sum: " + sum);
        }
        return start + npRandom.choiceWeighted(probabilities);
    }

    @Override
    public Integer sample(Object mask, double[] probability) {
        if (mask != null && probability != null) {
            throw new Error("Only one of `mask` or `probability` can be provided, actual values: mask="
                    + mask + ", probability=" + java.util.Arrays.toString(probability));
        }
        if (mask != null) {
            if (mask instanceof int[]) {
                return sample((int[]) mask);
            }
            throw new Error("The expected type of the sample mask is int[], actual type: "
                    + mask.getClass().getName());
        }
        if (probability != null) {
            return sample(probability);
        }
        return sample();
    }

    /**
     * Check if a value is in the space.
     *
     * @param x The value to check
     * @return true if x is in [start, start + n)
     */
    @Override
    public boolean contains(Integer x) {
        if (x == null) return false;
        return x >= start && x < start + n;
    }

    /**
     * Check if an int value is in the space.
     *
     * @param x The value to check
     * @return true if x is in [start, start + n)
     */
    public boolean contains(int x) {
        return x >= start && x < start + n;
    }

    /**
     * Get the number of possible values.
     *
     * @return The n value
     */
    public int getN() {
        return n;
    }

    /**
     * Get the starting value.
     *
     * @return The start value
     */
    public int getStart() {
        return start;
    }

    /**
     * Get the end value (exclusive).
     *
     * @return start + n
     */
    public int getEnd() {
        return start + n;
    }

    @Override
    public int getDim() {
        return 1;
    }

    @Override
    public String getDtype() {
        return discreteDtype;
    }

    @Override
    public boolean isNpFlattenable() {
        return true;
    }

    /**
     * Convert a sample to its "one-hot" representation.
     *
     * @param sample The sample value
     * @return One-hot float array of length n
     */
    public float[] oneHot(Integer sample) {
        float[] oneHot = new float[n];
        if (contains(sample)) {
            oneHot[sample - start] = 1.0f;
        }
        return oneHot;
    }

    /**
     * Convert a sample to its index (0 to n-1).
     *
     * @param sample The sample value
     * @return Index in [0, n)
     */
    public int toIndex(Integer sample) {
        return sample - start;
    }

    /**
     * Convert an index to a sample value.
     *
     * @param index Index in [0, n)
     * @return Sample value in [start, start + n)
     */
    public int fromIndex(int index) {
        return start + index;
    }

    /**
     * Convert a batch of samples to a JSON-serialisable form.
     *
     * <p>★ Python parity ★ — {@code Discrete.to_jsonable} returns
     * {@code [int(x) for x in sample_n]}.</p>
     *
     * @param samples the samples to convert
     * @return a list of ints
     */
    @Override
    public Object toJsonable(Iterable<Integer> samples) {
        java.util.List<Integer> out = new java.util.ArrayList<>();
        for (Integer s : samples) {
            out.add(s);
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
    public List<Integer> fromJsonable(List<?> samples) {
        java.util.List<Integer> out = new java.util.ArrayList<>();
        for (Object o : samples) {
            out.add(((Number) o).intValue());
        }
        return out;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("Discrete(").append(n);
        if (start != 0) {
            sb.append(", start=").append(start);
        }
        if (!"int64".equals(discreteDtype)) {
            sb.append(", dtype=").append(discreteDtype);
        }
        return sb.append(')').toString();
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Discrete)) return false;
        Discrete other = (Discrete) obj;
        return n == other.n && start == other.start
                && Objects.equals(discreteDtype, other.discreteDtype);
    }

    @Override
    public int hashCode() {
        return Objects.hash(n, start, discreteDtype);
    }
}
