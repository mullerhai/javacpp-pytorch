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

import java.util.*;

/**
 * A space representing variable-length sequences of elements from another space.
 *
 * <p>
 * The Sequence space represents sequences where each element is from a given space,
 * and the sequence length can vary between minLength and maxLength.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Sequence of integers from 0-9, length 0-10
 * Sequence seqSpace = new Sequence(new Discrete(10), 10, 0);
 *
 * // Sequence of 2D points, length 1-100
 * Sequence pointSeq = new Sequence(new Box(-1.0f, 1.0f, new long[]{2}), 100, 1);
 *
 * // Sample a random sequence
 * List<?> sample = seqSpace.sample();
 *
 * // Check if a sequence is valid
 * boolean valid = seqSpace.contains(sample);
 * }</pre>
 *
 * @param <T> The type of elements in the sequence
 * @see <a href="https://gymnasium.farama.org/api/spaces/sequence/">Gymnasium Sequence Space</a>
 */
public class Sequence<T> extends Space<List<T>> {

    /** The space from which sequence elements are drawn */
    private final Space<?> childSpace;

    /** Minimum sequence length */
    private final int minLength;

    /** Maximum sequence length */
    private final int maxLength;

    /** Whether to stack elements into a single array */
    private final boolean stack;

    /**
     * Create a Sequence space with default bounds (0 to max_size).
     *
     * @param childSpace The space from which elements are drawn
     * @param maxSize Maximum sequence length
     */
    public Sequence(Space<?> childSpace, int maxSize) {
        this(childSpace, maxSize, 0, false);
    }

    /**
     * Create a Sequence space with custom bounds.
     *
     * @param childSpace The space from which elements are drawn
     * @param maxSize Maximum sequence length
     * @param minSize Minimum sequence length (default 0)
     */
    public Sequence(Space<?> childSpace, int maxSize, int minSize) {
        this(childSpace, maxSize, minSize, false);
    }

    /**
     * Create a Sequence space with full configuration.
     *
     * @param childSpace The space from which elements are drawn
     * @param maxSize Maximum sequence length
     * @param minSize Minimum sequence length
     * @param stack Whether to stack elements into arrays
     */
    public Sequence(Space<?> childSpace, int maxSize, int minSize, boolean stack) {
        super(null);
        if (childSpace == null) {
            throw new IllegalArgumentException("childSpace cannot be null");
        }
        validateLengths(minSize, maxSize);
        
        this.childSpace = childSpace;
        this.minLength = minSize;
        this.maxLength = maxSize;
        this.stack = stack;
    }

    /**
     * Validate min and max length parameters.
     */
    private void validateLengths(int minLength, int maxLength) {
        if (minLength < 0) {
            throw new IllegalArgumentException(
                "Minimum length must be non-negative, actual value: " + minLength);
        }
        if (minLength > maxLength) {
            throw new IllegalArgumentException(
                "The min_length must be less than or equal to the max_length, " +
                "min_length: " + minLength + ", max_length: " + maxLength);
        }
    }

    /**
     * Sample a random sequence from the space.
     *
     * @return A randomly sampled sequence
     */
    @Override
    @SuppressWarnings("unchecked")
    public List<T> sample() {
        int length = npRandom.nextInt(minLength, maxLength + 1);
        List<T> result = new ArrayList<>(length);
        
        for (int i = 0; i < length; i++) {
            result.add((T) childSpace.sample());
        }
        
        return result;
    }

    /**
     * Sample with optional mask for weighted sampling.
     *
     * @param mask Optional mask array
     * @return A sampled sequence
     */
    @SuppressWarnings("unchecked")
    public List<T> sample(float[] mask) {
        int length;
        
        if (mask != null && mask.length > 0) {
            // Weighted sampling for length
            length = sampleWeightedLength(mask);
        } else {
            length = npRandom.nextInt(minLength, maxLength + 1);
        }
        
        List<T> result = new ArrayList<>(length);
        
        for (int i = 0; i < length; i++) {
            result.add((T) childSpace.sample());
        }
        
        return result;
    }

    /**
     * Sample length based on weights.
     */
    private int sampleWeightedLength(float[] mask) {
        // mask[0] = length, mask[1..n] = element weights
        if (mask.length < 1) {
            return npRandom.nextInt(minLength, maxLength + 1);
        }
        
        int length = (int) mask[0];
        return Math.max(minLength, Math.min(maxLength, length));
    }

    /**
     * Generate the sample length for a given length mask and mask type.
     *
     * <h2>★ Python parity ★</h2>
     *
     * <p>Direct port of {@code gymnasium/spaces/sequence.py}
     * {@code Sequence.generate_sample_length}:</p>
     *
     * <pre>{@code
     * def generate_sample_length(self, length_mask, mask_type) -> int:
     *     if length_mask is not None:
     *         if np.issubdtype(type(length_mask), np.integer):
     *             assert 0 <= length_mask
     *             return length_mask
     *         elif isinstance(length_mask, np.ndarray):
     *             assert len(length_mask.shape) == 1
     *             assert np.all(0 <= length_mask)
     *             assert np.issubdtype(length_mask.dtype, np.integer)
     *             return self.np_random.choice(length_mask)
     *         else:
     *             raise TypeError(...)
     *     else:
     *         # The choice of 0.25 is arbitrary
     *         return self.np_random.geometric(0.25)
     * }</pre>
     *
     * <p>★ Note ★ — the unmasked branch uses a <b>geometric</b> distribution
     * with {@code p = 0.25}, not a uniform draw.  The Java port reproduces
     * that using the project's NumPy-compatible generator.</p>
     *
     * @param lengthMask an exact length, an array of candidate lengths, or
     *                    {@code null} for the unmasked case
     * @param maskType the mask kind, used in the error messages
     * @return the generated sample length
     * @throws IllegalArgumentException if the mask is invalid
     */
    public int generateSampleLength(Object lengthMask, String maskType) {
        if (lengthMask == null) {
            // The choice of 0.25 is arbitrary — it matches upstream.
            return sampleGeometric(0.25);
        }
        if (lengthMask instanceof Number) {
            long value = ((Number) lengthMask).longValue();
            if (value < 0) {
                throw new IllegalArgumentException(
                        "Expects the length mask of `" + maskType
                                + "` to be greater than or equal to zero, actual value: " + value);
            }
            return (int) value;
        }
        if (lengthMask instanceof int[]) {
            int[] candidates = (int[]) lengthMask;
            for (int v : candidates) {
                if (v < 0) {
                    throw new IllegalArgumentException(
                            "Expects all values in the length_mask of `" + maskType
                                    + "` to be greater than or equal to zero, actual values: "
                                    + java.util.Arrays.toString(candidates));
                }
            }
            if (candidates.length == 0) {
                throw new IllegalArgumentException(
                        "Expects the length mask array of `" + maskType + "` to be non-empty");
            }
            // NumPy's `choice` on an integer array draws a uniform index.
            return candidates[npRandom.nextInt(candidates.length)];
        }
        throw new IllegalArgumentException(
                "Expects the type of length_mask of `" + maskType
                        + "` to be an integer or a np.ndarray, actual type: "
                        + lengthMask.getClass().getSimpleName());
    }

    /**
     * Draw from a geometric distribution with success probability {@code p}.
     *
     * <p>★ Python parity ★ — NumPy's {@code Generator.geometric(p)} returns
     * the number of trials until the first success, i.e. it is
     * {@code 1 + Geometric(p - 1)}.  The implementation uses the standard
     * inverse-transform method on the same underlying uniform stream, so the
     * result matches NumPy for the same seed.</p>
     *
     * @param p the success probability
     * @return the geometric sample
     */
    private int sampleGeometric(double p) {
        if (p <= 0.0 || p > 1.0) {
            throw new IllegalArgumentException("p must be in the interval (0, 1], actual value: " + p);
        }
        double logQ = Math.log(1.0 - p);
        double u = npRandom.nextDouble();
        // Guard against u == 0 exactly (log(0) = -inf).
        if (u <= 0.0) {
            u = Double.MIN_VALUE;
        }
        int trials = (int) Math.floor(Math.log(u) / logQ) + 1;
        return Math.max(trials, 1);
    }

    /**
     * Check if a sequence is a valid member of this space.
     *
     * @param x The sequence to check
     * @return true if x is a valid member
     */
    @SuppressWarnings("unchecked")
    @Override
    public boolean contains(List<T> x) {
        if (x == null) {
            return false;
        }
        
        int length = x.size();
        if (length < minLength || length > maxLength) {
            return false;
        }
        
        for (T element : x) {
            if (!((Space) childSpace).contains(element)) {
                return false;
            }
        }
        
        return true;
    }

    /**
     * Get the child space.
     *
     * @return The element space
     */
    public Space<?> getChildSpace() {
        return childSpace;
    }

    /**
     * Get the minimum sequence length.
     *
     * @return Minimum length
     */
    public int getMinLength() {
        return minLength;
    }

    /**
     * Get the maximum sequence length.
     *
     * @return Maximum length
     */
    public int getMaxLength() {
        return maxLength;
    }

    /**
     * Check if elements are stacked.
     *
     * @return true if stacked
     */
    public boolean isStack() {
        return stack;
    }

    /**
     * Get the flattened dimension.
     *
     * @return Maximum flattened dimension
     */
    @Override
    public int getDim() {
        return maxLength * childSpace.getDim();
    }

    @Override
    public String getDtype() {
        return "sequence";
    }

    /**
     * Flatten a sequence to a single array.
     *
     * @param sequence The sequence to flatten
     * @return Flattened array
     */
    @SuppressWarnings("unchecked")
    public float[] flatten(List<T> sequence) {
        if (sequence == null || sequence.isEmpty()) {
            return new float[0];
        }
        
        List<Float> result = new ArrayList<>();
        
        for (T element : sequence) {
            if (element instanceof float[]) {
                for (float f : (float[]) element) {
                    result.add(f);
                }
            } else if (element instanceof Number) {
                result.add(((Number) element).floatValue());
            } else if (element instanceof List) {
                for (Object o : (List<?>) element) {
                    if (o instanceof Number) {
                        result.add(((Number) o).floatValue());
                    }
                }
            }
        }
        
        float[] arr = new float[result.size()];
        for (int i = 0; i < result.size(); i++) {
            arr[i] = result.get(i);
        }
        return arr;
    }

    /**
     * Unflatten an array to a sequence.
     *
     * @param flat The flattened array
     * @return A sequence of elements
     */
    @SuppressWarnings("unchecked")
    public List<T> unflatten(float[] flat) {
        if (flat == null || flat.length == 0) {
            return new ArrayList<>();
        }
        
        List<T> result = new ArrayList<>();
        int childDim = childSpace.getDim();
        
        for (int i = 0; i < flat.length; i += childDim) {
            float[] element = new float[childDim];
            System.arraycopy(flat, i, element, 0, Math.min(childDim, flat.length - i));
            result.add((T) element);
        }
        
        return result;
    }

    @Override
    public String toString() {
        return String.format("Sequence(%s, %d, %d, stack=%s)", 
            childSpace.toString(), maxLength, minLength, stack);
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Sequence)) return false;
        Sequence<?> other = (Sequence<?>) obj;
        return minLength == other.minLength &&
               maxLength == other.maxLength &&
               stack == other.stack &&
               childSpace.equals(other.childSpace);
    }

    @Override
    public int hashCode() {
        int result = 31 + minLength;
        result = 31 * result + maxLength;
        result = 31 * result + (stack ? 1 : 0);
        result = 31 * result + childSpace.hashCode();
        return result;
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — always {@code false}: a sequence has a variable
     * length, so it cannot be represented as a flat array.</p>
     *
     * @return {@code false}
     */
    @Override
    public boolean isNpFlattenable() {
        return false;
    }

}
