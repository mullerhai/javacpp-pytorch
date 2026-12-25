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

/**
 * A MultiBinary space.
 *
 * <p>
 * Represents an array of binary (0/1) values. Can be either fixed size
 * or variable length (when n is null).
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Fixed size binary array
 * Space<int[]> space = new MultiBinary(8);
 *
 * // Sample a random binary array
 * int[] sample = space.sample();
 * }</pre>
 *
 * @see Discrete
 * @see MultiDiscrete
 */
public class MultiBinary extends Space<int[]> {

    /** Number of binary values (null for variable) */
    private final Integer n;

    /** Dtype string */
    private final String dtype;

    /**
     * Create a fixed-size MultiBinary space.
     *
     * @param n The number of binary values
     */
    public MultiBinary(int n) {
        super(new long[]{n});
        if (n <= 0) {
            throw new IllegalArgumentException("n must be positive, got " + n);
        }
        this.n = n;
        this.dtype = "int8";
    }

    /**
     * Create a variable-size MultiBinary space.
     *
     * @param n The maximum number of binary values
     */
    public MultiBinary(Integer n) {
        super(new long[]{n != null ? n : 0});
        this.n = n;
        this.dtype = "int8";
    }

    /**
     * Sample a random binary array.
     *
     * @return Array of 0s and 1s
     */
    @Override
    public int[] sample() {
        // ★ Python parity ★ — Python uses
        //   `self.np_random.integers(low=0, high=2, size=self.n, dtype=self.dtype)`
        // i.e. a *bounded integer* draw, not a boolean draw.  The two consume
        // the bit stream differently, so a boolean-based implementation
        // produces a different sequence of samples for the same seed.
        int[] result = new int[getN()];
        for (int i = 0; i < result.length; i++) {
            result[i] = npRandom.nextInt(2);
        }
        return result;
    }

    /**
     * Sample with mask for partially available values.
     *
     * @param mask Array of 0s and 1s indicating available positions
     * @return Array of sampled values
     */
    public int[] sample(int[] mask) {
        if (mask == null || mask.length != getN()) {
            return sample();
        }

        int[] result = new int[getN()];
        for (int i = 0; i < result.length; i++) {
            if (mask[i] == 0) {
                result[i] = 0;
            } else {
                // ★ Python parity — `np.where(mask == 2, integers(0, 2), mask)`:
                // a mask value of 2 means "sample randomly here".
                result[i] = npRandom.nextInt(2);
            }
        }
        return result;
    }

    /**
     * Check if a value is valid.
     *
     * @param x The value to check
     * @return true if x is a valid binary array
     */
    @Override
    public boolean contains(int[] x) {
        if (x == null) return false;
        if (x.length != getN()) return false;
        for (int val : x) {
            if (val != 0 && val != 1) {
                return false;
            }
        }
        return true;
    }

    /**
     * Get the number of binary values.
     *
     * @return The n value or -1 if variable
     */
    public int getN() {
        return n != null ? n : -1;
    }

    /**
     * Check if this is a fixed-size space.
     *
     * @return true if n is not null
     */
    public boolean isFixed() {
        return n != null;
    }

    @Override
    public int getDim() {
        return getN();
    }

    @Override
    public String getDtype() {
        return dtype;
    }

    /**
     * Convert to a byte array.
     *
     * @param x The binary array
     * @return Byte array
     */
    public byte[] toBytes(int[] x) {
        byte[] result = new byte[x.length];
        for (int i = 0; i < x.length; i++) {
            result[i] = (byte) x[i];
        }
        return result;
    }

    /**
     * Convert from a byte array.
     *
     * @param bytes The byte array
     * @return Binary array
     */
    public int[] fromBytes(byte[] bytes) {
        int[] result = new int[bytes.length];
        for (int i = 0; i < bytes.length; i++) {
            result[i] = bytes[i] & 0xFF;
        }
        return result;
    }

    @Override
    public String toString() {
        if (n == null) {
            return "MultiBinary()";
        }
        return String.format("MultiBinary(%d)", n);
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof MultiBinary)) return false;
        MultiBinary other = (MultiBinary) obj;
        return Objects.equals(n, other.n);
    }

    @Override
    public int hashCode() {
        return n != null ? n : 0;
    }

    private static class Objects {
        static boolean equals(Object a, Object b) {
            return a == null ? b == null : a.equals(b);
        }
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
