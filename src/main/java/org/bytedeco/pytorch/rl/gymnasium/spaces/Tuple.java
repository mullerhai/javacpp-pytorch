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
import java.util.Objects;

/**
 * A tuple of Spaces.
 *
 * <p>
 * Represents a fixed-length sequence of Spaces where each component
 * is sampled independently. Unlike Dict, the components are ordered
 * and accessed by index.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Space<?>[] spaces = new Space<?>[]{
 *     new Box(-1, 1, new long[]{4}),
 *     new Discrete(2)
 * };
 * Space<Object[]> space = new Tuple(spaces);
 *
 * // Sample
 * Object[] sample = space.sample();
 * float[] boxPart = (float[]) sample[0];
 * Integer discretePart = (Integer) sample[1];
 * }</pre>
 *
 * @param <T> The type of values in this space (typically Object[])
 */
public class Tuple<T> extends Space<T> {

    /** The subspaces */
    private final Space<?>[] spaces;

    /**
     * Create a Tuple space from an array of subspaces.
     *
     * @param spaces Array of subspaces
     */
    public Tuple(Space<?>[] spaces) {
        super(computeShape(spaces));
        Objects.requireNonNull(spaces, "spaces cannot be null");

        if (spaces.length == 0) {
            throw new IllegalArgumentException("Tuple space cannot be empty");
        }

        this.spaces = spaces.clone();
    }

    /**
     * Sample from each subspace and combine into an array.
     *
     * @return Array of samples
     */
    @Override
    @SuppressWarnings("unchecked")
    public T sample() {
        Object[] result = new Object[spaces.length];
        for (int i = 0; i < spaces.length; i++) {
            result[i] = spaces[i].sample();
        }
        return (T) result;
    }

    /**
     * Check if a value is valid according to all subspaces.
     *
     * @param x The value to check
     * @return true if all components are valid
     */
    @Override
    @SuppressWarnings("unchecked")
    public boolean contains(T x) {
        // ★ Java parity ★ — Python's `Tuple` is a tuple of scalars, and
        // upstream environments such as `Blackjack-v1` return the
        // observation as a plain tuple of ints.  In Java the natural
        // representation of a fixed-length tuple of scalars is a
        // primitive array (`int[]`, `float[]`, ...), so those must be
        // accepted as well as the boxed `Object[]`.
        Object[] arr = asComponents(x);
        if (arr == null) {
            return false;
        }

        if (arr.length != spaces.length) {
            return false;
        }

        for (int i = 0; i < spaces.length; i++) {
            Object value = arr[i];
            Space<?> space = spaces[i];
            if (value == null || !spaceContains(space, value)) {
                return false;
            }
        }
        return true;
    }

    /**
     * View a tuple observation as an array of components.
     *
     * <p>Accepts the boxed {@code Object[]} form as well as the primitive
     * array forms ({@code int[]}, {@code long[]}, {@code float[]},
     * {@code double[]}) that Java uses to represent a fixed-length tuple of
     * scalars.</p>
     *
     * @param x the observation
     * @return the components, or {@code null} when the value cannot be a tuple
     */
    private static Object[] asComponents(Object x) {
        if (x instanceof Object[]) {
            return (Object[]) x;
        }
        if (x instanceof int[]) {
            int[] a = (int[]) x;
            Object[] out = new Object[a.length];
            for (int i = 0; i < a.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        if (x instanceof long[]) {
            long[] a = (long[]) x;
            Object[] out = new Object[a.length];
            for (int i = 0; i < a.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        if (x instanceof float[]) {
            float[] a = (float[]) x;
            Object[] out = new Object[a.length];
            for (int i = 0; i < a.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        if (x instanceof double[]) {
            double[] a = (double[]) x;
            Object[] out = new Object[a.length];
            for (int i = 0; i < a.length; i++) {
                out[i] = a[i];
            }
            return out;
        }
        return null;
    }

    /**
     * Helper to check if a space contains a value (avoiding wildcard issues).
     */
    @SuppressWarnings("unchecked")
    private static boolean spaceContains(Space<?> space, Object value) {
        if (space instanceof Box) {
            return ((Box) space).contains((float[]) value);
        } else if (space instanceof Discrete) {
            if (value instanceof Integer) {
                return ((Discrete) space).contains((Integer) value);
            } else if (value instanceof Long) {
                return ((Discrete) space).contains(((Long) value).intValue());
            }
        } else if (space instanceof MultiDiscrete) {
            if (value instanceof int[]) {
                return ((MultiDiscrete) space).contains((int[]) value);
            }
        }
        return false;
    }

    /**
     * Get the subspaces.
     *
     * @return Copy of spaces array
     */
    public Space<?>[] getSpaces() {
        return spaces.clone();
    }

    /**
     * Get a specific subspace.
     *
     * @param index The subspace index
     * @return The space at that index
     */
    public Space<?> getSpace(int index) {
        return spaces[index];
    }

    /**
     * Get the number of components.
     *
     * @return Number of subspaces
     */
    public int size() {
        return spaces.length;
    }

    @Override
    public int getDim() {
        int total = 0;
        for (Space<?> space : spaces) {
            total += space.getDim();
        }
        return total;
    }

    @Override
    public String getDtype() {
        return "tuple";
    }

    /**
     * Flatten the tuple to a single array.
     *
     * @param x The tuple to flatten
     * @return Flattened array
     */
    @SuppressWarnings("unchecked")
    public float[] flatten(T x) {
        if (!(x instanceof Object[])) {
            throw new IllegalArgumentException("Expected Object[], got " + x.getClass());
        }
        Object[] arr = (Object[]) x;

        int totalDim = getDim();
        float[] result = new float[totalDim];
        int idx = 0;

        for (int i = 0; i < arr.length; i++) {
            Object value = arr[i];

            if (value instanceof float[]) {
                float[] farr = (float[]) value;
                System.arraycopy(farr, 0, result, idx, farr.length);
                idx += farr.length;
            } else if (value instanceof double[]) {
                double[] darr = (double[]) value;
                for (double v : darr) {
                    result[idx++] = (float) v;
                }
            } else if (value instanceof int[]) {
                int[] iarr = (int[]) value;
                for (int v : iarr) {
                    result[idx++] = v;
                }
            } else if (value instanceof Integer) {
                result[idx++] = (Integer) value;
            } else if (value instanceof Float) {
                result[idx++] = (Float) value;
            } else if (value instanceof Double) {
                result[idx++] = ((Double) value).floatValue();
            } else if (value instanceof Long) {
                result[idx++] = ((Long) value).floatValue();
            }
        }
        return result;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("Tuple(");
        for (int i = 0; i < spaces.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(spaces[i].toString());
        }
        sb.append(")");
        return sb.toString();
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Tuple)) return false;
        Tuple<?> other = (Tuple<?>) obj;
        return Arrays.equals(spaces, other.spaces);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(spaces);
    }

    private static long[] computeShape(Space<?>[] spaces) {
        // Tuple doesn't have a simple shape, return empty
        return new long[0];
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — {@code all(space.is_np_flattenable for space in self.spaces)}.</p>
     *
     * @return {@code true} if every subspace is numpy-flattenable
     */
    @Override
    public boolean isNpFlattenable() {
        for (Space<?> s : spaces) {
            if (!s.isNpFlattenable()) {
                return false;
            }
        }
        return true;
    }

}
