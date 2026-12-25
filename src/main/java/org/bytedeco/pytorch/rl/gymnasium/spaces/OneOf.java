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
 * A space representing a choice between multiple subspaces (OneOf).
 *
 * <p>
 * The OneOf space represents a union type where an element is one of the provided
 * subspaces. Each subspace is identified by an index, and sampling returns an element
 * from the selected subspace along with the index.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Choice between integer 0-4 and 2D point
 * OneOf choiceSpace = new OneOf(Arrays.asList(
 *     new Discrete(5),
 *     new Box(-1.0f, 1.0f, new long[]{2})
 * ));
 *
 * // Sample from the space
 * OneOf.OneOfSample sample = choiceSpace.sample();
 * int mode = sample.getMode();  // Which subspace was selected
 * Object value = sample.getValue();  // The actual sample
 *
 * // Check if a value is valid (in any subspace)
 * boolean valid = choiceSpace.contains(value);
 *
 * // Check if a specific mode-value pair is valid
 * boolean validInMode = choiceSpace.contains(mode, value);
 * }</pre>
 *
 * @see <a href="https://gymnasium.farama.org/api/spaces/oneof/">Gymnasium OneOf Space</a>
 */
public class OneOf extends Space<Object> {

    /** List of subspaces */
    private final List<Space<?>> spaces;

    /** Map from index to space for quick lookup */
    private final Map<Integer, Space<?>> spaceMap;

    /** Optional probabilities for sampling each space */
    private final float[] probabilities;

    /**
     * Create a OneOf space from an array of spaces.
     *
     * @param spaces Array of subspaces
     */
    public OneOf(Space<?>... spaces) {
        this(Arrays.asList(spaces), null);
    }

    /**
     * Create a OneOf space from a list of spaces.
     *
     * @param spaces List of subspaces
     */
    public OneOf(List<Space<?>> spaces) {
        this(spaces, null);
    }

    /**
     * Create a OneOf space with sampling probabilities.
     *
     * @param spaces List of subspaces
     * @param probabilities Sampling probabilities (must sum to 1.0), or null for uniform
     */
    public OneOf(List<Space<?>> spaces, float[] probabilities) {
        super(null);
        validate(spaces);
        
        this.spaces = new ArrayList<>(spaces);
        this.spaceMap = new HashMap<>();
        for (int i = 0; i < spaces.size(); i++) {
            spaceMap.put(i, spaces.get(i));
        }
        
        if (probabilities != null) {
            if (probabilities.length != spaces.size()) {
                throw new IllegalArgumentException(
                    "Probabilities length must match number of spaces");
            }
            this.probabilities = probabilities.clone();
        } else {
            // Uniform distribution
            this.probabilities = new float[spaces.size()];
            Arrays.fill(this.probabilities, 1.0f / spaces.size());
        }
        
        validateProbabilities();
    }

    /**
     * Validate that spaces list is valid.
     */
    private void validate(List<Space<?>> spaces) {
        if (spaces == null || spaces.isEmpty()) {
            throw new IllegalArgumentException("spaces cannot be null or empty");
        }
        for (Space<?> space : spaces) {
            if (space == null) {
                throw new IllegalArgumentException("spaces cannot contain null elements");
            }
        }
    }

    /**
     * Validate that probabilities sum to 1.0.
     */
    private void validateProbabilities() {
        float sum = 0;
        for (float p : probabilities) {
            sum += p;
        }
        if (Math.abs(sum - 1.0f) > 1e-6f) {
            throw new IllegalArgumentException(
                "Probabilities must sum to 1.0, got: " + sum);
        }
    }

    /**
     * Sample a value from a randomly selected subspace.
     *
     * @return A OneOfSample containing mode and value
     */
    public OneOfSample sample() {
        // Select subspace based on probabilities
        int mode = sampleMode();
        Space<?> selectedSpace = spaces.get(mode);
        Object value = selectedSpace.sample();
        
        return new OneOfSample(mode, value);
    }

    /**
     * Sample a mode (subspace index) based on probabilities.
     */
    private int sampleMode() {
        double r = npRandom.nextDouble();
        float cumulative = 0;
        
        for (int i = 0; i < probabilities.length; i++) {
            cumulative += probabilities[i];
            if (r <= cumulative) {
                return i;
            }
        }
        
        return probabilities.length - 1; // Fallback
    }

    /**
     * Sample from a specific subspace.
     *
     * @param mode The subspace index
     * @return A sample from the specified subspace
     */
    public Object sample(int mode) {
        validateMode(mode);
        return spaces.get(mode).sample();
    }

    /**
     * Check if a value is valid in any subspace.
     *
     * <p>
     * Accepts either a bare value (checked against every subspace in order)
     * or a {@link OneOfSample} (only the subspace matching the sample's mode
     * is consulted, mirroring Python gymnasium's behaviour).
     *
     * @param x The value to check
     * @return true if x is valid in at least one subspace
     */
    @Override
    @SuppressWarnings("unchecked")
    public boolean contains(Object x) {
        if (x == null) {
            return false;
        }
        // If the caller hands us a OneOfSample, unwrap it and consult only
        // the subspace indicated by its mode. This matches gymnasium's
        // OneOf.contains semantics and avoids the ClassCastException that
        // arises when a wrapper (e.g. OneOfSample) is forwarded directly
        // to a typed Space<Integer>.contains(Integer).
        if (x instanceof OneOfSample) {
            OneOfSample sample = (OneOfSample) x;
            if (!isValidMode(sample.getMode())) {
                return false;
            }
            return ((Space) spaces.get(sample.getMode())).contains(sample.getValue());
        }
        for (Space<?> space : spaces) {
            if (((Space) space).contains(x)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Check if a value is valid in a specific subspace.
     *
     * @param mode The subspace index
     * @param x The value to check
     * @return true if x is valid in the specified subspace
     */
    @SuppressWarnings("unchecked")
    public boolean contains(int mode, Object x) {
        validateMode(mode);
        return ((Space) spaces.get(mode)).contains(x);
    }

    /**
     * Get the subspace at the given index.
     *
     * @param mode The subspace index
     * @return The subspace at the given index
     */
    public Space<?> getSpace(int mode) {
        validateMode(mode);
        return spaces.get(mode);
    }

    /**
     * Get all subspaces.
     *
     * @return Unmodifiable list of subspaces
     */
    public List<Space<?>> getSpaces() {
        return Collections.unmodifiableList(spaces);
    }

    /**
     * Get the number of subspaces.
     *
     * @return Number of subspaces
     */
    public int getNumSpaces() {
        return spaces.size();
    }

    /**
     * The number of subspaces in this space.
     *
     * <p>★ Python parity ★ — direct port of {@code OneOf.__len__}:</p>
     *
     * <pre>{@code
     * def __len__(self) -> int:
     *     """Get the number of subspaces that are involved in the cartesian product."""
     *     return len(self.spaces)
     * }</pre>
     *
     * @return the number of subspaces
     */
    public int size() {
        return spaces.size();
    }

    /**
     * Get sampling probabilities.
     *
     * @return Copy of the probabilities array
     */
    public float[] getProbabilities() {
        return probabilities.clone();
    }

    /**
     * Validate that a mode index is valid.
     */
    private void validateMode(int mode) {
        if (mode < 0 || mode >= spaces.size()) {
            throw new IllegalArgumentException(
                "Invalid mode: " + mode + ", must be in [0, " + (spaces.size() - 1) + "]");
        }
    }

    /**
     * Non-throwing variant of {@link #validateMode(int)} used by contains().
     */
    private boolean isValidMode(int mode) {
        return mode >= 0 && mode < spaces.size();
    }

    /**
     * Find the mode (subspace index) that contains the given value.
     *
     * @param x The value to find
     * @return The mode index, or -1 if not found in any subspace
     */
    @SuppressWarnings("unchecked")
    public int findMode(Object x) {
        for (int i = 0; i < spaces.size(); i++) {
            if (((Space) spaces.get(i)).contains(x)) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Get the flattened dimension.
     *
     * @return Maximum flattened dimension across all subspaces
     */
    @Override
    public int getDim() {
        int maxDim = 0;
        for (Space<?> space : spaces) {
            maxDim = Math.max(maxDim, space.getDim());
        }
        return maxDim + 1; // +1 for mode index
    }

    @Override
    public String getDtype() {
        return "oneof";
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("OneOf([");
        for (int i = 0; i < spaces.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(spaces.get(i).toString());
        }
        sb.append("])");
        return sb.toString();
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof OneOf)) return false;
        OneOf other = (OneOf) obj;
        if (spaces.size() != other.spaces.size()) return false;
        for (int i = 0; i < spaces.size(); i++) {
            if (!spaces.get(i).equals(other.spaces.get(i))) return false;
        }
        return Arrays.equals(probabilities, other.probabilities);
    }

    @Override
    public int hashCode() {
        int result = 31 + spaces.size();
        result = 31 * result + Arrays.hashCode(probabilities);
        for (Space<?> space : spaces) {
            result = 31 * result + space.hashCode();
        }
        return result;
    }

    /**
     * Represents a sample from a OneOf space, containing the mode and value.
     */
    public static class OneOfSample {
        private final int mode;
        private final Object value;

        public OneOfSample(int mode, Object value) {
            this.mode = mode;
            this.value = value;
        }

        /**
         * Get the mode (subspace index).
         *
         * @return The mode index
         */
        public int getMode() {
            return mode;
        }

        /**
         * Get the sampled value.
         *
         * @return The value from the selected subspace
         */
        public Object getValue() {
            return value;
        }

        /**
         * Get the value as a float array (for Box spaces).
         *
         * @return The value cast to float[], or null if not applicable
         */
        public float[] getValueAsFloatArray() {
            if (value instanceof float[]) {
                return (float[]) value;
            } else if (value instanceof Number) {
                return new float[]{((Number) value).floatValue()};
            }
            return null;
        }

        /**
         * Get the value as an integer (for Discrete spaces).
         *
         * @return The value as an integer, or null if not applicable
         */
        public Integer getValueAsInt() {
            if (value instanceof Integer) {
                return (Integer) value;
            } else if (value instanceof Number) {
                return ((Number) value).intValue();
            }
            return null;
        }

        @Override
        public String toString() {
            return String.format("OneOfSample(mode=%d, value=%s)", mode, value);
        }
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
