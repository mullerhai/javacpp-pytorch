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
 * The Cartesian product of multiple Discrete spaces.
 *
 * <p>
 * Represents a multi-discrete space where each component is an independent
 * discrete variable. Each component has its own number of possible values.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Atari-style actions: [button_count, joystick_x, joystick_y]
 * int[] nvec = new int[]{18, 11, 11};
 * Space<int[]> space = new MultiDiscrete(nvec);
 *
 * // Sample a random joint action
 * int[] action = space.sample();
 *
 * // Check validity
 * boolean valid = space.contains(action);
 * }</pre>
 *
 * @see Discrete
 * @see Box
 */
public class MultiDiscrete extends Space<int[]> {

    /** Number of values for each component */
    private final int[] nvec;

    /** Starting values for each component */
    private int[] startvec;

    /** Dtype string */
    private final String dtype;

    /**
     * Create a MultiDiscrete space from nvec.
     *
     * @param nvec Number of values for each component
     */
    public MultiDiscrete(int[] nvec) {
        this(nvec, null);
    }

    /**
     * Create a MultiDiscrete space with custom starts.
     *
     * @param nvec Number of values for each component
     * @param startvec Starting values for each component
     */
    public MultiDiscrete(int[] nvec, int[] startvec) {
        super(new long[]{nvec.length});
        Objects.requireNonNull(nvec, "nvec cannot be null");

        if (nvec.length == 0) {
            throw new IllegalArgumentException("nvec cannot be empty");
        }

        this.nvec = nvec.clone();

        if (startvec == null) {
            this.startvec = new int[nvec.length];
        } else if (startvec.length != nvec.length) {
            throw new IllegalArgumentException("startvec must have same length as nvec");
        } else {
            this.startvec = startvec.clone();
        }

        this.dtype = "int64";

        validate();
    }

    /**
     * Validate the nvec values.
     */
    private void validate() {
        for (int i = 0; i < nvec.length; i++) {
            if (nvec[i] <= 0) {
                throw new IllegalArgumentException(
                    "nvec values must be positive, got " + Arrays.toString(nvec));
            }
        }
    }

    /**
     * Sample a random action for each component.
     *
     * @return Array of sampled values
     */
    @Override
    public int[] sample() {
        int[] result = new int[nvec.length];
        for (int i = 0; i < nvec.length; i++) {
            result[i] = startvec[i] + npRandom.nextInt(nvec[i]);
        }
        return result;
    }

    /**
     * Sample with masks for each component.
     *
     * @param masks Array of masks, one per component
     * @return Array of sampled values
     */
    public int[] sample(int[][] masks) {
        if (masks == null || masks.length != nvec.length) {
            return sample();
        }

        int[] result = new int[nvec.length];
        for (int i = 0; i < nvec.length; i++) {
            if (masks[i] == null || masks[i].length != nvec[i]) {
                result[i] = startvec[i] + npRandom.nextInt(nvec[i]);
            } else {
                // Sample from masked distribution
                int count = 0;
                for (int m : masks[i]) {
                    if (m != 0) count++;
                }
                if (count == 0) {
                    // ★ Python parity — when no action is valid, Python returns
                    // `sub_start` (the smallest element), *not* a uniformly
                    // random element.  The previous Java port fell back to a
                    // uniform draw, which silently violated the mask.
                    result[i] = startvec[i];
                } else {
                    int choice = npRandom.nextInt(count);
                    int idx = 0;
                    for (int j = 0; j < nvec[i]; j++) {
                        if (masks[i][j] != 0) {
                            if (idx == choice) {
                                result[i] = startvec[i] + j;
                                break;
                            }
                            idx++;
                        }
                    }
                }
            }
        }
        return result;
    }

    /**
     * Check if a value is in the space.
     *
     * @param x The value to check
     * @return true if x is valid
     */
    @Override
    public boolean contains(int[] x) {
        if (x == null || x.length != nvec.length) {
            return false;
        }
        for (int i = 0; i < nvec.length; i++) {
            if (x[i] < startvec[i] || x[i] >= startvec[i] + nvec[i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * Get the nvec (number of values per component).
     *
     * @return Copy of nvec array
     */
    public int[] getNvec() {
        return nvec.clone();
    }

    /**
     * Get the startvec.
     *
     * @return Copy of startvec array
     */
    public int[] getStartvec() {
        return startvec.clone();
    }

    /**
     * Get number of components.
     *
     * @return Number of discrete components
     */
    public int getNumComponents() {
        return nvec.length;
    }

    /**
     * Get the number of values for a component.
     *
     * @param i Component index
     * @return Number of values for component i
     */
    public int getN(int i) {
        return nvec[i];
    }

    /**
     * Get the starting value for a component.
     *
     * @param i Component index
     * @return Starting value for component i
     */
    public int getStart(int i) {
        return startvec[i];
    }

    @Override
    public int getDim() {
        return nvec.length;
    }

    @Override
    public String getDtype() {
        return dtype;
    }

    /**
     * Flatten to a single Discrete space.
     *
     * @return The total number of possible combinations
     */
    public int flatDim() {
        int total = 1;
        for (int n : nvec) {
            total *= n;
        }
        return total;
    }

    /**
     * Flatten a sample to a single index.
     *
     * @param sample The multi-discrete sample
     * @return Flattened index
     */
    public int flatten(int[] sample) {
        int index = 0;
        int multiplier = 1;
        for (int i = 0; i < sample.length; i++) {
            index += (sample[i] - startvec[i]) * multiplier;
            multiplier *= nvec[i];
        }
        return index;
    }

    /**
     * Unflatten an index to a multi-discrete sample.
     *
     * @param flatIndex The flattened index
     * @return The multi-discrete sample
     */
    public int[] unflatten(int flatIndex) {
        int[] sample = new int[nvec.length];
        int remaining = flatIndex;
        for (int i = 0; i < nvec.length; i++) {
            sample[i] = remaining % nvec[i] + startvec[i];
            remaining /= nvec[i];
        }
        return sample;
    }

    @Override
    public String toString() {
        return String.format("MultiDiscrete(%s)", Arrays.toString(nvec));
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof MultiDiscrete)) return false;
        MultiDiscrete other = (MultiDiscrete) obj;
        return Arrays.equals(nvec, other.nvec) &&
               Arrays.equals(startvec, other.startvec);
    }

    @Override
    public int hashCode() {
        int result = 31 + Arrays.hashCode(nvec);
        result = 31 * result + Arrays.hashCode(startvec);
        return result;
    }

    /**
     * Extract a subspace from this {@code MultiDiscrete} space.
     *
     * <p>★ Python parity ★ — direct port of {@code MultiDiscrete.__getitem__}:</p>
     *
     * <pre>{@code
     * def __getitem__(self, index):
     *     nvec = self.nvec[index]
     *     start = self.start[index]
     *
     *     if nvec.ndim == 0:
     *         subspace = Discrete(nvec, start=start, dtype=self.dtype)
     *     else:
     *         subspace = MultiDiscrete(nvec, start=start, dtype=self.dtype)
     *
     *     # you don't need to deepcopy as np random generator call replaces the state not the data
     *     subspace.np_random.bit_generator.state = self.np_random.bit_generator.state
     *
     *     return subspace
     * }</pre>
     *
     * <p>★ Note ★ — the returned subspace <b>shares the bit-generator state</b>
     * with this space, so sampling from the subspace advances the same stream.</p>
     *
     * @param index the component index
     * @return a {@link Discrete} subspace for the requested component
     */
    public Space<?> getSpace(int index) {
        if (index < 0 || index >= nvec.length) {
            throw new IndexOutOfBoundsException("Index " + index + " out of bounds for nvec of length "
                    + nvec.length);
        }
        Discrete subspace = new Discrete(nvec[index], startvec[index], dtype);
        subspace.setNpRandom(npRandom);
        return subspace;
    }

    /**
     * The number of components in this space.
     *
     * <p>★ Python parity ★ — direct port of {@code MultiDiscrete.__len__}.</p>
     *
     * @return the length of {@code nvec}
     */
    public int size() {
        return nvec.length;
    }

    /**
     * Apply a mask to the sampling distribution.
     *
     * <p>★ Python parity ★ — direct port of {@code MultiDiscrete.apply_mask}:</p>
     *
     * <pre>{@code
     * def apply_mask(self, mask: np.ndarray) -> np.ndarray:
     *     assert mask.shape == self.shape
     *     return np.where(mask, self.nvec, 0)
     * }</pre>
     *
     * <p>★ Semantics ★ — a masked-out component contributes {@code 0} choices
     * (so it can never be sampled), while an unmasked component keeps its
     * full range.  This is how {@code MultiDiscrete.sample(mask=...)}
     * restricts the action set.</p>
     *
     * @param mask a mask with the same shape as this space ({@code 1} = allowed)
     * @return the effective number of choices per component
     */
    public int[] applyMask(int[] mask) {
        if (mask == null) {
            throw new IllegalArgumentException("mask cannot be null");
        }
        if (mask.length != nvec.length) {
            throw new IllegalArgumentException(
                    "The mask must have the same shape as the space, expected " + nvec.length
                            + " values, actual: " + mask.length);
        }
        int[] out = new int[mask.length];
        for (int i = 0; i < mask.length; i++) {
            out[i] = mask[i] != 0 ? nvec[i] : 0;
        }
        return out;
    }

    @Override
    public void setState(java.util.Map<String, Object> state) {
        super.setState(state);
        if (state == null) {
            return;
        }
        // Legacy support: "start" was introduced in Gym v0.26 and defaults to
        // all zeros for pickles that predate it.
        // See https://github.com/openai/gym/pull/2470
        if (!state.containsKey("start")) {
            return;
        }
        Object start = state.get("start");
        if (start instanceof int[]) {
            startvec = ((int[]) start).clone();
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
