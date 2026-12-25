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

import org.bytedeco.pytorch.data.numpy.NPRandomGen;

import java.util.*;

/**
 * A space representing textual strings comprised of characters from a given charset.
 *
 * <p>
 * The Text space generates and validates strings where each character must be from
 * a specified character set, and the string length must be between min_length and max_length.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Default alphanumeric text space (length 1-10)
 * Text textSpace = new Text(10);
 *
 * // Custom text space with digits only (length 5-20)
 * Text digitSpace = new Text(20, 5, "0123456789");
 *
 * // Sample a random string
 * String sample = textSpace.sample();
 *
 * // Check if a string is valid
 * boolean valid = textSpace.contains("hello");
 * }</pre>
 *
 * @see <a href="https://gymnasium.farama.org/api/spaces/text/">Gymnasium Text Space</a>
 */
public class Text extends Space<String> {

    /** Minimum text length (inclusive) */
    private final int minLength;

    /** Maximum text length (inclusive) */
    private final int maxLength;

    /** Character set as a set of single characters */
    private final Set<Character> characterSet;

    /** Character list for indexed access */
    private final char[] characterList;

    /** Map from character to index */
    private final Map<Character, Integer> characterIndex;

    /** Character string for display */
    private final String characterString;

    /** Default alphanumeric character set */
    public static final String ALPHANUMERIC = 
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    /**
     * Create a Text space with default alphanumeric charset.
     *
     * @param maxLength Maximum text length (inclusive)
     */
    public Text(int maxLength) {
        this(maxLength, 1, ALPHANUMERIC, null);
    }

    /**
     * Create a Text space with default charset.
     *
     * @param maxLength Maximum text length (inclusive)
     * @param minLength Minimum text length (inclusive, default 1)
     */
    public Text(int maxLength, int minLength) {
        this(maxLength, minLength, ALPHANUMERIC, null);
    }

    /**
     * Create a Text space with custom charset.
     *
     * @param maxLength Maximum text length (inclusive)
     * @param minLength Minimum text length (inclusive)
     * @param charset Character set string
     * @param seed Random seed (may be null)
     */
    public Text(int maxLength, int minLength, String charset, Long seed) {
        super(null); // Text has dynamic shape
        validateLengths(minLength, maxLength);
        
        this.minLength = minLength;
        this.maxLength = maxLength;
        
        // Build character set and related data structures
        this.characterSet = buildCharacterSet(charset);
        // Convert sorted character set to char array
        char[] sortedChars = new char[this.characterSet.size()];
        int idx = 0;
        for (char c : this.characterSet) {
            sortedChars[idx++] = c;
        }
        java.util.Arrays.sort(sortedChars);
        this.characterList = sortedChars;
        
        this.characterIndex = new HashMap<>();
        for (int i = 0; i < characterList.length; i++) {
            characterIndex.put(characterList[i], i);
        }
        
        this.characterString = new String(characterList);
        
        // Set seed if provided
        if (seed != null) {
            this.npRandom = NPRandomGen.defaultRng(seed);
        }
    }

    /**
     * Validate min and max length parameters.
     */
    private void validateLengths(int minLength, int maxLength) {
        if (minLength < 0) {
            throw new IllegalArgumentException(
                "Minimum text length must be non-negative, actual value: " + minLength);
        }
        if (minLength > maxLength) {
            throw new IllegalArgumentException(
                "The min_length must be less than or equal to the max_length, " +
                "min_length: " + minLength + ", max_length: " + maxLength);
        }
    }

    /**
     * Build character set from charset string, removing duplicates.
     */
    private Set<Character> buildCharacterSet(String charset) {
        if (charset == null || charset.isEmpty()) {
            throw new IllegalArgumentException("Charset cannot be null or empty");
        }
        
        // Remove duplicates while preserving order
        Set<Character> result = new LinkedHashSet<>();
        for (char c : charset.toCharArray()) {
            result.add(c);
        }
        
        if (result.isEmpty()) {
            throw new IllegalArgumentException("Charset must contain at least one character");
        }
        
        return result;
    }

    /**
     * Sample a random string from the space.
     *
     * @return A randomly sampled string
     */
    @Override
    public String sample() {
        int length = npRandom.nextInt(minLength, maxLength + 1);
        StringBuilder sb = new StringBuilder(length);
        
        for (int i = 0; i < length; i++) {
            int charIndex = npRandom.nextInt(characterList.length);
            sb.append(characterList[charIndex]);
        }
        
        return sb.toString();
    }

    /**
     * Sample with optional mask.
     *
     * @param mask Optional tuple of (length, character mask) or null for uniform sampling
     * @return A sampled string
     */
    public String sample(int[] mask) {
        if (mask == null) {
            return sample();
        }
        
        int length;
        float[] charProbs;
        
        if (mask.length == 1) {
            // Only length specified
            length = mask[0];
            charProbs = null;
        } else if (mask.length == characterList.length + 1) {
            // Both length and character probabilities specified
            length = mask[0];
            charProbs = new float[characterList.length];
            for (int i = 0; i < characterList.length; i++) {
                charProbs[i] = mask[i + 1];
            }
        } else {
            throw new IllegalArgumentException(
                "Mask should be either [length] or [length, char1_prob, char2_prob, ...]");
        }
        
        if (length < minLength || length > maxLength) {
            throw new IllegalArgumentException(
                "Length must be between min_length (" + minLength + ") and max_length (" + maxLength + "), got: " + length);
        }
        
        StringBuilder sb = new StringBuilder(length);
        
        for (int i = 0; i < length; i++) {
            int charIndex;
            if (charProbs == null) {
                charIndex = npRandom.nextInt(characterList.length);
            } else {
                // Weighted sampling
                charIndex = sampleWeightedIndex(charProbs);
            }
            sb.append(characterList[charIndex]);
        }
        
        return sb.toString();
    }

    /**
     * Validate a sampling mask.
     *
     * <h2>★ Python parity ★</h2>
     *
     * <p>Direct port of {@code gymnasium/spaces/text.py}
     * {@code Text._validate_mask}:</p>
     *
     * <pre>{@code
     * def _validate_mask(self, mask, expected_dtype, mask_type):
     *     assert isinstance(mask, tuple)
     *     assert len(mask) == 2
     *     length, charlist_mask = mask
     *
     *     if length is not None:
     *         assert np.issubdtype(type(length), np.integer)
     *         assert self.min_length <= length <= self.max_length
     *     if charlist_mask is not None:
     *         assert isinstance(charlist_mask, np.ndarray)
     *         assert charlist_mask.dtype == expected_dtype
     *         assert charlist_mask.shape == (len(self.character_set),)
     *
     *     return length, charlist_mask
     * }</pre>
     *
     * <p>The Java port models Python's {@code (length, charlist_mask)} tuple as
     * a pair of arguments, and returns the validated pair in a
     * {@code {length, charlistMask}} map.</p>
     *
     * @param length the requested sample length, or {@code -1} for {@code None}
     * @param charlistMask the per-character mask, or {@code null} for
     *                     {@code None}
     * @param maskType the mask kind, used in the error messages
     * @return a map with the validated {@code "length"} and
     *         {@code "charlistMask"} entries
     * @throws IllegalArgumentException if the mask is invalid
     */
    public java.util.Map<String, Object> validateMask(int length, double[] charlistMask, String maskType) {
        if (length >= 0) {
            if (length < minLength || length > maxLength) {
                throw new IllegalArgumentException(
                        "Expects the Text sample length be between " + minLength + " and " + maxLength
                                + ", actual length: " + length);
            }
        }
        if (charlistMask != null) {
            if (charlistMask.length != characterList.length) {
                throw new IllegalArgumentException(
                        "expects the Text sample `" + maskType + "` to be (" + characterList.length
                                + "), actual shape: (" + charlistMask.length + ")");
            }
            if (maskType.equals("mask")) {
                for (double v : charlistMask) {
                    if (v != 0.0 && v != 1.0) {
                        throw new IllegalArgumentException(
                                "Expects all mask values to 0 or 1, actual values: "
                                        + java.util.Arrays.toString(charlistMask));
                    }
                }
            } else {
                double sum = 0.0;
                for (double v : charlistMask) {
                    if (v < 0.0 || v > 1.0) {
                        throw new IllegalArgumentException(
                                "Expects all probability mask values to be within 0 and 1, actual values: "
                                        + java.util.Arrays.toString(charlistMask));
                    }
                    sum += v;
                }
                if (Math.abs(sum - 1.0) > 1e-8) {
                    throw new IllegalArgumentException(
                            "Expects the sum of the probability mask to be 1, actual sum: " + sum);
                }
            }
        }
        java.util.Map<String, Object> out = new java.util.LinkedHashMap<>();
        out.put("length", length < 0 ? null : length);
        out.put("charlistMask", charlistMask);
        return out;
    }

    /**
     * Sample index based on probability weights.
     */
    private int sampleWeightedIndex(float[] probs) {
        float sum = 0;
        for (float p : probs) {
            sum += p;
        }
        
        double r = npRandom.nextDouble() * sum;
        double cumulative = 0;
        
        for (int i = 0; i < probs.length; i++) {
            cumulative += probs[i];
            if (r <= cumulative) {
                return i;
            }
        }
        
        return probs.length - 1; // Fallback
    }

    /**
     * Check if a string is a valid member of this space.
     *
     * @param x The string to check
     * @return true if x is a valid member
     */
    @Override
    public boolean contains(String x) {
        if (x == null) {
            return false;
        }
        
        if (x.length() < minLength || x.length() > maxLength) {
            return false;
        }
        
        for (char c : x.toCharArray()) {
            if (!characterSet.contains(c)) {
                return false;
            }
        }
        
        return true;
    }

    /**
     * Get the minimum text length.
     *
     * @return Minimum length
     */
    public int getMinLength() {
        return minLength;
    }

    /**
     * Get the maximum text length.
     *
     * @return Maximum length
     */
    public int getMaxLength() {
        return maxLength;
    }

    /**
     * Get the character set.
     *
     * @return Unmodifiable view of the character set
     */
    public Set<Character> getCharacterSet() {
        return Collections.unmodifiableSet(characterSet);
    }

    /**
     * Get the character list.
     *
     * @return Array of characters in sorted order
     */
    public char[] getCharacterList() {
        return characterList.clone();
    }

    /**
     * Get the index of a character.
     *
     * @param c The character
     * @return The index of c in the character list
     * @throws NoSuchElementException if c is not in the character set
     */
    public int getCharacterIndex(char c) {
        Integer index = characterIndex.get(c);
        if (index == null) {
            throw new NoSuchElementException("Character '" + c + "' not in character set");
        }
        return index;
    }

    /**
     * Get characters as a string.
     *
     * @return String containing all characters
     */
    public String getCharacters() {
        return characterString;
    }

    /**
     * Get the flattened dimension.
     *
     * @return Maximum length (for flattened representation)
     */
    @Override
    public int getDim() {
        return maxLength;
    }

    @Override
    public String getDtype() {
        return "str";
    }

    /**
     * Convert sample to JSONable format.
     *
     * @param sample The sample to convert
     * @return JSONable representation
     */
    public List<String> toJsonable(String sample) {
        return List.of(sample);
    }

    /**
     * Convert from JSONable format.
     *
     * @param jsonable The JSONable data
     * @return The string sample
     */
    public String fromJsonableString(List<String> jsonable) {
        if (jsonable == null || jsonable.isEmpty()) {
            throw new IllegalArgumentException("JSONable data cannot be null or empty");
        }
        return jsonable.get(0);
    }

    /**
     * Convert a batch of samples to a JSON-serialisable form.
     *
     * <p>★ Python parity ★ — {@code Text.to_jsonable} returns
     * {@code [str(sample) for sample in sample_n]}.</p>
     *
     * @param samples the samples to convert
     * @return a list of strings
     */
    @Override
    public Object toJsonable(Iterable<String> samples) {
        java.util.List<String> out = new java.util.ArrayList<>();
        for (String s : samples) {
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
    public List<String> fromJsonable(List<?> samples) {
        java.util.List<String> out = new java.util.ArrayList<>();
        for (Object o : samples) {
            out.add(String.valueOf(o));
        }
        return out;
    }

    @Override
    public String toString() {
        if (minLength == 1) {
            return String.format("Text(%d, charset=%s)", maxLength, characterString);
        }
        return String.format("Text(%d, %d, charset=%s)", minLength, maxLength, characterString);
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Text)) return false;
        Text other = (Text) obj;
        return minLength == other.minLength &&
               maxLength == other.maxLength &&
               characterSet.equals(other.characterSet);
    }

    @Override
    public int hashCode() {
        int result = 31 + minLength;
        result = 31 * result + maxLength;
        result = 31 * result + characterSet.hashCode();
        return result;
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — the flattened version is an integer array of
     * character indices, padded to the maximum character length, so a
     * {@code Text} space <i>is</i> flattenable.</p>
     *
     * @return {@code true}
     */
    @Override
    public boolean isNpFlattenable() {
        return true;
    }

}
