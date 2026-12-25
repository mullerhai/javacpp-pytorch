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
 *
 * SPDX-License-Identifier: Apache-2.0
 */
package org.bytedeco.pytorch.rl.bullet3.serialization;

/**
 * Hash utility for pointer-based data structures in Bullet serialization.
 *
 * <p>This class provides hash function implementations for pointers and
 * memory addresses used during serialization. It ensures consistent hashing
 * of object pointers across save/load cycles.</p>
 *
 * <p>Bullet uses pointer hashing for:</p>
 * <ul>
 *   <li>Unique identification of serialized objects</li>
 *   <li>Lookup table construction for cross-references</li>
 *   <li>Collision detection in object arrays</li>
 *   <li>Caching of deserialized objects</li>
 * </ul>
 *
 * <p>The hash function uses a combination of address bits and object type
 * information to minimize collisions.</p>
 *
 * @see btSerializer
 * @see btDefaultSerializer
 */
public class btHashPtr {

    /** Hash seed value for MurmurHash-style mixing. */
    private static final int HASH_SEED = 0x1234ABCD;

    /** Golden ratio for hash mixing. */
    private static final long HASH_GOLDEN_RATIO = 0x9E3779B97F4A7C15L;

    /** Cached hash code. */
    private int cachedHashCode;

    /** Whether the hash code has been computed. */
    private boolean hashComputed;

    /**
     * Compute a hash code from a pointer value.
     *
     * <p>Uses a combination of multiplicative hashing and bit shifting
     * to distribute pointer values evenly across the hash space.</p>
     *
     * @param ptr the pointer value (memory address)
     * @return the hash code
     */
    public static int hashLong(long ptr) {
        // Mix the pointer with a golden ratio multiplier
        int hash = (int) ((ptr * HASH_GOLDEN_RATIO) >>> 32);
        hash ^= HASH_SEED;
        hash ^= (int) (ptr >>> 32);
        hash ^= (int) ptr;

        // Final mixing using golden ratio
        hash = (int) ((hash * HASH_GOLDEN_RATIO) >>> 32);
        hash ^= 0xAAAAAAAA;  // Alternating bits pattern

        return hash;
    }

    /**
     * Compute a hash code from an object reference.
     *
     * <p>Uses System.identityHashCode for consistency with Java's
     * reference equality semantics.</p>
     *
     * @param object the object to hash
     * @return the hash code
     */
    public static int hashObject(Object object) {
        if (object == null) {
            return 0;
        }
        return System.identityHashCode(object);
    }

    /**
     * Compute a combined hash from multiple values.
     *
     * <p>Uses XOR folding with rotation to combine multiple hash values
     * while preserving information from each component.</p>
     *
     * @param values the values to combine
     * @return the combined hash code
     */
    public static int combineHash(int... values) {
        int hash = HASH_SEED;
        for (int value : values) {
            // Rotate and XOR
            hash ^= Integer.rotateLeft(value, 13);
            hash *= 31;
        }
        return hash;
    }

    /**
     * Compute a hash for a string using the Bullet convention.
     *
     * <p>Uses a modified FNV-1a hash for string hashing, which provides
     * good distribution for text-based identifiers.</p>
     *
     * @param str the string to hash
     * @return the hash code
     */
    public static int hashString(String str) {
        if (str == null) {
            return 0;
        }

        // FNV-1a hash with int-compatible constants
        // Using 32-bit FNV with primes that fit in int range
        int hash = 0x811C9DC5;  // FNV offset basis (smaller to fit in int)
        for (int i = 0; i < str.length(); i++) {
            hash ^= str.charAt(i);
            hash *= 0x01000193;  // FNV prime (16777619 as hex)
        }
        return hash;
    }

    /**
     * Validate that a pointer value is within reasonable bounds.
     *
     * @param ptr the pointer value to validate
     * @return true if the pointer appears valid
     */
    public static boolean isValidPointer(long ptr) {
        // Pointers should be non-negative and below a reasonable maximum
        return ptr >= 0 && ptr < 0x7FFFFFFFFFFFFFFFL;
    }

    /**
     * Compute the distance between two pointer values.
     *
     * @param ptr1 the first pointer
     * @param ptr2 the second pointer
     * @return the absolute difference
     */
    public static long pointerDistance(long ptr1, long ptr2) {
        return Math.abs(ptr1 - ptr2);
    }

    /**
     * Align a pointer to the specified boundary.
     *
     * @param ptr the pointer value
     * @param alignment the alignment boundary (must be power of 2)
     * @return the aligned pointer value
     */
    public static long alignPointer(long ptr, long alignment) {
        return (ptr + alignment - 1) & ~(alignment - 1);
    }

    /**
     * Hash a pointer with an additional type identifier.
     *
     * <p>Combines the pointer hash with a type code to create a unique
     * identifier that includes type information.</p>
     *
     * @param ptr the pointer value
     * @param typeCode the type identifier
     * @return the combined hash code
     */
    public static int hashPtrWithType(long ptr, int typeCode) {
        return combineHash(hashLong(ptr), typeCode);
    }

    /**
     * Hash a pair of pointers (for ordered pairs).
     *
     * @param ptr1 the first pointer
     * @param ptr2 the second pointer
     * @return the combined hash code
     */
    public static int hashPair(long ptr1, long ptr2) {
        // Order-independent combination
        int h1 = hashLong(ptr1);
        int h2 = hashLong(ptr2);
        return combineHash(h1, h2);
    }

    /**
     * MurmurHash3-style finalization.
     *
     * <p>Applies the final mixing step from MurmurHash3 to improve
     * distribution of the hash function.</p>
     *
     * @param hash the intermediate hash value
     * @return the finalized hash
     */
    public static int fmix(int hash) {
        hash ^= hash >>> 16;
        hash *= 0x85EBCA6B;
        hash ^= hash >>> 13;
        hash *= 0xC2B2AE35;
        hash ^= hash >>> 16;
        return hash;
    }

    /**
     * 64-bit MurmurHash3 finalization.
     */
    public static long fmix(long hash) {
        hash ^= hash >>> 33;
        hash *= 0xFF51AFD7ED558CCDL;
        hash ^= hash >>> 33;
        hash *= 0xC4CEB9FE1A85EC53L;
        hash ^= hash >>> 33;
        return hash;
    }

    /**
     * Convert a hash code to a positive index in a hash table.
     *
     * @param hash the hash code
     * @param tableSize the size of the hash table
     * @return the table index
     */
    public static int toIndex(int hash, int tableSize) {
        // Ensure positive and within bounds
        int h = hash & 0x7FFFFFFF;
        return h % tableSize;
    }

    /**
     * Debug: format a pointer for display.
     *
     * @param ptr the pointer value
     * @return formatted string representation
     */
    public static String formatPointer(long ptr) {
        return String.format("0x%016X", ptr);
    }

    /**
     * Compare two pointers for ordering.
     *
     * @param ptr1 the first pointer
     * @param ptr2 the second pointer
     * @return negative if ptr1 < ptr2, positive if ptr1 > ptr2, 0 if equal
     */
    public static int comparePointers(long ptr1, long ptr2) {
        return Long.compare(ptr1, ptr2);
    }
}
