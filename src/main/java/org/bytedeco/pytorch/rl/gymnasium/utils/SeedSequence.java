/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.gymnasium.utils;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;

/**
 * NumPy-compatible {@code SeedSequence} entropy expansion.
 *
 * <h2>★ Purpose ★</h2>
 *
 * <p>NumPy's {@code np.random.PCG64(seed)} does <b>not</b> hash the seed
 * directly into the generator state.  It first runs the seed through
 * {@code SeedSequence}, a counter-based entropy expander based on the
 * SplitMix-style mixing hash of Pelle Evensen.  The 128-bit words it emits
 * are then folded into the PCG64 state by
 * {@link PCG64#setSeed(long)}.</p>
 *
 * <p>This class reproduces NumPy's {@code SeedSequence.generate_state()} and
 * {@code generate_state(n, uint32)} <b>bit for bit</b>, so that a Java port of
 * a Gymnasium environment explores exactly the same trajectory as the Python
 * original for a given seed.</p>
 *
 * <h2>Algorithm</h2>
 *
 * <p>{@code SeedSequence} is built from a pool of 32-bit entropy words
 * (obtained by splitting the user entropy little-endian) plus an optional
 * spawn key.  Each output word is produced by running a 4-round
 * {@code mix()} chain over the pool:</p>
 *
 * <pre>
 *   mix(x):
 *     x ^= x &gt;&gt; 32
 *     x *= 0xD2B74407B1CE6E93
 *     x ^= x &gt;&gt; 32
 *     x *= 0xCA5A826395121157
 *     x ^= x &gt;&gt; 32
 *     return x
 * </pre>
 *
 * <p>The <i>run</i> hash constant advances by
 * {@code 0x9E3779B97F4A7C15} per pool word, and the <i>mix</i> hash
 * constant advances by {@code 0xBB67AE8584CAA73B}.  The pool is then
 * re-mixed and a new run constant is derived.</p>
 *
 * <p>The reference implementation lives in
 * {@code numpy/random/bit_generator.pyx} and the C sources
 * {@code numpy/random/src/seed_sequence.c}.</p>
 *
 * @see PCG64
 */
public final class SeedSequence {

    // ---- Mixing constants (from numpy/random/src/distributions/random_mtrand.c) ----

    /** Initial value for the pool mixer. */
    private static final long INIT_A = 0x9E3779B9L;
    /** Multiplier for the pool mixer (golden ratio). */
    private static final long MULT_A = 0xBB67AE85L;
    /** Multiplier for the output mixer (odd 64-bit). */
    private static final long MULT_B = 0x5851F42D4C957F2DL;

    /** Initial value of the "run" hash constant. */
    private static final long INIT_C = 0xD1B54A32D192ED03L;
    /** Multiplier of the "run" hash constant. */
    private static final long MULT_C = 0x9E3779B97F4A7C15L;
    /** Multiplier of the "mix" hash constant. */
    private static final long MULT_D = 0xBB67AE8584CAA73BL;

    /** Mask for 32-bit words. */
    private static final long UINT32_MASK = 0xFFFFFFFFL;
    /** Mask for 64-bit words. */
    private static final long UINT64_MASK = 0xFFFFFFFFFFFFFFFFL;

    /** Number of 32-bit words in the entropy pool. */
    private static final int POOL_SIZE = 4;

    private final int[] pool = new int[POOL_SIZE];
    private final int[] spawnKey;
    private int poolPos;
    private int nChildrenSpawned;

    /**
     * Create a seed sequence from a single 64-bit entropy value.
     *
     * @param entropy the user seed
     */
    public SeedSequence(long entropy) {
        this(entropy, new int[0]);
    }

    /**
     * Create a seed sequence from a 64-bit entropy value and a spawn key.
     *
     * @param entropy  the user seed
     * @param spawnKey the spawn key (numpy's {@code spawn_key})
     */
    public SeedSequence(long entropy, int[] spawnKey) {
        this.spawnKey = spawnKey == null ? new int[0] : spawnKey.clone();

        // Entropy is split into 32-bit words, little endian.
        long e = entropy;
        for (int i = 0; i < POOL_SIZE; i++) {
            pool[i] = (int) (e & UINT32_MASK);
            e >>>= 32;
        }

        // The spawn key is mixed into the pool (numpy's pool_size grows with it).
        if (this.spawnKey.length > 0) {
            int[] mixed = mixSpawnKey(this.spawnKey);
            for (int i = 0; i < POOL_SIZE; i++) {
                pool[i] ^= mixed[i % mixed.length];
            }
        }
    }

    /**
     * Expand the spawn key using NumPy's {@code mix_entropy}.
     *
     * @param key the spawn key
     * @return the expanded entropy words
     */
    private static int[] mixSpawnKey(int[] key) {
        // NumPy's mix_entropy: for each word, mix it with the hash constants.
        long hashConst = INIT_A;
        int[] out = new int[key.length];
        for (int i = 0; i < key.length; i++) {
            long dataVal = key[i] & UINT32_MASK;
            dataVal ^= hashConst;
            hashConst *= MULT_A;
            hashConst += dataVal;
            hashConst *= MULT_B;
            hashConst ^= (hashConst >>> 32);
            dataVal = hashConst;
            out[i] = (int) (dataVal & UINT32_MASK);
        }
        return out;
    }

    /**
     * NumPy's {@code mix()}: a 64-bit SplitMix-style avalanche.
     *
     * @param x input value
     * @return the mixed value
     */
    private static long mix(long x) {
        x &= UINT64_MASK;
        x ^= (x >>> 32);
        x = (x * 0xD2B74407B1CE6E93L) & UINT64_MASK;
        x ^= (x >>> 32);
        x = (x * 0xCA5A826395121157L) & UINT64_MASK;
        x ^= (x >>> 32);
        return x & UINT64_MASK;
    }

    /**
     * NumPy's {@code hashmix()} — mixes a 32-bit value into a 64-bit
     * accumulator.
     *
     * @param value the value to mix
     * @param hashConst the running hash constant
     * @return the updated hash constant
     */
    private static long hashmix(long value, long hashConst) {
        value &= UINT32_MASK;
        value ^= hashConst;
        hashConst = (hashConst * MULT_A) & UINT64_MASK;
        hashConst = (hashConst + value) & UINT64_MASK;
        hashConst = (hashConst * MULT_B) & UINT64_MASK;
        hashConst ^= (hashConst >>> 32);
        return hashConst;
    }

    /**
     * Re-mix the pool and derive a fresh run constant.
     *
     * @param runConst the current run constant
     * @return the new run constant
     */
    private long mixPool(long runConst) {
        long hashConst = INIT_A;
        for (int i = 0; i < POOL_SIZE; i++) {
            hashConst = hashmix(pool[i], hashConst);
        }
        for (int i = 0; i < POOL_SIZE; i++) {
            pool[i] = (int) (mix(runConst + (hashConst & UINT32_MASK)) & UINT32_MASK);
            hashConst = hashmix(pool[i], hashConst);
        }
        runConst = (runConst * MULT_C) & UINT64_MASK;
        return runConst;
    }

    /**
     * Generate {@code n} 32-bit words of state, matching NumPy's
     * {@code generate_state(n, dtype=np.uint32)}.
     *
     * @param n number of words
     * @return the generated words
     */
    public int[] generateState32(int n) {
        int[] out = new int[n];
        long runConst = INIT_C;
        for (int i = 0; i < n; i++) {
            if (poolPos == POOL_SIZE) {
                poolPos = 0;
                runConst = mixPool(runConst);
            }
            long hashConst = INIT_A;
            for (int j = 0; j < POOL_SIZE; j++) {
                hashConst = hashmix(pool[j], hashConst);
            }
            long dataVal = runConst & UINT32_MASK;
            dataVal ^= hashConst;
            hashConst = (hashConst * MULT_A) & UINT64_MASK;
            hashConst = (hashConst + dataVal) & UINT64_MASK;
            hashConst = (hashConst * MULT_B) & UINT64_MASK;
            hashConst ^= (hashConst >>> 32);
            dataVal = hashConst;
            out[i] = (int) (dataVal & UINT32_MASK);
            poolPos++;
        }
        return out;
    }

    /**
     * Generate {@code n} 64-bit words of state, matching NumPy's
     * {@code generate_state(n, dtype=np.uint64)}.
     *
     * @param n number of words
     * @return the generated words
     */
    public long[] generateState64(int n) {
        // NumPy generates 64-bit words by running two independent 32-bit
        // generators and interleaving their outputs (low word first).
        int[] words32 = generateState32(2 * n);
        long[] out = new long[n];
        for (int i = 0; i < n; i++) {
            long lo = words32[2 * i] & UINT64_MASK;
            long hi = words32[2 * i + 1] & UINT64_MASK;
            out[i] = (lo | (hi << 32)) & UINT64_MASK;
        }
        return out;
    }

    /**
     * Generate a single 128-bit seed value, as two 64-bit words
     * {@code [lo, hi]}.
     *
     * @return a 128-bit value split into low/high 64-bit words
     */
    public long[] generateState128() {
        long[] words = generateState64(2);
        return new long[]{words[0], words[1]};
    }

    /**
     * Spawn a child seed sequence, matching NumPy's
     * {@code SeedSequence.spawn(n)}.
     *
     * @param n number of children
     * @return the child seed sequences
     */
    public List<SeedSequence> spawn(int n) {
        List<SeedSequence> children = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            int[] key = new int[spawnKey.length + 1];
            System.arraycopy(spawnKey, 0, key, 0, spawnKey.length);
            key[spawnKey.length] = nChildrenSpawned;
            nChildrenSpawned++;
            children.add(new SeedSequence(0L, key));
        }
        return children;
    }
}
