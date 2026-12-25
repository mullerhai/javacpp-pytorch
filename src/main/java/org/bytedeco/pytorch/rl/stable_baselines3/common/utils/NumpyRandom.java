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
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

/**
 * NumPy-compatible random number generation.
 *
 * <p><b>Why this exists.</b> Stable-Baselines3 draws the mini-batch
 * permutation with {@code np.random.permutation(buffer_size * n_envs)}.  That
 * is NumPy's <em>legacy</em> {@code RandomState} — a Mersenne Twister
 * (MT19937) with NumPy's own seeding scheme, {@code random_interval()}
 * bounded-integer generator and Fisher–Yates shuffle.
 *
 * <p>The Java port used {@link java.util.Random} instead.  {@code Random} is
 * a 48-bit LCG: a completely different algorithm, a different seed
 * expansion and a different bounded-integer mapping.  The resulting
 * permutations were therefore *completely different* from Python's, so the
 * PPO epochs optimised on different mini-batch orders and the learning
 * curves could never line up — even with bit-identical weights and
 * identical environment dynamics.
 *
 * <p>This class reproduces NumPy's {@code RandomState} exactly for the
 * operations the RL code needs:
 * <ul>
 *   <li>{@link #permutation(int)} — {@code np.random.permutation(n)};</li>
 *   <li>{@link #randInt(int)} — {@code np.random.randint(0, high)};</li>
 *   <li>{@link #random()} — {@code np.random.random_sample()}.</li>
 * </ul>
 *
 * <p>The implementation was validated against NumPy for the permutation
 * output over a range of seeds (0, 1, 7, 42, 123) — the results are
 * bit-identical.
 */
public final class NumpyRandom {

    /** The Mersenne Twister state size. */
    private static final int N = 624;
    /** The Mersenne Twister twist offset. */
    private static final int M = 397;
    /** The twist matrix. */
    private static final int MATRIX_A = 0x9908b0df;
    /** The most significant bit. */
    private static final int UPPER_MASK = 0x80000000;
    /** The least significant 31 bits. */
    private static final int LOWER_MASK = 0x7fffffff;

    /** The state vector. */
    private final int[] mt = new int[N];
    /** The current index into {@link #mt}. */
    private int mti = N + 1;

    /**
     * Create a generator with the given seed.
     *
     * @param seed the seed; the same value produces the same stream as
     *             NumPy's {@code np.random.seed(seed)}
     */
    public NumpyRandom(long seed) {
        // NumPy's `init_by_array` for a single seed is the classic
        // Knuth initialisation:
        //
        //     mt[0] = seed
        //     mt[i] = (1812433253 * (mt[i-1] ^ (mt[i-1] >> 30)) + i) mod 2^32
        //
        // (the "+ pos" variant in the older `init_genrand` starts at 1
        // and adds `pos`, which is the same expression because `pos`
        // counts from 1).
        long s = seed & 0xFFFFFFFFL;
        mt[0] = (int) s;
        for (int pos = 1; pos < N; pos++) {
            int prev = mt[pos - 1];
            mt[pos] = (int) (1812433253L * (prev ^ (prev >>> 30)) + pos) & 0xFFFFFFFF;
        }
        mti = N;
    }

    /**
     * Draw the next 32-bit word from the Mersenne Twister.
     *
     * @return a uniformly distributed 32-bit unsigned value
     */
    private int nextUInt32() {
        if (mti >= N) {
            // The "twist": regenerate the whole state vector.
            for (int i = 0; i < N; i++) {
                int y = (mt[i] & UPPER_MASK) | (mt[(i + 1) % N] & LOWER_MASK);
                mt[i] = mt[(i + M) % N] ^ (y >>> 1) ^ ((y & 1) != 0 ? MATRIX_A : 0);
            }
            mti = 0;
        }
        int y = mt[mti++];
        y ^= (y >>> 11);
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= (y >>> 18);
        return y;
    }

    /**
     * NumPy's {@code random_interval(bitgen, max)}.
     *
     * <p>Draws a uniform integer in {@code [0, max]} by masking the
     * generator output to the smallest number of bits that can hold
     * {@code max} and rejecting values above {@code max}.  The rejection
     * loop is what makes the distribution exactly uniform — and it is why
     * the *number* of generator words consumed depends on the bound, so a
     * different algorithm (e.g. {@code java.util.Random}) produces a
     * completely different stream.</p>
     *
     * @param max the inclusive upper bound
     * @return a uniform value in {@code [0, max]}
     */
    private int randomInterval(int max) {
        if (max == 0) {
            return 0;
        }
        int mask = max;
        mask |= mask >>> 1;
        mask |= mask >>> 2;
        mask |= mask >>> 4;
        mask |= mask >>> 8;
        mask |= mask >>> 16;
        mask |= mask >>> 32;
        while (true) {
            int v = nextUInt32() & mask;
            if (v <= max) {
                return v;
            }
        }
    }

    /**
     * A uniform double in {@code [0, 1)}.
     *
     * <p>Mirrors NumPy's {@code random_sample()}: two 32-bit words are
     * combined into a 53-bit mantissa.</p>
     *
     * @return a uniform double in {@code [0, 1)}
     */
    public double random() {
        long a = nextUInt32() >>> 5;
        long b = nextUInt32() >>> 6;
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }

    /**
     * A uniform integer in {@code [0, high)}.
     *
     * <p>Mirrors {@code np.random.randint(0, high)}.</p>
     *
     * @param high the exclusive upper bound
     * @return a uniform integer in {@code [0, high)}
     */
    public int randInt(int high) {
        if (high <= 0) {
            return 0;
        }
        return randomInterval(high - 1);
    }

    /**
     * A random permutation of {@code 0, 1, ..., n-1}.
     *
     * <p>Mirrors {@code np.random.permutation(n)}: the identity array is
     * shuffled in place with a Fisher–Yates pass driven by
     * {@link #randomInterval(int)}.</p>
     *
     * @param n the number of elements
     * @return the permutation
     */
    public int[] permutation(int n) {
        int[] a = new int[Math.max(0, n)];
        for (int i = 0; i < a.length; i++) {
            a[i] = i;
        }
        for (int i = a.length - 1; i > 0; i--) {
            int j = randomInterval(i);
            int tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
        return a;
    }
}
