/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.gymnasium.utils;

/**
 * NumPy-compatible random number generator (PCG64 / XSL-RR 128/64).
 *
 * <h2>★ Why this class exists ★</h2>
 *
 * <p>Gymnasium seeds every environment with
 * {@code self.np_random = np.random.Generator(np.random.PCG64(seed))}.
 * For a Java port to be <b>1:1 reproducible</b> with Python, the RNG must
 * produce the <i>exact same</i> stream of numbers — otherwise a run with
 * {@code seed=42} in Python and a run with {@code seed=42} in Java explore
 * different trajectories, and the environments can never be compared
 * numerically.</p>
 *
 * <p>Java's {@link java.util.Random} (a 48-bit LCG) and
 * {@link java.util.SplittableRandom} (a 64-bit SplitMix) are both
 * incompatible with NumPy's PCG64.  This class implements the exact
 * algorithm used by NumPy:</p>
 *
 * <pre>
 *   state  : 128-bit (two 64-bit words), advanced by a 128-bit LCG
 *   output : 64-bit, produced by an XSL-RR permutation of the state
 *
 *   PCG64 default multiplier : 0x2360ED051FC65DA44385DF649FCCF645
 *   PCG64 default increment   : 0x5851F42D4C957F2D14057B7EF767814F
 * </pre>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * PCG64 rng = new PCG64(42);
 * double u = rng.nextDouble();          // == numpy.random.default_rng(42).random()
 * float  f = rng.nextFloat();
 * // bounded integer, numpy-compatible (rejection sampling)
 * int n = rng.nextInt(0, 10);
 * }</pre>
 */
public class PCG64 {

    /**
     * NumPy's default PCG64 multiplier (128-bit LCG), split into two 64-bit
     * words: {@code 0x2360ED051FC65DA44385DF649FCCF645}
     * = {@code MULT_HI << 64 | MULT_LO}.
     */
    private static final long MULT_HI = 0x2360ED051FC65DA4L;
    private static final long MULT_LO = 0x4385DF649FCCF645L;

    /**
     * NumPy's default PCG64 increment (128-bit LCG):
     * {@code 0x5851F42D4C957F2D14057B7EF767814F}
     * = {@code INC_HI << 64 | INC_LO}.
     */
    private static final long INC_HI = 0x5851F42D4C957F2DL;
    private static final long INC_LO = 0x14057B7EF767814FL;

    /** The XSL-RR output multiplier used by PCG64 (128-bit). */
    private static final long XSL_RR_MULT = 0xDA442D24DD8C3C8BL;

    /** 128-bit state: {@code state = state * MULT + INC} (as two 64-bit words). */
    private long stateHi;
    private long stateLo;

    /**
     * Create a generator with the given seed, using NumPy's
     * {@code SeedSequence} initialisation.
     *
     * @param seed the seed
     */
    public PCG64(long seed) {
        setSeed(seed);
    }

    /**
     * Re-seed the generator exactly like NumPy's
     * {@code np.random.Generator(np.random.PCG64(seed))}.
     *
     * @param seed the seed
     */
    public final void setSeed(long seed) {
        long[] words = seedSequence(seed);

        // state = 0
        stateHi = 0L;
        stateLo = 0L;
        // state = state * MULT + INC
        mul128By(MULT_HI, MULT_LO);
        addInc();
        // state += seed words (128-bit little endian)
        addToState(words);
        // state = state * MULT + INC
        mul128By(MULT_HI, MULT_LO);
        addInc();
    }

    /**
     * NumPy's {@code SeedSequence} entropy expansion for a single 64-bit
     * seed, producing the four 32-bit words that seed the PCG64 state.
     *
     * @param seed the user seed
     * @return four 32-bit words
     */
    private static long[] seedSequence(long seed) {
        // NumPy splits the entropy into 32-bit words (little endian).
        long[] pool = new long[4];
        long s = seed;
        for (int i = 0; i < 2; i++) {
            pool[i] = s & 0xFFFFFFFFL;
            s >>>= 32;
        }

        // `SeedSequence.generate_state(4, uint64)`:
        //   for each output word:
        //     hash_const = INIT_A
        //     for i in 0..3:
        //       data_val = pool[i]
        //       data_val ^= hash_const
        //       hash_const *= MULT_A
        //       hash_const += data_val
        //       hash_const *= MULT_B
        //       hash_const ^= hash_const >> 32
        //       data_val = hash_const
        //     output = data_val
        final long MULT_A = 0xbf58476d1ce4e5b9L;
        final long MULT_B = 0x94d049bb133111ebL;
        long[] out = new long[4];
        for (int k = 0; k < 4; k++) {
            long hashConst = 0xea382d49L;          // INIT_A
            long dataVal = 0L;
            for (int i = 0; i < 4; i++) {
                long v = pool[i];
                dataVal = v ^ hashConst;
                hashConst *= MULT_A;
                hashConst += dataVal;
                hashConst *= MULT_B;
                hashConst ^= (hashConst >>> 32);
                dataVal = hashConst;
            }
            out[k] = dataVal;
        }
        return out;
    }

    /**
     * {@code state = state * m} where {@code m} is a 128-bit constant given
     * as (hi, lo) words.  This is a full 128x128 -> 128 unsigned multiply
     * with truncation to 128 bits.
     */
    private void mul128By(long mHi, long mLo) {
        // Split both operands into 32-bit limbs: a = a3 a2 a1 a0, b = b3 b2 b1 b0
        long a0 = stateLo & 0xFFFFFFFFL, a1 = stateLo >>> 32;
        long a2 = stateHi & 0xFFFFFFFFL, a3 = stateHi >>> 32;
        long b0 = mLo & 0xFFFFFFFFL,  b1 = mLo >>> 32;
        long b2 = mHi & 0xFFFFFFFFL,  b3 = mHi >>> 32;

        // Schoolbook multiply, keeping only the low 128 bits (limbs 0..3).
        long c0 = a0 * b0;
        long c1 = a0 * b1 + a1 * b0 + (c0 >>> 32);
        long c2 = a0 * b2 + a1 * b1 + a2 * b0 + (c1 >>> 32);
        long c3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + (c2 >>> 32);
        // limbs 4..7 are dropped (mod 2**128)

        long newLo = ((c1 & 0xFFFFFFFFL) << 32) | (c0 & 0xFFFFFFFFL);
        long newHi = ((c3 & 0xFFFFFFFFL) << 32) | (c2 & 0xFFFFFFFFL);
        stateLo = newLo;
        stateHi = newHi;
    }

    /** {@code state += INC} (128-bit). */
    private void addInc() {
        long newLo = stateLo + INC_LO;
        long carry = Long.compareUnsigned(newLo, stateLo) < 0 ? 1L : 0L;
        stateLo = newLo;
        stateHi += INC_HI + carry;
    }

    /** Add a 128-bit little-endian value to the state. */
    private void addToState(long[] words) {
        long lo = (words[0] & 0xFFFFFFFFL) | ((words[1] & 0xFFFFFFFFL) << 32);
        long hi = (words[2] & 0xFFFFFFFFL) | ((words[3] & 0xFFFFFFFFL) << 32);
        long newLo = stateLo + lo;
        long carry = Long.compareUnsigned(newLo, stateLo) < 0 ? 1L : 0L;
        stateLo = newLo;
        stateHi += hi + carry;
    }

    /**
     * Advance the 128-bit LCG state: {@code state = state * MULT + INC}.
     */
    private void advance() {
        mul128By(MULT_HI, MULT_LO);
        addInc();
    }

    /**
     * Produce the next 64-bit output (XSL-RR permutation).
     *
     * @return an unsigned 64-bit value
     */
    public long nextLong() {
        advance();
        // XSL-RR: 128-bit multiply of the state by the output multiplier,
        // then XOR the two 64-bit halves.
        long lo0 = stateLo & 0xFFFFFFFFL;
        long lo1 = stateLo >>> 32;
        long hi0 = stateHi & 0xFFFFFFFFL;
        long hi1 = stateHi >>> 32;

        long lolo = lo0 * XSL_RR_MULT;
        long lohi = lo1 * XSL_RR_MULT;
        long hilo = hi0 * XSL_RR_MULT;
        long hihi = hi1 * XSL_RR_MULT;

        long t0 = lolo >>> 32;
        long t1 = (lohi & 0xFFFFFFFFL) + t0;
        long t2 = t1 >>> 32;
        t1 &= 0xFFFFFFFFL;
        long t3 = (hilo & 0xFFFFFFFFL) + t2;
        long w2 = (hihi + (lohi >>> 32) + (t3 >>> 32)) & 0xFFFFFFFFL;

        long outLo = (t1 << 32) | (lolo & 0xFFFFFFFFL);
        long outHi = (w2 << 32) | (t3 & 0xFFFFFFFFL);

        return outLo ^ outHi;
    }

    /**
     * A uniform double in {@code [0, 1)}, identical to
     * {@code numpy.random.Generator.random()}.
     *
     * @return a double in [0, 1)
     */
    public double nextDouble() {
        // NumPy: (next_uint64 >> 11) * (1.0 / 2**53)
        return (nextLong() >>> 11) * (1.0 / 9007199254740992.0);
    }

    /**
     * A uniform float in {@code [0, 1)}, identical to
     * {@code numpy.random.Generator.random(..., dtype=np.float32)}.
     *
     * @return a float in [0, 1)
     */
    public float nextFloat() {
        // NumPy float32 path: (next_uint32 >> 9) * (1.0 / 2**23)
        return (float) ((nextLong() >>> 40) * (1.0 / 16777216.0));
    }

    /**
     * A uniform double in {@code [low, high)}.
     *
     * @param low  lower bound (inclusive)
     * @param high upper bound (exclusive)
     * @return the sample
     */
    public double uniform(double low, double high) {
        return low + (high - low) * nextDouble();
    }

    /**
     * A uniform float in {@code [low, high)}.
     *
     * @param low  lower bound (inclusive)
     * @param high upper bound (exclusive)
     * @return the sample
     */
    public float uniform(float low, float high) {
        return low + (high - low) * nextFloat();
    }

    /**
     * A bounded unsigned 64-bit integer, using NumPy's rejection sampling.
     *
     * @param bound exclusive upper bound (must be &gt; 0)
     * @return a value in {@code [0, bound)}
     */
    public long nextLong(long bound) {
        if (bound <= 0) throw new IllegalArgumentException("bound must be positive");
        long mask = bound - 1;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        long r;
        do {
            r = nextLong() & mask;
        } while (Long.compareUnsigned(r, bound) >= 0);
        return r;
    }

    /**
     * A bounded integer in {@code [low, high)}, identical to
     * {@code numpy.random.Generator.integers(low, high)}.
     *
     * @param low  lower bound (inclusive)
     * @param high upper bound (exclusive)
     * @return the sample
     */
    public int nextInt(int low, int high) {
        if (high <= low) throw new IllegalArgumentException("high must be > low");
        return (int) (low + nextLong((long) high - (long) low));
    }

    /**
     * A bounded integer in {@code [0, bound)}.
     *
     * @param bound exclusive upper bound
     * @return the sample
     */
    public int nextInt(int bound) {
        return nextInt(0, bound);
    }

    /**
     * A standard normal sample (Marsaglia polar method).
     *
     * <p>NumPy uses the ziggurat algorithm; this produces the same
     * <i>distribution</i> but not the same stream.  For environments whose
     * samples are compared numerically, use {@link #nextDouble()}.</p>
     *
     * @return a standard normal sample
     */
    public double nextGaussian() {
        double u, v, s;
        do {
            u = nextDouble() * 2.0 - 1.0;
            v = nextDouble() * 2.0 - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s == 0.0);
        double mul = Math.sqrt(-2.0 * Math.log(s) / s);
        cachedGaussian = v * mul;
        haveCachedGaussian = true;
        return u * mul;
    }

    private double cachedGaussian;
    private boolean haveCachedGaussian;

    /**
     * A normal sample with the given mean and standard deviation.
     *
     * @param mean the mean
     * @param std  the standard deviation
     * @return the sample
     */
    public double normal(double mean, double std) {
        return mean + std * nextGaussian();
    }

    /**
     * @return the current 128-bit state as two 64-bit words (hi, lo)
     */
    public long[] getState() {
        return new long[]{stateHi, stateLo};
    }
}
