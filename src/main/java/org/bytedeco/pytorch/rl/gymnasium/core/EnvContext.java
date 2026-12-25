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
package org.bytedeco.pytorch.rl.gymnasium.core;

import org.bytedeco.pytorch.data.numpy.NDArray;
import org.bytedeco.pytorch.data.numpy.NPRandomGen;

/**
 * Shared per-environment state: the RNG stream plus a few bookkeeping fields.
 *
 * <h2>★ Why this exists</h2>
 *
 * <p>Python Gymnasium environments draw every random quantity from
 * {@code self.np_random}, which is a {@code numpy.random.Generator} backed by
 * <b>PCG64</b>.  Reproducing a Python episode in Java therefore requires a
 * <i>bit-identical</i> PCG64 stream <i>and</i> the <i>same sequence of draw
 * calls</i>.</p>
 *
 * <p>The Java port previously used {@code java.util.Random}, whose output is
 * completely different from NumPy's — with the same seed the two sides landed
 * in different initial states, so no observation ever matched and no learning
 * curve could be compared.</p>
 *
 * <p>{@link NPRandomGen} already implements NumPy's PCG64 bit-exactly
 * (verified: {@code nextDouble()}, {@code uniform()} and {@code integers()}
 * all match to the last bit), so every environment should obtain its
 * randomness from here.</p>
 *
 * <h2>Seeding semantics (matching Python)</h2>
 *
 * <ul>
 *   <li>{@code reset(seed >= 0)} → seed the generator with {@code seed}</li>
 *   <li>{@code reset(seed < 0)} → keep the current stream (continue the episode)</li>
 * </ul>
 *
 * <p>Python additionally stores the seed so that a later {@code reset()} with
 * the <i>same</i> seed reproduces the episode — this class does the same.</p>
 */
public final class EnvContext {

    /** The PCG64 generator backing {@code self.np_random}. */
    private final NPRandomGen.Generator rng;

    /** The seed most recently supplied to {@link #seed(long)}, or -1. */
    private long currentSeed = -1;

    /** Number of steps taken in the current episode. */
    private int elapsedSteps = 0;

    /**
     * Create a context with an unseeded generator.
     *
     * <p>The stream is seeded from the system entropy, exactly like Python's
     * {@code np_random} before the first {@code reset(seed=...)}.</p>
     */
    public EnvContext() {
        this.rng = NPRandomGen.defaultRng();
    }

    /**
     * Create a context with a specific seed.
     *
     * @param seed the seed (any value; {@code -1} means "unseeded")
     */
    public EnvContext(long seed) {
        if (seed >= 0) {
            this.rng = NPRandomGen.defaultRng(seed);
            this.currentSeed = seed;
        } else {
            this.rng = NPRandomGen.defaultRng();
        }
    }

    /**
     * Create a context around an existing generator (used by vector envs that
     * shard a single stream).
     *
     * @param rng the generator to use
     */
    public EnvContext(NPRandomGen.Generator rng) {
        this.rng = rng;
    }

    /**
     * Reseed the stream.
     *
     * <p>Python's {@code Env.reset(seed=...)} re-seeds {@code np_random} with
     * {@code SeedSequence(seed)}; repeating the same seed reproduces the same
     * episode.</p>
     *
     * @param seed the new seed (negative keeps the current stream)
     */
    public void seed(long seed) {
        if (seed < 0) return;
        // A fresh SeedSequence gives the exact same stream as Python's
        // `np_random = np.random.Generator(np.random.PCG64(seed))`.
        rng.reseed(seed);
        currentSeed = seed;
    }

    /**
     * @return the underlying PCG64 generator
     */
    public NPRandomGen.Generator rng() {
        return rng;
    }

    /**
     * @return the seed most recently used, or -1 if never seeded
     */
    public long currentSeed() {
        return currentSeed;
    }

    /** Reset the per-episode step counter. */
    public void resetSteps() {
        elapsedSteps = 0;
    }

    /** Increment and return the per-episode step counter. */
    public int step() {
        return ++elapsedSteps;
    }

    /**
     * @return the number of steps taken in the current episode
     */
    public int elapsedSteps() {
        return elapsedSteps;
    }

    // ── convenience wrappers mirroring numpy's Generator API ──────────────

    /**
     * Uniform doubles in {@code [low, high)}.
     *
     * @param low lower bound (inclusive)
     * @param high upper bound (exclusive)
     * @param n number of samples
     * @return the samples
     */
    public double[] uniform(double low, double high, int n) {
        return rng.uniform(low, high, n).asDoubleArray();
    }

    /**
     * A single uniform double in {@code [low, high)}.
     */
    public double uniform(double low, double high) {
        return rng.nextDouble(low, high);
    }

    /**
     * Uniform doubles with <b>per-element</b> bounds.
     *
     * <p>NumPy's {@code Generator.uniform(low, high)} accepts array-valued
     * bounds and computes {@code low[i] + (high[i] - low[i]) * r[i]} element
     * by element, contracting the multiply-add into a single FMA.  This is
     * what {@code Pendulum-v1.reset()} uses:</p>
     *
     * <pre>{@code
     *   high = np.array([DEFAULT_X, DEFAULT_Y])   # [pi, 1.0]
     *   low  = -high
     *   self.state = self.np_random.uniform(low=low, high=high)
     * }</pre>
     *
     * @param low per-element lower bounds
     * @param high per-element upper bounds
     * @return the samples
     */
    public double[] uniform(double[] low, double[] high) {
        int n = Math.min(low.length, high.length);
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            double w = high[i] - low[i];
            out[i] = NPRandomGen.Generator.fma(w, rng.nextDouble(), low[i]);
        }
        return out;
    }

    /**
     * Sample from a categorical distribution — NumPy's inverse-CDF lookup.
     *
     * <p>★ This mirrors {@code gymnasium/envs/toy_text/utils.py}:</p>
     *
     * <pre>{@code
     *   def categorical_sample(prob_n, np_random):
     *       prob_n = np.asarray(prob_n)
     *       csprob_n = np.cumsum(prob_n)
     *       return np.argmax(csprob_n > np_random.random())
     * }</pre>
     *
     * <p>Two details matter for bit-exactness:</p>
     * <ul>
     *   <li>the cumulative sum is accumulated <b>sequentially</b> (NumPy's
     *       {@code cumsum} is a plain running sum, not pairwise);</li>
     *   <li>{@code np.argmax} on a boolean array returns the index of the
     *       <i>first</i> {@code True}, or {@code 0} when every element is
     *       {@code False}.</li>
     * </ul>
     *
     * @param probs the (unnormalised) category probabilities
     * @return the sampled category index
     */
    public int categoricalSample(double[] probs) {
        double r = rng.nextDouble();
        double cum = 0.0;
        for (int i = 0; i < probs.length; i++) {
            cum += probs[i];
            if (cum > r) return i;
        }
        // `np.argmax` on an all-False boolean array returns 0.
        return 0;
    }

    /**
     * The raw uniform double in {@code [0, 1)} — Python's
     * {@code np_random.random()}.
     *
     * @return a uniform double
     */
    public double random() {
        return rng.nextDouble();
    }

    /**
     * Uniform integers in {@code [low, high)}.
     *
     * @param low lower bound (inclusive)
     * @param high upper bound (exclusive)
     * @param n number of samples
     * @return the samples
     */
    public int[] integers(int low, int high, int n) {
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = rng.nextInt(low, high);
        return out;
    }

    /**
     * A single uniform integer in {@code [low, high)}.
     */
    public int integer(int low, int high) {
        return rng.nextInt(low, high);
    }

    /**
     * Choose one element uniformly at random.
     *
     * <p>NumPy's unweighted {@code choice} is exactly {@code integers(0, n)}.</p>
     *
     * @param n the population size
     * @return an index in {@code [0, n)}
     */
    public int choice(int n) {
        return rng.nextInt(n);
    }

    /**
     * Choose one index from a weighted population.
     *
     * <p>NumPy implements the weighted case as an inverse-CDF lookup over
     * uniform doubles.</p>
     *
     * @param weights the (unnormalised) weights
     * @return the chosen index
     */
    public int choiceWeighted(double[] weights) {
        return rng.choiceWeighted(weights);
    }

    /**
     * Choose {@code size} distinct elements uniformly at random, without
     * replacement.
     *
     * <p>NumPy draws the full permutation with masked rejection and returns
     * its prefix, so the result is a prefix of
     * {@link #permutation(int)}.</p>
     *
     * @param n the population size
     * @param size how many to pick
     * @return the chosen indices
     */
    public int[] choiceWithoutReplacement(int n, int size) {
        return rng.choiceWithoutReplacement(n, size);
    }

    /**
     * A random permutation of {@code [0, n)}.
     *
     * @param n the population size
     * @return the permuted indices
     */
    public int[] permutation(int n) {
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        rng.shuffle(idx);
        return idx;
    }

    /**
     * Standard normal sample.
     *
     * @param n number of samples
     * @return the samples
     */
    public double[] standardNormal(int n) {
        return rng.standardNormal(n).asDoubleArray();
    }

    /**
     * Uniform random bytes in {@code [0, 256)}.
     *
     * @param n number of bytes
     * @return the bytes
     */
    public int[] bytes(int n) {
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = rng.nextInt(256);
        return out;
    }

    /**
     * Draw an array of uniform doubles directly from the generator.
     *
     * @param low lower bound
     * @param high upper bound
     * @param shape the requested shape
     * @return the samples as an NDArray
     */
    public NDArray uniformArray(double low, double high, long... shape) {
        return rng.uniform(low, high, shape);
    }
}
