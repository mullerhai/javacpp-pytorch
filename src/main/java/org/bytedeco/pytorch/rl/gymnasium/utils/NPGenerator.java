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
package org.bytedeco.pytorch.rl.gymnasium.utils;

import java.util.SplittableRandom;

/**
 * Numpy-style random number generator for Java.
 *
 * <p>
 * This class provides a numpy.random.Generator-like interface for Java,
 * supporting various random number generation methods.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * NPGenerator rng = new NPGenerator(42);
 * float[] sample = rng.random(new long[]{3, 4});  // Uniform [0, 1)
 * int action = rng.integers(0, 2);                // Discrete choice
 * }</pre>
 */
public class NPGenerator {

    private final SplittableRandom random;
    private long state;

    /**
     * Create a generator with a random seed.
     */
    public NPGenerator() {
        this(new SplittableRandom());
    }

    /**
     * Create a generator with a specific seed.
     *
     * @param seed The seed value
     */
    public NPGenerator(long seed) {
        this.random = new SplittableRandom(seed);
        this.state = seed;
    }

    /**
     * Create a generator from an existing SplittableRandom.
     */
    private NPGenerator(SplittableRandom random) {
        this.random = random;
        this.state = System.nanoTime();
    }

    /**
     * Generate a random float in [0, 1).
     *
     * @return Random float in [0, 1)
     */
    public float randomFloat() {
        return random.nextFloat();
    }

    /**
     * Generate a random double in [0, 1).
     *
     * @return Random double in [0, 1)
     */
    public double randomDouble() {
        return random.nextDouble();
    }

    /**
     * Generate a random integer in [0, bound).
     *
     * @param bound Upper bound (exclusive)
     * @return Random integer in [0, bound)
     */
    public int randomInt(int bound) {
        return random.nextInt(bound);
    }

    /**
     * Generate a random integer in [origin, bound).
     *
     * @param origin Lower bound (inclusive)
     * @param bound Upper bound (exclusive)
     * @return Random integer in [origin, bound)
     */
    public int randomInt(int origin, int bound) {
        return random.nextInt(origin, bound);
    }

    /**
     * Generate a random long.
     *
     * @return Random long
     */
    public long randomLong() {
        return random.nextLong();
    }

    /**
     * Generate a random boolean.
     *
     * @return Random boolean
     */
    public boolean randomBoolean() {
        return random.nextBoolean();
    }

    /**
     * Generate a random float array with uniform distribution in [0, 1).
     *
     * @param shape The shape of the array
     * @return Random float array
     */
    public float[] randomFloats(long[] shape) {
        int size = (int) computeSize(shape);
        float[] result = new float[size];
        for (int i = 0; i < size; i++) {
            result[i] = randomFloat();
        }
        return result;
    }

    /**
     * Generate a random double array with uniform distribution in [0, 1).
     *
     * @param shape The shape of the array
     * @return Random double array
     */
    public double[] randomDoubles(long[] shape) {
        int size = (int) computeSize(shape);
        double[] result = new double[size];
        for (int i = 0; i < size; i++) {
            result[i] = randomDouble();
        }
        return result;
    }

    /**
     * Generate a random int array with uniform distribution in [0, bound).
     *
     * @param bound Upper bound (exclusive)
     * @param shape The shape of the array
     * @return Random int array
     */
    public int[] randomInts(int bound, long[] shape) {
        int size = (int) computeSize(shape);
        int[] result = new int[size];
        for (int i = 0; i < size; i++) {
            result[i] = randomInt(bound);
        }
        return result;
    }

    /**
     * Generate a random int array with uniform distribution in [low, high).
     *
     * @param low Lower bound (inclusive)
     * @param high Upper bound (exclusive)
     * @param shape The shape of the array
     * @return Random int array
     */
    public int[] randomInts(int low, int high, long[] shape) {
        int size = (int) computeSize(shape);
        int[] result = new int[size];
        for (int i = 0; i < size; i++) {
            result[i] = randomInt(low, high);
        }
        return result;
    }

    /**
     * Fill a float array with random values in [0, 1).
     *
     * @param arr The array to fill
     */
    public void randomFloats(float[] arr) {
        for (int i = 0; i < arr.length; i++) {
            arr[i] = randomFloat();
        }
    }

    /**
     * Fill a double array with random values in [0, 1).
     *
     * @param arr The array to fill
     */
    public void randomDoubles(double[] arr) {
        for (int i = 0; i < arr.length; i++) {
            arr[i] = randomDouble();
        }
    }

    /**
     * Fill an int array with random values in [0, bound).
     *
     * @param arr The array to fill
     * @param bound Upper bound (exclusive)
     */
    public void randomInts(int[] arr, int bound) {
        for (int i = 0; i < arr.length; i++) {
            arr[i] = randomInt(bound);
        }
    }

    /**
     * Sample from a categorical distribution.
     *
     * @param probabilities The probability of each category
     * @return The sampled category index
     */
    public int categorical(double[] probabilities) {
        double r = randomDouble() * sum(probabilities);
        double cumulative = 0.0;
        for (int i = 0; i < probabilities.length; i++) {
            cumulative += probabilities[i];
            if (r < cumulative) {
                return i;
            }
        }
        return probabilities.length - 1;
    }

    /**
     * Sample from a categorical distribution.
     *
     * @param probabilities The probability of each category
     * @return The sampled category index
     */
    public int categorical(float[] probabilities) {
        double[] probs = new double[probabilities.length];
        for (int i = 0; i < probabilities.length; i++) {
            probs[i] = probabilities[i];
        }
        return categorical(probs);
    }

    /**
     * Generate a random sample from a standard normal distribution.
     *
     * @return Random sample from N(0, 1)
     */
    public double standardNormal() {
        return random.nextGaussian();
    }

    /**
     * Generate a random sample from a normal distribution.
     *
     * @param mean Mean of the distribution
     * @param std Standard deviation
     * @return Random sample from N(mean, std^2)
     */
    public double normal(double mean, double std) {
        return mean + std * standardNormal();
    }

    /**
     * Generate random samples from a standard normal distribution.
     *
     * @param shape The shape of the output
     * @return Random samples from N(0, 1)
     */
    public double[] standardNormals(long[] shape) {
        int size = (int) computeSize(shape);
        double[] result = new double[size];
        for (int i = 0; i < size; i++) {
            result[i] = standardNormal();
        }
        return result;
    }

    /**
     * Generate random samples from a normal distribution.
     *
     * @param shape The shape of the output
     * @param mean Mean of the distribution
     * @param std Standard deviation
     * @return Random samples from N(mean, std^2)
     */
    public double[] normals(long[] shape, double mean, double std) {
        int size = (int) computeSize(shape);
        double[] result = new double[size];
        for (int i = 0; i < size; i++) {
            result[i] = normal(mean, std);
        }
        return result;
    }

    /**
     * Generate a random integer from a Poisson distribution.
     *
     * @param lambda The lambda parameter
     * @return Random sample from Poisson(lambda)
     */
    public int poisson(double lambda) {
        // Simple inverse transform sampling for Poisson
        double L = Math.exp(-lambda);
        double p = 1.0;
        int k = 0;
        do {
            k++;
            p *= randomDouble();
        } while (p > L);
        return k - 1;
    }

    /**
     * Get the internal SplittableRandom for advanced operations.
     *
     * @return The internal random generator
     */
    public SplittableRandom getRandom() {
        return random;
    }

    /**
     * Fork this generator to create a new independent generator.
     *
     * @return A new generator with the same state
     */
    public NPGenerator fork() {
        return new NPGenerator(random.split());
    }

    /**
     * Compute the total size from a shape.
     */
    private static long computeSize(long[] shape) {
        if (shape == null || shape.length == 0) {
            return 1;
        }
        long size = 1;
        for (long dim : shape) {
            size *= dim;
        }
        return size;
    }

    /**
     * Sum an array of doubles.
     */
    private static double sum(double[] arr) {
        double s = 0.0;
        for (double v : arr) {
            s += v;
        }
        return s;
    }

    @Override
    public String toString() {
        return "NPGenerator{state=" + state + "}";
    }
}
