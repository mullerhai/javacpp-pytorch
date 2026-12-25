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
package org.bytedeco.pytorch.rl.gymnasium.benchmarks;

import java.util.Random;
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.vector.SyncVectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.TimeLimitWrapper;

/**
 * Benchmark suite for Gymnasium Java environments.
 *
 * <p>
 * This class provides various benchmarks to measure the performance
 * of environments, spaces, and wrappers.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Run all benchmarks
 * BenchmarkRunner runner = new BenchmarkRunner();
 * runner.runAllBenchmarks();
 *
 * // Run specific benchmark
 * runner.benchmarkEnvironmentStep("CartPole", () -> new CartPoleEnv(null), 10000);
 * }</pre>
 */
public class BenchmarkRunner {

    /** Number of warmup iterations */
    private static final int WARMUP_ITERATIONS = 1000;

    /** Number of benchmark iterations */
    private static final int BENCHMARK_ITERATIONS = 100000;

    /** Random generator for actions */
    private final Random random;

    /**
     * Create a new benchmark runner.
     */
    public BenchmarkRunner() {
        this.random = new Random(42);
    }

    /**
     * Run all benchmarks.
     */
    public void runAllBenchmarks() {
        System.out.println("=== Gymnasium Java Benchmark Suite ===\n");

        benchmarkCartPoleReset();
        benchmarkCartPoleStep();
        benchmarkMountainCarReset();
        benchmarkMountainCarStep();
        benchmarkSpaceSampling();
        benchmarkVectorEnv();
        benchmarkWrapperOverhead();

        System.out.println("\n=== Benchmark Complete ===");
    }

    /**
     * Benchmark CartPole environment reset.
     */
    public void benchmarkCartPoleReset() {
        System.out.println("--- CartPole Reset Benchmark ---");

        try (CartPoleEnv env = new CartPoleEnv(null)) {
            // Warmup
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                env.reset(0, null);
            }

            // Benchmark
            long startTime = System.nanoTime();
            for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
                env.reset(i, null);
            }
            long endTime = System.nanoTime();

            double avgTimeNs = (endTime - startTime) / (double) BENCHMARK_ITERATIONS;
            double throughput = 1_000_000_000.0 / avgTimeNs;

            System.out.printf("  Average time: %.2f ns/reset%n", avgTimeNs);
            System.out.printf("  Throughput: %.0f resets/second%n", throughput);
        }
    }

    /**
     * Benchmark CartPole environment step.
     */
    public void benchmarkCartPoleStep() {
        System.out.println("\n--- CartPole Step Benchmark ---");

        try (CartPoleEnv env = new CartPoleEnv(null)) {
            env.reset(0, null);

            // Warmup
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                env.step(random.nextInt(2));
            }

            // Benchmark
            long startTime = System.nanoTime();
            for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
                env.step(random.nextInt(2));
            }
            long endTime = System.nanoTime();

            double avgTimeNs = (endTime - startTime) / (double) BENCHMARK_ITERATIONS;
            double throughput = 1_000_000_000.0 / avgTimeNs;

            System.out.printf("  Average time: %.2f ns/step%n", avgTimeNs);
            System.out.printf("  Throughput: %.0f steps/second%n", throughput);
        }
    }

    /**
     * Benchmark MountainCar environment reset.
     */
    public void benchmarkMountainCarReset() {
        System.out.println("\n--- MountainCar Reset Benchmark ---");

        try (MountainCarEnv env = new MountainCarEnv(null)) {
            // Warmup
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                env.reset(0, null);
            }

            // Benchmark
            long startTime = System.nanoTime();
            for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
                env.reset(i, null);
            }
            long endTime = System.nanoTime();

            double avgTimeNs = (endTime - startTime) / (double) BENCHMARK_ITERATIONS;
            double throughput = 1_000_000_000.0 / avgTimeNs;

            System.out.printf("  Average time: %.2f ns/reset%n", avgTimeNs);
            System.out.printf("  Throughput: %.0f resets/second%n", throughput);
        }
    }

    /**
     * Benchmark MountainCar environment step.
     */
    public void benchmarkMountainCarStep() {
        System.out.println("\n--- MountainCar Step Benchmark ---");

        try (MountainCarEnv env = new MountainCarEnv(null)) {
            env.reset(0, null);

            // Warmup
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                env.step(random.nextInt(3));
            }

            // Benchmark
            long startTime = System.nanoTime();
            for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
                env.step(random.nextInt(3));
            }
            long endTime = System.nanoTime();

            double avgTimeNs = (endTime - startTime) / (double) BENCHMARK_ITERATIONS;
            double throughput = 1_000_000_000.0 / avgTimeNs;

            System.out.printf("  Average time: %.2f ns/step%n", avgTimeNs);
            System.out.printf("  Throughput: %.0f steps/second%n", throughput);
        }
    }

    /**
     * Benchmark space sampling operations.
     */
    public void benchmarkSpaceSampling() {
        System.out.println("\n--- Space Sampling Benchmark ---");

        // Benchmark Discrete space
        Discrete discreteSpace = new Discrete(2);
        System.out.println("Discrete(2) sampling:");

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            discreteSpace.sample();
        }

        // Benchmark
        long startTime = System.nanoTime();
        for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
            discreteSpace.sample();
        }
        long endTime = System.nanoTime();

        double avgTimeNs = (endTime - startTime) / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  Average time: %.2f ns/sample%n", avgTimeNs);

        // Benchmark Box space
        Box boxSpace = new Box(-1.0f, 1.0f, new long[]{4});
        System.out.println("\nBox(-1, 1, shape=4) sampling:");

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            boxSpace.sample();
        }

        // Benchmark
        startTime = System.nanoTime();
        for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
            boxSpace.sample();
        }
        endTime = System.nanoTime();

        avgTimeNs = (endTime - startTime) / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  Average time: %.2f ns/sample%n", avgTimeNs);
    }

    /**
     * Benchmark vectorized environment.
     */
    public void benchmarkVectorEnv() {
        System.out.println("\n--- Vectorized Environment Benchmark ---");

        int numEnvs = 8;
        int iterations = BENCHMARK_ITERATIONS / 10; // Fewer iterations for vector env

        @SuppressWarnings("unchecked")
        Supplier<Env<float[], Integer>>[] factories = new Supplier[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            factories[i] = () -> new CartPoleEnv(null);
        }

        try (SyncVectorEnv<float[], Integer> vecEnv =
             new SyncVectorEnv<>(factories)) {

            vecEnv.reset(0, null);

            // Generate random actions
            Integer[][] actions = new Integer[iterations][numEnvs];
            for (int i = 0; i < iterations; i++) {
                for (int j = 0; j < numEnvs; j++) {
                    actions[i][j] = random.nextInt(2);
                }
            }

            // Warmup
            for (int i = 0; i < 100; i++) {
                vecEnv.step(actions[i]);
            }

            // Benchmark
            long startTime = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                vecEnv.step(actions[i]);
            }
            long endTime = System.nanoTime();

            double avgTimeNs = (endTime - startTime) / (double) iterations;
            double totalSteps = iterations * numEnvs;
            double throughput = 1_000_000_000.0 / avgTimeNs * numEnvs;

            System.out.printf("  Number of environments: %d%n", numEnvs);
            System.out.printf("  Average time per batch: %.2f ns%n", avgTimeNs);
            System.out.printf("  Average time per step: %.2f ns%n", avgTimeNs / numEnvs);
            System.out.printf("  Throughput: %.0f steps/second%n", throughput);
        }
    }

    /**
     * Benchmark wrapper overhead.
     */
    public void benchmarkWrapperOverhead() {
        System.out.println("\n--- Wrapper Overhead Benchmark ---");

        // Benchmark without wrapper
        long unwrappedTime;
        try (CartPoleEnv env = new CartPoleEnv(null)) {
            env.reset(0, null);

            long startTime = System.nanoTime();
            for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
                env.step(random.nextInt(2));
            }
            long endTime = System.nanoTime();
            unwrappedTime = endTime - startTime;

            System.out.printf("Without wrapper: %.2f ns/step%n", unwrappedTime / (double) BENCHMARK_ITERATIONS);
        }

        // Benchmark with TimeLimitWrapper
        try (CartPoleEnv env = new CartPoleEnv(null)) {
            var wrapped = new TimeLimitWrapper<>(env, 500);
            wrapped.reset(0, null);

            long startTime = System.nanoTime();
            for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
                wrapped.step(random.nextInt(2));
            }
            long endTime = System.nanoTime();
            long wrappedTime = endTime - startTime;

            double overhead = (wrappedTime - unwrappedTime) / (double) unwrappedTime * 100;

            System.out.printf("With TimeLimitWrapper: %.2f ns/step%n", wrappedTime / (double) BENCHMARK_ITERATIONS);
            System.out.printf("Wrapper overhead: %.2f%%%n", overhead);
        }
    }

    /**
     * Benchmark a specific environment.
     */
    public void benchmarkEnvironmentStep(String name, Supplier<Env<?, ?>> envFactory, int iterations) {
        System.out.printf("--- %s Step Benchmark ---%n", name);

        @SuppressWarnings("unchecked")
        Env<Object, Object> env = (Env<Object, Object>) envFactory.get();
        try {
            env.reset(0, null);

            // Warmup
            for (int i = 0; i < 1000; i++) {
                env.step(0);
            }

            // Benchmark
            long startTime = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                env.step(0);
            }
            long endTime = System.nanoTime();

            double avgTimeNs = (endTime - startTime) / (double) iterations;
            double throughput = 1_000_000_000.0 / avgTimeNs;

            System.out.printf("  Average time: %.2f ns/step%n", avgTimeNs);
            System.out.printf("  Throughput: %.0f steps/second%n", throughput);
        } finally {
            env.close();
        }
    }

    /**
     * Run a simple benchmark and return results.
     */
    public BenchmarkResult runSimpleBenchmark(String name, Runnable operation, int warmup, int iterations) {
        // Warmup
        for (int i = 0; i < warmup; i++) {
            operation.run();
        }

        // Benchmark
        long startTime = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            operation.run();
        }
        long endTime = System.nanoTime();

        double avgTimeNs = (endTime - startTime) / (double) iterations;
        double stdDevNs = 0; // Could add multiple runs for stddev

        return new BenchmarkResult(name, avgTimeNs, stdDevNs, iterations);
    }

    /**
     * Benchmark result holder.
     */
    public static class BenchmarkResult {
        private final String name;
        private final double avgTimeNs;
        private final double stdDevNs;
        private final int iterations;

        public BenchmarkResult(String name, double avgTimeNs, double stdDevNs, int iterations) {
            this.name = name;
            this.avgTimeNs = avgTimeNs;
            this.stdDevNs = stdDevNs;
            this.iterations = iterations;
        }

        public String getName() {
            return name;
        }

        public double getAvgTimeNs() {
            return avgTimeNs;
        }

        public double getStdDevNs() {
            return stdDevNs;
        }

        public int getIterations() {
            return iterations;
        }

        public double getThroughput() {
            return 1_000_000_000.0 / avgTimeNs;
        }

        @Override
        public String toString() {
            return String.format("%s: %.2f ns (%.0f ops/sec)", name, avgTimeNs, getThroughput());
        }
    }

    /**
     * Main entry point.
     */
    public static void main(String[] args) {
        BenchmarkRunner runner = new BenchmarkRunner();
        runner.runAllBenchmarks();
    }
}
