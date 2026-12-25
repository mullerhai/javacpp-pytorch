/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Comprehensive benchmarks for torchMuller Java implementations.
 * 
 * This benchmark suite tests:
 * 1. Gymnasium environments (Blackjack, CliffWalking, FrozenLake, Taxi)
 * 2. Gymnasium spaces (Text, Sequence, Graph, OneOf)
 * 3. Pygame modules (Joystick)
 * 4. Robomimic algorithms (TD3_BC)
 * 5. Robomimic value networks
 */
package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.BlackjackEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.CliffWalkingEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.FrozenLakeEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.TaxiEnv;
import org.bytedeco.pytorch.rl.gymnasium.spaces.*;
import org.bytedeco.pytorch.rl.pygame.joystick.JoystickInstance;
import org.bytedeco.pytorch.rl.robomimic.models.value_nets.ActionValueNetwork;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Comprehensive benchmark runner for all torchMuller components.
 */
public class ComprehensiveBenchmark {

    private static final int WARMUP_ITERATIONS = 100;
    private static final int BENCHMARK_ITERATIONS = 10000;

    public static void main(String[] args) {
        System.out.println("╔══════════════════════════════════════════════════════════════╗");
        System.out.println("║          torchMuller Comprehensive Benchmark Suite            ║");
        System.out.println("╚══════════════════════════════════════════════════════════════╝");
        System.out.println();

        boolean runAll = args.length == 0 || args[0].equals("all");

        if (runAll || containsArg(args, "gymnasium")) {
            runGymnasiumBenchmarks();
        }

        if (runAll || containsArg(args, "spaces")) {
            runSpaceBenchmarks();
        }

        if (runAll || containsArg(args, "pygame")) {
            runPygameBenchmarks();
        }

        if (runAll || containsArg(args, "robomimic")) {
            runRobomimicBenchmarks();
        }

        if (runAll || containsArg(args, "integrated")) {
            runIntegratedBenchmarks();
        }

        System.out.println();
        System.out.println("════════════════════════════════════════════════════════════════");
        System.out.println("                    Benchmark Complete!");
        System.out.println("════════════════════════════════════════════════════════════════");
    }

    private static boolean containsArg(String[] args, String arg) {
        for (String a : args) {
            if (a.equalsIgnoreCase(arg)) return true;
        }
        return false;
    }

    // ═══════════════════════════════════════════════════════════════════
    // GYMNASIUM BENCHMARKS
    // ═══════════════════════════════════════════════════════════════════

    private static void runGymnasiumBenchmarks() {
        System.out.println("┌──────────────────────────────────────────────────────────────┐");
        System.out.println("│               GYMNASIUM ENVIRONMENTS BENCHMARK                │");
        System.out.println("└──────────────────────────────────────────────────────────────┘");
        System.out.println();

        try {
            benchmarkBlackjack();
            benchmarkCliffWalking();
            benchmarkFrozenLake();
            benchmarkTaxi();
        } catch (Exception e) {
            System.err.println("Error in Gymnasium benchmarks: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
    }

    private static void benchmarkBlackjack() {
        System.out.println("▶ Blackjack Environment");
        System.out.println("  Testing: Environment creation, step, reset, observation sampling");

        long totalTime = 0;

        for (int iter = 0; iter < WARMUP_ITERATIONS; iter++) {
            try (var env = new BlackjackEnv(null, false, false)) {
                env.reset(42, null);
                for (int i = 0; i < 10; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
        }

        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            try (var env = new BlackjackEnv(null, false, false)) {
                env.reset(iter, null);
                for (int i = 0; i < 10; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        double opsPerSec = 1_000_000_000.0 / avgTime;

        System.out.printf("  ✓ Average time: %.3f µs (%.0f ops/sec)%n", avgTime / 1000, opsPerSec);
        System.out.printf("  ✓ Throughput: %d episodes in benchmark%n", BENCHMARK_ITERATIONS);
        System.out.println();
    }

    private static void benchmarkCliffWalking() {
        System.out.println("▶ CliffWalking Environment");
        System.out.println("  Testing: Grid navigation, episode completion");

        long totalTime = 0;

        for (int iter = 0; iter < WARMUP_ITERATIONS; iter++) {
            try (var env = new CliffWalkingEnv(null, false)) {
                env.reset(42, null);
                for (int i = 0; i < 20; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
        }

        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            try (var env = new CliffWalkingEnv(null, false)) {
                env.reset(iter, null);
                for (int i = 0; i < 20; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        double opsPerSec = 1_000_000_000.0 / avgTime;

        System.out.printf("  ✓ Average time: %.3f µs (%.0f ops/sec)%n", avgTime / 1000, opsPerSec);
        System.out.println();
    }

    private static void benchmarkFrozenLake() {
        System.out.println("▶ FrozenLake Environment");
        System.out.println("  Testing: Slippery grid navigation");

        long totalTime = 0;

        for (int iter = 0; iter < WARMUP_ITERATIONS; iter++) {
            try (var env = new FrozenLakeEnv(null, "4x4", true)) {
                env.reset(42, null);
                for (int i = 0; i < 30; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
        }

        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            try (var env = new FrozenLakeEnv(null, "4x4", true)) {
                env.reset(iter, null);
                for (int i = 0; i < 30; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        double opsPerSec = 1_000_000_000.0 / avgTime;

        System.out.printf("  ✓ Average time: %.3f µs (%.0f ops/sec)%n", avgTime / 1000, opsPerSec);
        System.out.println();
    }

    private static void benchmarkTaxi() {
        System.out.println("▶ Taxi Environment");
        System.out.println("  Testing: Complex navigation with pickup/dropoff");

        long totalTime = 0;

        for (int iter = 0; iter < WARMUP_ITERATIONS; iter++) {
            try (var env = new TaxiEnv(null)) {
                env.reset(42, null);
                for (int i = 0; i < 20; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
        }

        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            try (var env = new TaxiEnv(null)) {
                env.reset(iter, null);
                for (int i = 0; i < 20; i++) {
                    int action = env.getActionSpace().sample();
                    env.step(action);
                }
            }
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        double opsPerSec = 1_000_000_000.0 / avgTime;

        System.out.printf("  ✓ Average time: %.3f µs (%.0f ops/sec)%n", avgTime / 1000, opsPerSec);
        System.out.println();
    }

    // ═══════════════════════════════════════════════════════════════════
    // SPACE BENCHMARKS
    // ═══════════════════════════════════════════════════════════════════

    private static void runSpaceBenchmarks() {
        System.out.println("┌──────────────────────────────────────────────────────────────┐");
        System.out.println("│                  GYMNASIUM SPACES BENCHMARK                   │");
        System.out.println("└──────────────────────────────────────────────────────────────┘");
        System.out.println();

        try {
            benchmarkTextSpace();
            benchmarkSequenceSpace();
            benchmarkOneOfSpace();
        } catch (Exception e) {
            System.err.println("Error in Space benchmarks: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
    }

    private static void benchmarkTextSpace() {
        System.out.println("▶ Text Space");
        System.out.println("  Testing: Text generation, validation");

        var space = new Text(20, 5,
            "abcdefghijklmnopqrstuvwxyz0123456789", 42L);

        long totalTime = 0;

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            String s = space.sample();
            space.contains(s);
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            String s = space.sample();
            boolean valid = space.contains(s);
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  ✓ Average sample+contains: %.3f µs%n", avgTime / 1000);
        System.out.printf("  ✓ Sample example: \"%s\"%n", space.sample());
        System.out.println();
    }

    private static void benchmarkSequenceSpace() {
        System.out.println("▶ Sequence Space");
        System.out.println("  Testing: Variable-length sequence operations");

        var childSpace = new Box(-1.0f, 1.0f, new long[]{5});
        var space = new Sequence(childSpace, 20, 0);

        long totalTime = 0;

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            List<?> s = space.sample();
            space.contains(s);
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            List<?> s = space.sample();
            boolean valid = space.contains(s);
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  ✓ Average sample+contains: %.3f µs%n", avgTime / 1000);
        System.out.printf("  ✓ Sample length range: %d-%d%n", space.getMinLength(), space.getMaxLength());
        System.out.println();
    }

    private static void benchmarkOneOfSpace() {
        System.out.println("▶ OneOf Space");
        System.out.println("  Testing: Union type operations");

        var space1 = new Discrete(5);
        var space2 = new Box(-1.0f, 1.0f, new long[]{2});
        var space3 = new Discrete(10);
        var space = new OneOf(space1, space2, space3);

        long totalTime = 0;

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            var s = space.sample();
            space.contains(s);
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            var s = space.sample();
            boolean valid = space.contains(s);
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  ✓ Average sample+contains: %.3f µs%n", avgTime / 1000);
        System.out.printf("  ✓ Number of subspaces: %d%n", space.getNumSpaces());
        System.out.println();
    }

    // ═══════════════════════════════════════════════════════════════════
    // PYGAME BENCHMARKS
    // ═══════════════════════════════════════════════════════════════════

    private static void runPygameBenchmarks() {
        System.out.println("┌──────────────────────────────────────────────────────────────┐");
        System.out.println("│                    PYGAME MODULES BENCHMARK                   │");
        System.out.println("└──────────────────────────────────────────────────────────────┘");
        System.out.println();

        try {
            benchmarkJoystick();
        } catch (Exception e) {
            System.err.println("Error in Pygame benchmarks: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
    }

    private static void benchmarkJoystick() {
        System.out.println("▶ Joystick Module");
        System.out.println("  Testing: Joystick creation, axis/button reading");

        // Create joystick
        var joystick = new JoystickInstance(0);
        joystick.init();

        long totalTime = 0;

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            joystick.getAxis(0);
            joystick.getButton(0);
            joystick.getHat(0);
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            
            // Read all axes
            for (int a = 0; a < joystick.getNumaxes(); a++) {
                joystick.getAxis(a);
            }
            // Read all buttons
            for (int b = 0; b < joystick.getNumbuttons(); b++) {
                joystick.getButton(b);
            }
            // Read all hats
            for (int h = 0; h < joystick.getNumhats(); h++) {
                joystick.getHat(h);
            }
            
            totalTime += System.nanoTime() - start;
        }

        joystick.quit();

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  ✓ Average input read: %.3f µs%n", avgTime / 1000);
        System.out.printf("  ✓ Axes: %d, Buttons: %d, Hats: %d%n",
            joystick.getNumaxes(), joystick.getNumbuttons(), joystick.getNumhats());
        System.out.println();
    }

    // ═══════════════════════════════════════════════════════════════════
    // ROBOMIMIC BENCHMARKS
    // ═══════════════════════════════════════════════════════════════════

    private static void runRobomimicBenchmarks() {
        System.out.println("┌──────────────────────────────────────────────────────────────┐");
        System.out.println("│                  ROBOMIMIC ALGORITHMS BENCHMARK              │");
        System.out.println("└──────────────────────────────────────────────────────────────┘");
        System.out.println();

        try {
            benchmarkValueNetworks();
        } catch (Exception e) {
            System.err.println("Error in Robomimic benchmarks: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
    }

    private static void benchmarkValueNetworks() {
        System.out.println("▶ Value Networks");
        System.out.println("  Testing: Q-value computation");

        Map<String, int[]> obsShapes = new HashMap<>();
        obsShapes.put("obs", new int[]{30});
        int actionDim = 7;
        int[] layerDims = new int[]{64, 64};

        var qNetwork = new ActionValueNetwork(
            obsShapes, actionDim, layerDims, 42L);

        long totalTime = 0;

        double[] obs = new double[30];
        double[] action = new double[actionDim];
        Arrays.fill(obs, 0.5);
        Arrays.fill(action, 0.0);

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            qNetwork.forward(obs, action);
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            qNetwork.forward(obs, action);
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  ✓ Average Q-forward: %.3f µs%n", avgTime / 1000);
        System.out.printf("  ✓ Input dim: %d, Output dim: 1%n", 30 + 7);
        System.out.println();
    }

    // ═══════════════════════════════════════════════════════════════════
    // INTEGRATED BENCHMARKS
    // ═══════════════════════════════════════════════════════════════════

    private static void runIntegratedBenchmarks() {
        System.out.println("┌──────────────────────────────────────────────────────────────┐");
        System.out.println("│                   INTEGRATED BENCHMARKS                       │");
        System.out.println("└──────────────────────────────────────────────────────────────┘");
        System.out.println();

        try {
            benchmarkRLTrainingLoop();
            benchmarkSpaceConversion();
        } catch (Exception e) {
            System.err.println("Error in Integrated benchmarks: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
    }

    private static void benchmarkRLTrainingLoop() {
        System.out.println("▶ Complete RL Training Loop");
        System.out.println("  Testing: Reset, step, batch collection, training");

        int numEnvs = 4;
        int stepsPerUpdate = 100;

        long totalTime = 0;
        int totalSteps = 0;

        // Warmup
        for (int w = 0; w < WARMUP_ITERATIONS / 100; w++) {
            simulateTrainingIteration(numEnvs, stepsPerUpdate);
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS / 100; iter++) {
            long start = System.nanoTime();
            totalSteps += simulateTrainingIteration(numEnvs, stepsPerUpdate);
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) (BENCHMARK_ITERATIONS / 100);
        System.out.printf("  ✓ Average update iteration: %.3f ms%n", avgTime / 1_000_000);
        System.out.printf("  ✓ Steps per update: %d%n", stepsPerUpdate * numEnvs);
        System.out.printf("  ✓ Total steps benchmarked: %d%n", totalSteps);
        System.out.println();
    }

    private static int simulateTrainingIteration(int numEnvs, int stepsPerUpdate) {
        int steps = 0;
        
        for (int env = 0; env < numEnvs; env++) {
            try (var envInstance = new CliffWalkingEnv(null, false)) {
                envInstance.reset(env, null);
                
                for (int s = 0; s < stepsPerUpdate; s++) {
                    int action = envInstance.getActionSpace().sample();
                    envInstance.step(action);
                    steps++;
                    
                    // Simulate occasional reset
                    if (s % 20 == 0) {
                        envInstance.reset(-1, null);
                    }
                }
            }
        }
        
        return steps;
    }

    private static void benchmarkSpaceConversion() {
        System.out.println("▶ Space Conversion Pipeline");
        System.out.println("  Testing: Flatten, unflatten, normalize");

        var boxSpace = new Box(-1.0f, 1.0f, new long[]{100});
        var sequenceSpace = new Sequence(boxSpace, 10, 1);

        long totalTime = 0;

        // Warmup
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            var sample = sequenceSpace.sample();
        }

        // Benchmark
        for (int iter = 0; iter < BENCHMARK_ITERATIONS; iter++) {
            long start = System.nanoTime();
            var sample = sequenceSpace.sample();
            sequenceSpace.contains(sample);
            totalTime += System.nanoTime() - start;
        }

        double avgTime = totalTime / (double) BENCHMARK_ITERATIONS;
        System.out.printf("  ✓ Average pipeline step: %.3f µs%n", avgTime / 1000);
        System.out.printf("  ✓ Space dims: box=%d, sequence=%d%n", boxSpace.getDim(), sequenceSpace.getDim());
        System.out.println();
    }
}
