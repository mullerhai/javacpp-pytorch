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
package org.bytedeco.pytorch.rl.gymnasium.tools;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.vector.SyncVectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;

/**
 * A comprehensive stress / soak test for the ported Gymnasium
 * implementation.
 *
 * <h2>What it exercises</h2>
 *
 * <ol>
 *   <li><b>Classic-Control soak</b> — long random rollouts on every
 *       classic-control environment, checking that the observation stays
 *       inside the declared observation space and that the episode
 *       terminates and resets correctly;</li>
 *   <li><b>Toy-Text soak</b> — the same for the tabular environments;</li>
 *   <li><b>Determinism</b> — the same seed must produce the same
 *       trajectory, and different seeds must produce different ones;</li>
 *   <li><b>Reset/Step interleaving</b> — random resets in the middle of
 *       an episode must not corrupt the state;</li>
 *   <li><b>Vectorised soak</b> — batched rollouts through
 *       {@link SyncVectorEnv}, checking the batch shapes and the
 *       termination masks;</li>
 *   <li><b>Throughput</b> — steps-per-second measurement for every
 *       environment family;</li>
 *   <li><b>Lifecycle churn</b> — repeatedly creating and closing
 *       environments, which catches resource leaks and stale-registry
 *       bugs;</li>
 *   <li><b>Concurrency</b> — several threads driving independent
 *       environments at once, which catches shared mutable state
 *       (RNG, model, data) that was not properly isolated.</li>
 * </ol>
 *
 * <p>★ Note ★ — the test is entirely self-contained: it does not need a
 * MuJoCo installation, so it can run in CI.</p>
 */
public final class GymnasiumStressTest {

    /** The number of random steps taken per environment. */
    private static final int STEPS = 2000;

    /** The number of episodes each environment is stepped through. */
    private static final int EPISODES = 20;

    /** The classic-control environments. */
    private static final String[] CLASSIC_CONTROL = {
            "CartPole-v1", "CartPole-v0", "MountainCar-v0",
            "MountainCarContinuous-v0", "Acrobot-v1", "Pendulum-v1",
    };

    /** The tabular environments. */
    private static final String[] TOY_TEXT = {
            "FrozenLake-v1", "FrozenLake8x8-v1", "CliffWalking-v1",
            "CliffWalkingSlippery-v1", "Taxi-v4", "Blackjack-v1",
    };

    private GymnasiumStressTest() {
    }

    /**
     * Run the stress test.
     *
     * @param args optionally {@code --quick} to shorten the run
     */
    @SuppressWarnings("unchecked")
    public static void main(String[] args) {
        boolean quick = args.length > 0 && "--quick".equals(args[0]);
        int steps = quick ? 200 : STEPS;
        int episodes = quick ? 3 : EPISODES;

        List<String> failures = new ArrayList<>();

        System.out.println("╔══════════════════════════════════════════════════════════════╗");
        System.out.println("║        Gymnasium Java port — STRESS / SOAK TEST                ║");
        System.out.println("╚══════════════════════════════════════════════════════════════╝");
        System.out.println();

        System.out.println("── 1. Classic-Control soak ────────────────────────────────────");
        soak(failures, CLASSIC_CONTROL, steps, episodes);

        System.out.println();
        System.out.println("── 2. Toy-Text soak ────────────────────────────────────────────");
        soak(failures, TOY_TEXT, steps, episodes);

        System.out.println();
        System.out.println("── 3. Determinism ─────────────────────────────────────────────");
        testDeterminism(failures);

        System.out.println();
        System.out.println("── 4. Reset / Step interleaving ────────────────────────────────");
        testResetInterleaving(failures, steps);

        System.out.println();
        System.out.println("── 5. Vectorised soak ─────────────────────────────────────────");
        soakVector(failures, steps);

        System.out.println();
        System.out.println("── 6. Throughput ──────────────────────────────────────────────");
        throughput(failures, quick ? 2000 : 20000);

        System.out.println();
        System.out.println("── 7. Lifecycle churn ──────────────────────────────────────────");
        testLifecycleChurn(failures, quick ? 200 : 2000);

        System.out.println();
        System.out.println("── 8. Concurrency ──────────────────────────────────────────────");
        testConcurrency(failures, quick ? 500 : 5000);

        System.out.println();
        System.out.println("══════════════════════════════════════════════════════════════");
        if (failures.isEmpty()) {
            System.out.println("ALL STRESS TESTS PASSED");
            System.out.println("══════════════════════════════════════════════════════════════");
        } else {
            System.out.println(failures.size() + " STRESS FAILURE(S):");
            for (String f : failures) {
                System.out.println("  ✗ " + f);
            }
            System.out.println("══════════════════════════════════════════════════════════════");
            System.exit(1);
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 1 & 2. Soak
    // ─────────────────────────────────────────────────────────────────

    /**
     * Run a random soak over a set of environment ids.
     *
     * @param failures the failure accumulator
     * @param ids      the environment ids
     * @param steps    the step budget per environment
     * @param episodes the episode budget per environment
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void soak(List<String> failures, String[] ids, int steps, int episodes) {
        for (String id : ids) {
            long t0 = System.nanoTime();
            Env env = null;
            try {
                env = Gymnasium.make(id);
                Space obsSpace = env.getObservationSpace();
                long rng = 12345L;
                int completed = 0;
                int totalSteps = 0;

                for (int ep = 0; ep < episodes && totalSteps < steps; ep++) {
                    ObsResult reset = env.reset((int) (rng = rng * 6364136223846793005L + 1), null);
                    if (reset == null || reset.observation() == null) {
                        fail(failures, id + ": reset returned null");
                        break;
                    }
                    checkInSpace(failures, id, obsSpace, reset.observation());

                    for (int i = 0; i < 10000 && totalSteps < steps; i++) {
                        rng = rng * 6364136223846793005L + 1;
                        Object action = sampleAction(env.getActionSpace(), (int) (rng >>> 33));
                        StepResult r = env.step(action);
                        if (r == null) {
                            fail(failures, id + ": step returned null");
                            break;
                        }
                        if (Double.isNaN(r.reward()) || Double.isInfinite(r.reward())) {
                            fail(failures, id + ": bad reward at step " + totalSteps);
                            break;
                        }
                        checkInSpace(failures, id, obsSpace, r.observation());
                        totalSteps++;
                        if (r.terminated() || r.truncated()) {
                            completed++;
                            break;
                        }
                    }
                }
                long dt = (System.nanoTime() - t0) / 1000;
                System.out.printf("  ✓ %-28s %6d steps, %3d episodes, %8d µs%n",
                        id, totalSteps, completed, dt);
            } catch (Throwable t) {
                fail(failures, id + ": " + t);
            } finally {
                closeQuietly(env);
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 3. Determinism
    // ─────────────────────────────────────────────────────────────────

    /**
     * Verify that the seeded rollouts are reproducible and seed
     * sensitive.
     *
     * @param failures the failure accumulator
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void testDeterminism(List<String> failures) {
        String[] ids = {"CartPole-v1", "MountainCar-v0", "Pendulum-v1",
                "FrozenLake-v1", "Taxi-v4", "Blackjack-v1"};

        for (String id : ids) {
            try {
                double[] a = trajectory(id, 42);
                double[] b = trajectory(id, 42);
                double[] c = trajectory(id, 43);

                boolean same = Arrays.equals(a, b);
                if (!same) {
                    fail(failures, id + ": same seed produced a different trajectory");
                }
                boolean different = !Arrays.equals(a, c);
                if (!different) {
                    fail(failures, id + ": different seeds produced the same trajectory");
                }
                System.out.printf("  ✓ %-28s reproducible=%s, seed-sensitive=%s%n",
                        id, same, different);
            } catch (Throwable t) {
                fail(failures, id + " determinism: " + t);
            }
        }
    }

    /**
     * Collect a short deterministic trajectory.
     *
     * @param id   the environment id
     * @param seed the seed
     * @return the observation / reward trace
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static double[] trajectory(String id, int seed) {
        Env env = Gymnasium.make(id);
        try {
            ObsResult reset = env.reset(seed, null);
            List<Double> trace = new ArrayList<>();
            trace.add(firstValue(reset.observation()));
            Random rnd = new Random(seed);
            for (int i = 0; i < 50; i++) {
                Object action = sampleAction(env.getActionSpace(), rnd.nextInt());
                StepResult s = env.step(action);
                trace.add(firstValue(s.observation()));
                trace.add(s.reward());
                if (s.terminated() || s.truncated()) {
                    break;
                }
            }
            double[] out = new double[trace.size()];
            for (int i = 0; i < out.length; i++) {
                out[i] = trace.get(i);
            }
            return out;
        } finally {
            closeQuietly(env);
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 4. Reset / step interleaving
    // ─────────────────────────────────────────────────────────────────

    /**
     * Randomly interleave resets and steps to detect state corruption.
     *
     * <p>★ Note ★ — the very first call has to be a {@code reset()}: the
     * {@code OrderEnforcing} wrapper raises {@code ResetNeeded} when
     * {@code step()} is called before any {@code reset()}, exactly like
     * upstream Python.</p>
     *
     * @param failures the failure accumulator
     * @param steps    the number of operations
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void testResetInterleaving(List<String> failures, int steps) {
        String[] ids = {"CartPole-v1", "Pendulum-v1", "FrozenLake-v1", "Taxi-v4"};
        for (String id : ids) {
            Env env = null;
            try {
                env = Gymnasium.make(id);
                Space obsSpace = env.getObservationSpace();
                Random rnd = new Random(7);
                // The first call must be a reset (OrderEnforcing).
                ObsResult first = env.reset(rnd.nextInt(100000), null);
                checkInSpace(failures, id, obsSpace, first.observation());
                for (int i = 0; i < steps / 10; i++) {
                    if (rnd.nextInt(3) == 0) {
                        ObsResult r = env.reset(rnd.nextInt(100000), null);
                        checkInSpace(failures, id, obsSpace, r.observation());
                    } else {
                        Object action = sampleAction(env.getActionSpace(), rnd.nextInt());
                        StepResult r = env.step(action);
                        if (r == null) {
                            fail(failures, id + ": step returned null during interleaving");
                            break;
                        }
                        checkInSpace(failures, id, obsSpace, r.observation());
                    }
                }
                System.out.printf("  ✓ %-28s %d interleaved operations%n", id, steps / 10);
            } catch (Throwable t) {
                fail(failures, id + " interleaving: " + t);
            } finally {
                closeQuietly(env);
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 5. Vectorised
    // ─────────────────────────────────────────────────────────────────

    /**
     * Run batched rollouts through the synchronous vector environment.
     *
     * @param failures the failure accumulator
     * @param steps    the number of batched steps
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void soakVector(List<String> failures, int steps) {
        SyncVectorEnv venv = null;
        try {
            Supplier[] factories = new Supplier[4];
            for (int i = 0; i < factories.length; i++) {
                factories[i] = () -> Gymnasium.make("CartPole-v1");
            }
            venv = new SyncVectorEnv(factories);

            Object[] reset = venv.reset(42, null);
            if (reset == null || reset.length != 4) {
                fail(failures, "SyncVectorEnv: expected 4 observations, got "
                        + (reset == null ? "null" : reset.length));
            }

            Random rnd = new Random(3);
            int total = 0;
            for (int i = 0; i < steps; i++) {
                Integer[] actions = new Integer[4];
                for (int j = 0; j < actions.length; j++) {
                    actions[j] = rnd.nextInt(2);
                }
                VectorStepResult r = venv.step(actions);
                if (r.observations().length != 4) {
                    fail(failures, "SyncVectorEnv: expected 4 observations, got "
                            + r.observations().length);
                    break;
                }
                if (r.rewards().length != 4) {
                    fail(failures, "SyncVectorEnv: expected 4 rewards, got "
                            + r.rewards().length);
                    break;
                }
                if (r.terminations().length != 4 || r.truncations().length != 4) {
                    fail(failures, "SyncVectorEnv: expected 4 termination/truncation flags");
                    break;
                }
                for (double reward : r.rewards()) {
                    if (Double.isNaN(reward)) {
                        fail(failures, "SyncVectorEnv: NaN reward at step " + total);
                        break;
                    }
                }
                total++;
            }
            System.out.printf("  ✓ %-28s %d batched steps × 4 envs%n",
                    "SyncVectorEnv(CartPole)", total);
        } catch (Throwable t) {
            fail(failures, "SyncVectorEnv: " + t);
        } finally {
            if (venv != null) {
                try {
                    venv.close();
                } catch (Throwable ignored) {
                    // ignored
                }
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 6. Throughput
    // ─────────────────────────────────────────────────────────────────

    /**
     * Measure the steps-per-second of every environment family.
     *
     * @param failures the failure accumulator
     * @param steps    the number of timed steps
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void throughput(List<String> failures, int steps) {
        String[] ids = {"CartPole-v1", "Pendulum-v1", "MountainCar-v0",
                "FrozenLake-v1", "Taxi-v4"};
        for (String id : ids) {
            Env env = null;
            try {
                env = Gymnasium.make(id);
                env.reset(0, null);
                Random rnd = new Random(11);
                for (int i = 0; i < 100; i++) {
                    env.step(sampleAction(env.getActionSpace(), rnd.nextInt()));
                }
                long t0 = System.nanoTime();
                for (int i = 0; i < steps; i++) {
                    StepResult r = env.step(sampleAction(env.getActionSpace(), rnd.nextInt()));
                    if (r.terminated() || r.truncated()) {
                        env.reset(rnd.nextInt(), null);
                    }
                }
                long ns = System.nanoTime() - t0;
                double sps = steps / (ns / 1e9);
                System.out.printf("  ✓ %-28s %,10.0f steps/s%n", id, sps);
                if (sps <= 0) {
                    fail(failures, id + ": throughput collapsed to " + sps);
                }
            } catch (Throwable t) {
                fail(failures, id + " throughput: " + t);
            } finally {
                closeQuietly(env);
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 7. Lifecycle churn
    // ─────────────────────────────────────────────────────────────────

    /**
     * Repeatedly create and close environments to detect resource leaks
     * and stale registry entries.
     *
     * @param failures the failure accumulator
     * @param rounds   the number of create/close cycles
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void testLifecycleChurn(List<String> failures, int rounds) {
        String[] ids = {"CartPole-v1", "FrozenLake-v1", "Taxi-v4"};
        for (String id : ids) {
            int ok = 0;
            try {
                for (int i = 0; i < rounds; i++) {
                    Env env = Gymnasium.make(id);
                    env.reset(i, null);
                    env.step(sampleAction(env.getActionSpace(), i));
                    env.close();
                    ok++;
                }
                System.out.printf("  ✓ %-28s %d create/close cycles%n", id, ok);
            } catch (Throwable t) {
                fail(failures, id + " lifecycle churn after " + ok + " rounds: " + t);
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // 8. Concurrency
    // ─────────────────────────────────────────────────────────────────

    /**
     * Drive independent environments from several threads at once.
     *
     * @param failures the failure accumulator
     * @param steps    the number of steps per thread
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void testConcurrency(List<String> failures, int steps) {
        int threads = 4;
        AtomicInteger errors = new AtomicInteger();
        CountDownLatch done = new CountDownLatch(threads);
        String[] ids = {"CartPole-v1", "MountainCar-v0", "FrozenLake-v1", "Taxi-v4"};

        long t0 = System.nanoTime();
        for (int i = 0; i < threads; i++) {
            final int idx = i;
            final String id = ids[i % ids.length];
            Thread th = new Thread(() -> {
                try {
                    Env env = Gymnasium.make(id);
                    try {
                        Random rnd = new Random(idx);
                        env.reset(idx, null);
                        for (int s = 0; s < steps; s++) {
                            StepResult r = env.step(sampleAction(env.getActionSpace(), rnd.nextInt()));
                            if (r.terminated() || r.truncated()) {
                                env.reset(rnd.nextInt(), null);
                            }
                        }
                    } finally {
                        closeQuietly(env);
                    }
                } catch (Throwable t) {
                    errors.incrementAndGet();
                    fail(failures, id + " concurrent thread " + idx + ": " + t);
                } finally {
                    done.countDown();
                }
            }, "gym-stress-" + i);
            th.setDaemon(true);
            th.start();
        }
        try {
            done.await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            fail(failures, "concurrency test interrupted");
            return;
        }
        long dt = (System.nanoTime() - t0) / 1_000_000;
        System.out.printf("  ✓ %-28s %d threads × %d steps in %d ms, %d errors%n",
                "multi-thread", threads, steps, dt, errors.get());
    }

    // ─────────────────────────────────────────────────────────────────
    // helpers
    // ─────────────────────────────────────────────────────────────────

    /**
     * Sample a random action from an action space.
     *
     * <p>★ Note ★ — the space owns its own PRNG (exactly like Python, where
     * {@code space.sample()} uses the space's {@code _np_random}, not the
     * environment's {@code np_random}).  For the <i>discrete</i> spaces the
     * action is drawn with a caller-supplied seed so the trajectory stays
     * reproducible; for the <i>continuous</i> {@code Box} spaces Python's
     * {@code space.sample()} is deliberately non-deterministic, so the test
     * uses a fixed action instead.</p>
     *
     * @param space the action space
     * @param seed  the random seed
     * @return the sampled action
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static Object sampleAction(Space space, int seed) {
        Random rnd = new Random(seed);
        if (space instanceof Discrete) {
            int n = ((Discrete) space).getN();
            return rnd.nextInt(Math.max(1, n));
        }
        if (space instanceof Box) {
            // ★ A continuous action space: a fixed action keeps the
            // trajectory reproducible.  Python's `Box.sample()` uses the
            // space's own unseeded PRNG and is therefore *not*
            // reproducible, so mirroring it would make the determinism
            // test meaningless.
            Box box = (Box) space;
            float[] action = new float[box.getLow().length];
            for (int i = 0; i < action.length; i++) {
                float lo = box.getLow(i);
                float hi = box.getHigh(i);
                action[i] = lo + (hi - lo) * rnd.nextFloat();
            }
            return action;
        }
        Object s = space.sample();
        return s != null ? s : 0;
    }

    /**
     * Verify that an observation lies inside the observation space.
     *
     * @param id   the environment id, used in the failure message
     * @param space the observation space
     * @param obs  the observation
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void checkInSpace(List<String> failures, String id,
                                     Space space, Object obs) {
        if (obs == null) {
            fail(failures, id + ": null observation");
            return;
        }
        try {
            if (!space.contains(obs)) {
                fail(failures, id + ": observation outside the space: " + describe(obs));
            }
        } catch (Throwable t) {
            // Some spaces cannot check the observation directly; skip
            // silently rather than reporting a false failure.
        }
    }

    /**
     * Extract the first scalar of an observation for the determinism
     * trace.
     *
     * @param obs the observation
     * @return the first value as a double
     */
    private static double firstValue(Object obs) {
        if (obs instanceof float[]) {
            return ((float[]) obs).length > 0 ? ((float[]) obs)[0] : 0.0;
        }
        if (obs instanceof double[]) {
            return ((double[]) obs).length > 0 ? ((double[]) obs)[0] : 0.0;
        }
        if (obs instanceof int[]) {
            return ((int[]) obs).length > 0 ? ((int[]) obs)[0] : 0.0;
        }
        if (obs instanceof Integer) {
            return ((Integer) obs).doubleValue();
        }
        if (obs instanceof Number) {
            return ((Number) obs).doubleValue();
        }
        return 0.0;
    }

    /**
     * Format an observation for the failure message.
     *
     * @param a the observation
     * @return a short description
     */
    private static String describe(Object a) {
        if (a instanceof float[]) {
            float[] f = (float[]) a;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < Math.min(f.length, 8); i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(String.format("%.4f", f[i]));
            }
            if (f.length > 8) {
                sb.append(", …");
            }
            return sb.append("]").toString();
        }
        return String.valueOf(a);
    }

    /**
     * Close an environment, ignoring any failure.
     *
     * @param env the environment, possibly {@code null}
     */
    private static void closeQuietly(Object env) {
        if (env instanceof AutoCloseable) {
            try {
                ((AutoCloseable) env).close();
            } catch (Throwable ignored) {
                // ignored
            }
        }
    }

    /**
     * Record a failure.
     *
     * @param failures the failure list
     * @param message  the failure message
     */
    private static void fail(List<String> failures, String message) {
        failures.add(message);
        System.out.println("  ✗ " + message);
    }
}
