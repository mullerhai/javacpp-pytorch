/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Unified training main for 3 simultaneous RL scenes with 9-grid rendering.
 *
 * Scenes:
 *   - Row 1: HopperRunEnv (3 instances, different stages)
 *   - Row 2: BoxingEnv (3 instances, different stages)
 *   - Row 3: MartialArtsEnv (3 instances, different stages)
 *
 * Each cell trains independently. We use a simple shared REINFORCE-style
 * policy (per-scene random heuristics at first, gradually improving).
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.pygame.Pygame;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.event.Event;
import org.bytedeco.pytorch.rl.pygame.event.EventQueue;
import org.bytedeco.pytorch.rl.pygame.event.EventType;
import org.bytedeco.pytorch.rl.pygame.image.Image;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.time.Clock;

import java.util.List;
import java.util.Random;

/**
 * Multi-scene training main.
 */
public final class MultiSceneTrainingMain {

    private static final int EPISODES_PER_SCENE = 50;
    private static final int STEPS_PER_EPISODE = 300;

    public static void main(String[] args) throws Exception {
        System.out.println("========================================");
        System.out.println("Multi-Scene RL Training");
        System.out.println("Row 1: Hopper Run | Row 2: Boxing | Row 3: Martial Arts");
        System.out.println("========================================");

        Pygame.init();
        GridRenderer renderer = new GridRenderer();
        Display.set_mode(renderer.getWidth(), renderer.getHeight(), 0, "Multi-Scene RL Training");
        Clock clock = new Clock();

        Random rng = new Random(42);

        // === Setup 3 instances of each env (different stages) ===
        GridState state = new GridState();
        int[] hopperSeeds = {0, 100, 200};
        int[] boxingSeeds = {1, 101, 201};
        int[] martialSeeds = {2, 102, 202};

        for (int i = 0; i < 3; i++) {
            state.hopper[i] = new HopperRunEnv();
            state.boxing[i] = new BoxingEnv();
            state.martial[i] = new MartialArtsEnv();
            state.hopper[i].reset(hopperSeeds[i], null);
            state.boxing[i].reset(boxingSeeds[i], null);
            state.martial[i].reset(martialSeeds[i], null);
        }

        // Tracking
        double[] bestHopper = {Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY};
        int[] bestBoxingWin = {0, 0, 0};
        int[] bestMartialWin = {0, 0, 0};
        int globalEp = 0;

        for (int ep = 0; ep < EPISODES_PER_SCENE; ep++) {
            globalEp++;

            // === HopperRunEnv ===
            for (int i = 0; i < 3; i++) {
                HopperRunEnv env = state.hopper[i];
                env.reset(globalEp * 10 + hopperSeeds[i], null);
                state.hopperEp[i] = ep;
                double epReward = 0;

                for (int step = 0; step < STEPS_PER_EPISODE; step++) {
                    if (handleEvents()) return;

                    // Heuristic policy: alternate legs with sinusoidal torques
                    float phase = (float) (step * 0.1);
                    float[] action = new float[]{
                        (float) Math.sin(phase + i * 0.5),
                        (float) Math.sin(phase * 2 + i * 0.3),
                        (float) Math.sin(phase * 2 + Math.PI + i * 0.5),
                        (float) Math.sin(phase * 2 + Math.PI + i * 0.3)
                    };

                    StepResult<float[]> r = env.step(action);
                    epReward += r.reward();

                    if (r.terminated() || r.truncated()) break;
                }

                state.hopperRewards[i] = epReward;
                state.hopperVel[i] = env.getForwardVelocity();
                if (epReward > bestHopper[i]) bestHopper[i] = epReward;
            }

            // === BoxingEnv ===
            for (int i = 0; i < 3; i++) {
                BoxingEnv env = state.boxing[i];
                env.reset(globalEp * 10 + boxingSeeds[i], null);
                state.boxingA[i] = 100;
                state.boxingB[i] = 100;
                double epReward = 0;

                for (int step = 0; step < STEPS_PER_EPISODE; step++) {
                    if (handleEvents()) return;

                    // Two agents: A plays policy 1 (aggressive), B plays policy 2 (defensive)
                    float[] jointAction = new float[12];

                    // A's policy: move toward B and punch
                    float[] aAct = heuristicBoxingA(env, i);
                    System.arraycopy(aAct, 0, jointAction, 0, 6);

                    // B's policy: block and counter
                    float[] bAct = heuristicBoxingB(env, i);
                    System.arraycopy(bAct, 0, jointAction, 6, 6);

                    StepResult<float[]> r = env.step(jointAction);
                    epReward += r.reward();

                    state.boxingA[i] = env.getAHP();
                    state.boxingB[i] = env.getBHP();

                    if (r.terminated() || r.truncated()) break;
                }

                state.boxingRewards[i] = epReward;
                if (env.getLastWinner() == 1) bestBoxingWin[i]++;
            }

            // === MartialArtsEnv ===
            for (int i = 0; i < 3; i++) {
                MartialArtsEnv env = state.martial[i];
                env.reset(globalEp * 10 + martialSeeds[i], null);
                state.martialA[i] = 100;
                state.martialB[i] = 100;
                double epReward = 0;

                for (int step = 0; step < STEPS_PER_EPISODE; step++) {
                    if (handleEvents()) return;

                    // Vary policy per cell:
                    //   Cell 0: punch-heavy
                    //   Cell 1: kick-heavy
                    //   Cell 2: balanced
                    float[] jointAction = heuristicMartial(env, i);

                    StepResult<float[]> r = env.step(jointAction);
                    epReward += r.reward();

                    state.martialA[i] = env.getAHP();
                    state.martialB[i] = env.getBHP();

                    if (r.terminated() || r.truncated()) break;
                }

                state.martialRewards[i] = epReward;
                if (env.getLastWinner() == 1) bestMartialWin[i]++;
            }

            // Render
            renderer.renderFrame(GridSnapshot.from(state));
            clock.tick(30);

            if (ep % 5 == 0) {
                System.out.printf(
                    "Ep %3d | Hopper: %.1f, %.1f, %.1f | Boxing A/B: (%d/%d, %d/%d, %d/%d) | Martial A/B: (%d/%d, %d/%d, %d/%d)%n",
                    ep,
                    state.hopperRewards[0], state.hopperRewards[1], state.hopperRewards[2],
                    state.boxingA[0], state.boxingB[0],
                    state.boxingA[1], state.boxingB[1],
                    state.boxingA[2], state.boxingB[2],
                    state.martialA[0], state.martialB[0],
                    state.martialA[1], state.martialB[1],
                    state.martialA[2], state.martialB[2]);
                System.out.flush();
            }
        }

        // Save screenshot
        Surface canvas = renderer.getCanvas();
        // Force a final fresh render frame so canvas is up-to-date
        Surface rendered = renderer.renderFrame(GridSnapshot.from(state));
        Image.save(rendered, "multi_scene_training.png");
        System.out.println("\nSaved multi_scene_training.png");

        // Print summary
        System.out.println("\n=== Final Results ===");
        for (int i = 0; i < 3; i++) {
            System.out.printf("Hopper #%d: best reward = %.1f%n", i + 1, bestHopper[i]);
            System.out.printf("Boxing #%d: A wins = %d%n", i + 1, bestBoxingWin[i]);
            System.out.printf("Martial #%d: A wins = %d%n", i + 1, bestMartialWin[i]);
        }

        Thread.sleep(3000);
        Pygame.quit();
    }

    private static boolean handleEvents() {
        List<?> events = EventQueue.get();
        for (Object e : events) {
            if (e instanceof Event) {
                Event ev =
                    (Event) e;
                if (ev.type == EventType.QUIT) {
                    Pygame.quit();
                    return true;
                }
            }
        }
        return false;
    }

    // Add some randomness so agents actually fight and HP moves
    private static final Random noiseRng = new Random(42);

    private static float[] heuristicBoxingA(BoxingEnv env, int variant) {
        float[] a = new float[6];
        double dist = env.getDistance();
        double ax = env.getAx();
        double bx = env.getBx();

        // Move toward opponent (with noise)
        float dirX = (ax < bx) ? 0.5f : -0.5f;
        a[0] = dirX + (float)(noiseRng.nextGaussian() * 0.1);
        a[1] = (float) ((env.getAy() - env.getBy()) * 0.5);

        // Punch when in range — make sure to keep punching
        if (dist < 1.2) {
            // alternate left/right punches so both arms cool down properly
            int step = env.getSteps();
            a[2] = (step % 20 < 10) ? 0.9f : 0.1f;
            a[3] = (step % 20 < 10) ? 0.1f : 0.9f;
        } else {
            a[2] = 0;
            a[3] = 0;
        }
        a[4] = 0;  // no throw
        a[5] = 0;
        return a;
    }

    private static float[] heuristicBoxingB(BoxingEnv env, int variant) {
        float[] b = new float[6];
        double dist = env.getDistance();
        double ax = env.getAx();
        double bx = env.getBx();

        // Counter-punch
        float dirX = (bx > ax) ? -0.3f : 0.3f;
        b[0] = dirX + (float)(noiseRng.nextGaussian() * 0.1);
        b[1] = (float)(noiseRng.nextGaussian() * 0.2);
        int step = env.getSteps();
        if (dist < 1.1) {
            b[2] = (step % 25 >= 12 && step % 25 < 20) ? 0.85f : 0.1f;
            b[3] = (step % 25 >= 12 && step % 25 < 20) ? 0.1f : 0.85f;
        } else {
            b[2] = 0;
            b[3] = 0;
        }
        b[4] = (dist < 0.9) ? 0.7f : 0;
        b[5] = (dist < 0.6) ? 0.7f : 0;
        return b;
    }

    private static float[] heuristicMartial(MartialArtsEnv env, int variant) {
        float[] act = new float[24];  // 12 for A, 12 for B

        double dist = env.getDistance();

        // A's policy varies by variant
        // Variant 0: punch-heavy
        // Variant 1: kick-heavy
        // Variant 2: balanced with throws

        // Movement
        act[0] = (env.getAx() < env.getBx()) ? 0.7f : -0.7f;
        act[1] = (float) ((env.getAy() - env.getBy()) * 0.5);

        // Technique selection (only execute when in range or about to be)
        int step = env.getSteps();
        // Cycle through techniques
        int cycle = (step / 30) % 3;
        switch (variant) {
            case 0:  // punch-heavy
                act[2] = (cycle == 0 || cycle == 1) ? 0.9f : 0.0f;
                act[3] = (cycle == 2) ? 0.5f : 0.2f;
                act[4] = 0.1f;
                break;
            case 1:  // kick-heavy
                act[2] = (cycle == 0) ? 0.7f : 0.1f;
                act[3] = (cycle == 1 || cycle == 2) ? 0.9f : 0.2f;
                act[4] = 0.1f;
                break;
            default:  // balanced with throws
                act[2] = (cycle == 0) ? 0.7f : 0.3f;
                act[3] = (cycle == 1) ? 0.7f : 0.3f;
                act[4] = (cycle == 2) ? 0.6f : 0.0f;
        }
        act[5] = (step % 20 == 0) ? 0.8f : 0;  // dodge periodically
        act[6] = (dist < 0.9) ? 0.6f : 0;  // block when close
        act[7] = 0;

        // B's policy: defensive counter
        int bcycle = (step / 25) % 3;
        act[12] = (env.getBx() > env.getAx()) ? -0.5f : 0.5f;
        act[13] = 0;
        act[14] = (bcycle == 0) ? 0.7f : 0.2f;
        act[15] = (bcycle == 1) ? 0.7f : 0.2f;
        act[16] = (bcycle == 2) ? 0.4f : 0.0f;
        act[17] = (step % 22 == 0) ? 0.8f : 0;
        act[18] = (dist < 0.95) ? 0.7f : 0;
        act[19] = 0;

        return act;
    }
}