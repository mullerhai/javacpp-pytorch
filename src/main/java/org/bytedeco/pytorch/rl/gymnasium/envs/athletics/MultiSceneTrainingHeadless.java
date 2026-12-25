/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Headless multi-scene RL training that runs all 9 environments concurrently
 * without requiring a display (X11/pygame). Useful for CI, SSH sessions,
 * and automated benchmarks.
 *
 * Same logic as MultiSceneTrainingMain but produces only stdout output
 * and no pygame window.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

import java.util.Random;

/**
 * Headless variant of {@link MultiSceneTrainingMain} — runs the 3x3 RL grid
 * without graphics. Useful for environments without an X server.
 */
public final class MultiSceneTrainingHeadless {

    private static final int EPISODES_PER_SCENE = 30;
    private static final int STEPS_PER_EPISODE = 300;

    public static void main(String[] args) {
        System.out.println("========================================");
        System.out.println("Multi-Scene RL Training (Headless)");
        System.out.println("Row 1: Hopper | Row 2: Boxing | Row 3: MartialArts");
        System.out.println("========================================");

        Random rng = new Random(42);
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

        double[] bestHopper = {Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY};
        int[] bestBoxingWin = {0, 0, 0};
        int[] bestMartialWin = {0, 0, 0};
        int globalEp = 0;
        long t0 = System.currentTimeMillis();

        for (int ep = 0; ep < EPISODES_PER_SCENE; ep++) {
            globalEp++;

            // Hopper
            for (int i = 0; i < 3; i++) {
                HopperRunEnv env = state.hopper[i];
                env.reset(globalEp * 10 + hopperSeeds[i], null);
                state.hopperEp[i] = ep;
                double epReward = 0;

                for (int step = 0; step < STEPS_PER_EPISODE; step++) {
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

            // Boxing
            for (int i = 0; i < 3; i++) {
                BoxingEnv env = state.boxing[i];
                env.reset(globalEp * 10 + boxingSeeds[i], null);
                state.boxingA[i] = 100;
                state.boxingB[i] = 100;
                double epReward = 0;

                for (int step = 0; step < STEPS_PER_EPISODE; step++) {
                    float[] jointAction = new float[12];
                    float[] aAct = heuristicBoxingA(env, i);
                    System.arraycopy(aAct, 0, jointAction, 0, 6);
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

            // MartialArts
            for (int i = 0; i < 3; i++) {
                MartialArtsEnv env = state.martial[i];
                env.reset(globalEp * 10 + martialSeeds[i], null);
                state.martialA[i] = 100;
                state.martialB[i] = 100;
                double epReward = 0;

                for (int step = 0; step < STEPS_PER_EPISODE; step++) {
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

            if (ep % 5 == 0) {
                System.out.printf(
                    "Ep %3d | Hopper R: %.1f, %.1f, %.1f | Boxing A/B: (%d/%d, %d/%d, %d/%d) | Martial A/B: (%d/%d, %d/%d, %d/%d)%n",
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

        long elapsed = System.currentTimeMillis() - t0;

        System.out.println("\n=== Final Results ===");
        for (int i = 0; i < 3; i++) {
            System.out.printf("Hopper  #%d: best reward = %.1f%n", i + 1, bestHopper[i]);
            System.out.printf("Boxing  #%d: A wins      = %d%n", i + 1, bestBoxingWin[i]);
            System.out.printf("Martial #%d: A wins      = %d%n", i + 1, bestMartialWin[i]);
        }
        System.out.printf("%nTraining completed in %d ms (headless, no rendering)%n", elapsed);

        // Write a textual summary that replaces the visual screenshot in headless runs.
        try (java.io.PrintWriter pw = new java.io.PrintWriter("multi_scene_training_headless.txt")) {
            pw.println("Multi-Scene RL Training (Headless Run)");
            pw.println("Episodes per scene: " + EPISODES_PER_SCENE);
            pw.println("Steps per episode : " + STEPS_PER_EPISODE);
            pw.println("Elapsed (ms)      : " + elapsed);
            pw.println();
            for (int i = 0; i < 3; i++) {
                pw.printf("Hopper  #%d: best reward = %.1f%n", i + 1, bestHopper[i]);
                pw.printf("Boxing  #%d: A wins      = %d%n", i + 1, bestBoxingWin[i]);
                pw.printf("Martial #%d: A wins      = %d%n", i + 1, bestMartialWin[i]);
            }
        } catch (java.io.IOException e) {
            System.err.println("Failed to write summary: " + e.getMessage());
        }
        System.out.println("Saved multi_scene_training_headless.txt");
    }

    private static float[] heuristicBoxingA(BoxingEnv env, int i) {
        // Aggressive: move toward B and punch
        float[] a = new float[6];
        float dx = (float)(env.getBx() - env.getAx());
        a[0] = clamp(dx * 0.5f);    // move_x
        a[1] = 0;                   // move_y
        a[2] = 0.7f;                // punch_L
        a[3] = 0.7f;                // punch_R
        a[4] = 0;                   // block_high
        a[5] = 0;                   // block_low
        return a;
    }

    private static float[] heuristicBoxingB(BoxingEnv env, int i) {
        // Defensive: block and counter occasionally
        float[] b = new float[6];
        float dx = (float)(env.getAx() - env.getBx());
        b[0] = clamp(dx * 0.3f);
        b[1] = 0;
        b[2] = 0.3f * (i == 0 ? -1 : 1);
        b[3] = 0.3f * (i == 0 ? -1 : 1);
        b[4] = 0.5f;
        b[5] = 0.3f;
        return b;
    }

    private static float[] heuristicMartial(MartialArtsEnv env, int i) {
        float[] ja = new float[24];
        Random rng = new Random(env.getSteps() + i * 31);
        // 12 actions per agent — [moveX, moveY, P, K, T, dodge, block, stance, ?, ?, ?, ?]
        for (int agent = 0; agent < 2; agent++) {
            int off = agent * 12;
            // Default stance
            ja[off + 0] = (agent == 0 ? 0.2f : -0.2f);
            ja[off + 1] = 0;
            if (i == 0) { // punch-heavy
                ja[off + 2] = 0.6f;
                ja[off + 3] = 0.1f;
            } else if (i == 1) { // kick-heavy
                ja[off + 2] = 0.1f;
                ja[off + 3] = 0.6f;
            } else { // balanced
                ja[off + 2] = 0.4f;
                ja[off + 3] = 0.4f;
            }
            ja[off + 4] = 0.05f * (rng.nextFloat() - 0.5f);
            ja[off + 5] = (rng.nextFloat() > 0.7f) ? 0.5f : 0f;
            ja[off + 6] = (agent == 0) ? 0.2f : 0.3f;
        }
        return ja;
    }

    private static float clamp(float v) { return Math.max(-1f, Math.min(1f, v)); }
}
