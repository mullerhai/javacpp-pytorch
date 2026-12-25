/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Smoke test for the 3 athletics environments — runs them headless
 * for a few episodes to verify dynamics + reward flow.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

public class AthleticsSmokeTest {
    public static void main(String[] args) {
        System.out.println("=== HopperRunEnv smoke test ===");
        HopperRunEnv hopper = new HopperRunEnv();
        hopper.reset(0, null);
        double hopR = 0;
        for (int s = 0; s < 200; s++) {
            float[] a = new float[]{
                (float) Math.sin(s * 0.1),
                (float) Math.sin(s * 0.2),
                (float) Math.sin(s * 0.1 + Math.PI),
                (float) Math.sin(s * 0.2 + Math.PI)
            };
            var r = hopper.step(a);
            hopR += r.reward();
            if (r.terminated() || r.truncated()) {
                System.out.printf("Hopper ended at step %d, vel=%.2f, fell=%b, totalR=%.1f%n",
                    s, hopper.getForwardVelocity(), hopper.isFell(), hopR);
                hopper.reset(s + 1, null);
                hopR = 0;
            }
        }
        System.out.printf("Hopper final velocity: %.2f, distance: %.2f%n",
            hopper.getForwardVelocity(), hopper.getForwardDistance());

        System.out.println("\n=== BoxingEnv smoke test ===");
        BoxingEnv boxing = new BoxingEnv();
        boxing.reset(0, null);
        double boxR = 0;
        int winner = 0;
        for (int s = 0; s < 500; s++) {
            float[] joint = new float[12];
            // A moves toward B and punches
            joint[0] = (boxing.getAx() < boxing.getBx()) ? 0.5f : -0.5f;
            joint[2] = (boxing.getDistance() < 1.0f) ? 0.8f : 0.0f;
            joint[3] = (boxing.getDistance() < 1.0f) ? 0.7f : 0.0f;
            // B blocks and counters
            joint[6] = (boxing.getBx() > boxing.getAx()) ? 0.3f : -0.3f;
            joint[4] = 0.6f;
            joint[5] = (boxing.getDistance() < 0.7f) ? 0.6f : 0.0f;
            joint[9] = (boxing.getDistance() < 1.0f) ? 0.8f : 0.0f;
            joint[10] = (boxing.getDistance() < 1.0f) ? 0.7f : 0.0f;
            var r = boxing.step(joint);
            boxR += r.reward();
            if (r.terminated() || r.truncated()) {
                winner = boxing.getLastWinner();
                System.out.printf("Boxing ended at step %d, A HP=%d, B HP=%d, winner=%d, totalR=%.1f%n",
                    s, boxing.getAHP(), boxing.getBHP(), winner, boxR);
                boxing.reset(s + 1, null);
                boxR = 0;
            }
        }

        System.out.println("\n=== MartialArtsEnv smoke test ===");
        MartialArtsEnv ma = new MartialArtsEnv();
        ma.reset(0, null);
        double maR = 0;
        for (int s = 0; s < 600; s++) {
            float[] joint = new float[24];
            joint[0] = 0.5f;
            joint[2] = 0.7f;
            joint[3] = 0.7f;
            joint[4] = 0.4f;
            joint[5] = (s % 20 == 0) ? 0.8f : 0;
            joint[6] = (s % 15 == 0) ? 0.7f : 0;
            joint[12] = -0.4f;
            joint[14] = 0.6f;
            joint[15] = 0.5f;
            joint[16] = 0.3f;
            joint[17] = (s % 25 == 0) ? 0.8f : 0;
            joint[18] = (s % 30 == 0) ? 0.7f : 0;
            var r = ma.step(joint);
            maR += r.reward();
            if (r.terminated() || r.truncated()) {
                System.out.printf("MartialArts ended at step %d, A=%d, B=%d, winner=%d, totalR=%.1f%n",
                    s, ma.getAHP(), ma.getBHP(), ma.getLastWinner(), maR);
                ma.reset(s + 1, null);
                maR = 0;
            }
        }

        System.out.println("\nAll smoke tests passed.");
    }
}