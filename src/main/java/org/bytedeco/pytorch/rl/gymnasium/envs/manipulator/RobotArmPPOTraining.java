/*
 * Copyright (C) 2024 torchMuller Project
 *
 * End-to-end RL demo: train a 2-DOF robot arm with REINFORCE + pygame render.
 *
 * Integrates:
 *   - RobotArmEnv          (gymnasium Env<float[], float[]>)
 *   - ReinforceAgent       (pure-Java policy gradient)
 *   - RobotArmRenderer     (pygame 2D arm visualization)
 *
 * Each episode: collect rollouts -> GAE -> policy + value update -> repeat.
 * Every few episodes: render the arm in a pygame window.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.pygame.Pygame;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.event.Event;
import org.bytedeco.pytorch.rl.pygame.event.EventQueue;
import org.bytedeco.pytorch.rl.pygame.time.Clock;
import org.bytedeco.pytorch.rl.pygame.event.EventType;

import java.util.List;
import java.util.Random;

/**
 * End-to-end RL demo: REINFORCE training + pygame render.
 */
public final class RobotArmPPOTraining {

    private static final int OBS_DIM   = 10;
    private static final int ACT_DIM   = 2;
    private static final int HIDDEN    = 32;
    private static final int MAX_STEPS = 500;
    private static final int RENDER_FREQ = 3;
    private static final int TRAIN_EPISODES = 5;
    private static final int TOTAL_EPISODES = 500;

    public static void main(String[] args) throws InterruptedException {
        System.out.println("========================================");
        System.out.println("Robot Arm REINFORCE Training + Pygame Render");
        System.out.println("========================================");

        // Init pygame
        Pygame.init();
        Display.set_mode(900, 650, 0, "Robot Arm RL Training");
        Clock clock = new Clock();

        RobotArmEnv env = new RobotArmEnv();
        ReinforceAgent agent = new ReinforceAgent(OBS_DIM, ACT_DIM, HIDDEN, System.nanoTime());
        RobotArmRenderer renderer = new RobotArmRenderer(900, 650);

        Random rng = new Random(42);
        double[] recentRewards = new double[10];
        int rIdx = 0;
        double avgLoss = 0;

        for (int ep = 0; ep < TOTAL_EPISODES; ep++) {
            env.reset(ep, null);
            double episodeReward = 0;
            int steps = 0;

            while (steps < MAX_STEPS) {
                // Event handling
                List<?> events = EventQueue.get();
                for (Object e : events) {
                    if (e instanceof Event) {
                        Event ev =
                            (Event) e;
                        if (ev.type == EventType.QUIT) {
                            Pygame.quit();
                            System.out.println("Exiting.");
                            return;
                        }
                    }
                }

                // Get observation
                float[] fObs = env.getLastObservation();
                double[] obs = new double[OBS_DIM];
                for (int i = 0; i < OBS_DIM; i++) {
                    double v = fObs[i];
                    obs[i] = (Double.isNaN(v) || Double.isInfinite(v)) ? 0 : v;
                }

                // Select action
                double[] action = agent.selectAction(obs);
                float[] fAction = new float[ACT_DIM];
                for (int i = 0; i < ACT_DIM; i++) fAction[i] = (float) action[i];

                // Step
                StepResult<float[]> result = env.step(fAction);
                double reward = result.reward();
                if (Double.isNaN(reward) || Double.isInfinite(reward)) reward = -10;

                double val = agent.valueFunction(obs);
                if (Double.isNaN(val) || Double.isInfinite(val)) val = 0;
                agent.store(obs, action, reward, val);

                episodeReward += reward;
                steps++;

                // Render every RENDER_FREQ episodes
                if (ep % RENDER_FREQ == 0) {
                    renderer.render(env);
                    clock.tick(60);
                }
            }

            // Track reward
            recentRewards[rIdx++ % 10] = episodeReward;
            double avg = 0;
            for (double r : recentRewards) avg += r;
            avg /= 10;

            // Update every TRAIN_EPISODES
            if (ep > 0 && ep % TRAIN_EPISODES == 0) {
                double loss = agent.update();
                if (!Double.isNaN(loss) && !Double.isInfinite(loss)) avgLoss = loss;
            }

            if (ep % 1 == 0) {
                System.out.printf(
                    "Ep %4d | Reward: %9.2f | Avg10: %9.2f | Loss: %.4f%n",
                    ep, episodeReward, avg, avgLoss);
                System.out.flush();
            }

            // Safety break
            if (Double.isNaN(avg) || Double.isInfinite(avg)) {
                System.err.println("NaN in avg. Resetting agent...");
                agent = new ReinforceAgent(OBS_DIM, ACT_DIM, HIDDEN, System.nanoTime());
                rIdx = 0;
            }
        }

        System.out.println("\nTraining complete! Running final evaluation...");
        runEval(env, agent);

        Pygame.quit();
    }

    private static void runEval(RobotArmEnv env, ReinforceAgent agent)
            throws InterruptedException {
        Pygame.init();
        Display.set_mode(900, 650, 0, "Robot Arm RL - Eval");
        RobotArmRenderer renderer = new RobotArmRenderer(900, 650);
        Clock clock = new Clock();

        for (int ep = 0; ep < 5; ep++) {
            env.reset(42 + ep, null);
            double total = 0;
            for (int s = 0; s < MAX_STEPS; s++) {
                List<?> events = EventQueue.get();
                for (Object e : events) {
                    if (e instanceof Event) {
                        Event ev =
                            (Event) e;
                        if (ev.type == EventType.QUIT) {
                            Pygame.quit();
                            return;
                        }
                    }
                }
                float[] fObs = env.getLastObservation();
                double[] obs = new double[OBS_DIM];
                for (int i = 0; i < OBS_DIM; i++) obs[i] = fObs[i];
                double[] action = agent.selectAction(obs);
                float[] fAction = new float[ACT_DIM];
                for (int i = 0; i < ACT_DIM; i++) fAction[i] = (float) action[i];
                StepResult<float[]> r = env.step(fAction);
                total += r.reward();
                renderer.render(env);
                clock.tick(30);
            }
            System.out.printf("Eval ep %d: total reward = %.2f%n", ep, total);
        }
    }
}
