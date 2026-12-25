/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Quick visual demo of the robot arm environment.
 *
 * Runs the arm in pygame with random actions for a few episodes
 * and writes a screenshot to robot_arm_demo.png at the end.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.pygame.Pygame;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.event.Event;
import org.bytedeco.pytorch.rl.pygame.event.EventQueue;
import org.bytedeco.pytorch.rl.pygame.event.EventType;
import org.bytedeco.pytorch.rl.pygame.image.Image;
import org.bytedeco.pytorch.rl.pygame.time.Clock;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

import java.io.IOException;
import java.util.List;
import java.util.Random;

public final class RobotArmVisualDemo {

    public static void main(String[] args) throws InterruptedException, IOException {
        Pygame.init();
        Surface screen = Display.set_mode(900, 650, 0, "Robot Arm Demo");

        RobotArmEnv env = new RobotArmEnv();
        RobotArmRenderer renderer = new RobotArmRenderer(900, 650);

        Clock clock = new Clock();
        Random rng = new Random(7);

        int ep = 0;
        env.reset(0, null);
        int step = 0;

        // Run 200 steps with random actions
        while (step < 200) {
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
            // Random policy: bias toward target
            float tx = (float) env.getTx();
            float ty = (float) env.getTy();
            double[] ee = env.forwardKinematics(env.getQ1(), env.getQ2());

            // Proportional control: torque toward target
            float dx = tx - (float) ee[0];
            float dy = ty - (float) ee[1];

            float[] action = new float[]{
                (float) Math.max(-1, Math.min(1, dx * 2.0f + (rng.nextFloat() - 0.5f) * 0.5f)),
                (float) Math.max(-1, Math.min(1, dy * 2.0f + (rng.nextFloat() - 0.5f) * 0.5f))
            };

            StepResult<float[]> r = env.step(action);
            renderer.render(env);
            clock.tick(60);
            step++;

            if (step % 50 == 0) {
                System.out.printf("step %d | EE=(%.2f, %.2f) | target=(%.2f, %.2f) | reward=%.3f%n",
                    step, ee[0], ee[1], tx, ty, r.reward());
            }
        }

        // Save screenshot
        Surface surf = renderer.getSurface();
        Image.save(surf, "robot_arm_demo.png");
        System.out.println("Saved screenshot to robot_arm_demo.png");

        // Show end state
        Thread.sleep(2000);
        Pygame.quit();
    }
}