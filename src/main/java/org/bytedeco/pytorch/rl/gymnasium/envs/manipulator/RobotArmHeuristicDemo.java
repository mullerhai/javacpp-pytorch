/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Improved robot arm visual demo with PD controller.
 * Uses Jacobian-based pseudo-inverse control to drive the end-effector
 * toward the target. This produces visually pleasing motion.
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

public final class RobotArmHeuristicDemo {

    public static void main(String[] args) throws InterruptedException, IOException {
        Pygame.init();
        Surface screen = Display.set_mode(900, 650, 0, "Robot Arm Demo");

        RobotArmEnv env = new RobotArmEnv();
        RobotArmRenderer renderer = new RobotArmRenderer(900, 650);

        Clock clock = new Clock();
        Random rng = new Random(7);

        env.reset(0, null);
        int step = 0;
        int maxSteps = 500;

        while (step < maxSteps) {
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
            float tx = (float) env.getTx();
            float ty = (float) env.getTy();
            double[] ee = env.forwardKinematics(env.getQ1(), env.getQ2());
            double[] jac = env.jacobian(env.getQ1(), env.getQ2());

            // Jacobian: jac[0]=dx/dq1, jac[1]=dx/dq2, jac[2]=dy/dq1, jac[3]=dy/dq2
            // Compute pseudo-inverse: J^T / (J * J^T) gives least-norm velocity
            float dx = tx - (float) ee[0];
            float dy = ty - (float) ee[1];

            // Small random perturbation for visual richness
            double noise = (rng.nextFloat() - 0.5) * 0.05;

            // Compute Jacobian pseudo-inverse for 2-D
            double j11 = jac[0], j12 = jac[1], j21 = jac[2], j22 = jac[3];
            // J * J^T  = [[j11^2 + j12^2, j11*j21 + j12*j22], [...]]
            double a = j11 * j11 + j12 * j12;
            double b = j11 * j21 + j12 * j22;
            double c = b;
            double d = j21 * j21 + j22 * j22;
            double det = a * d - b * c;
            if (Math.abs(det) < 1e-6) det = 1e-6;

            // Inverse of (J * J^T)
            double invA = d / det;
            double invB = -b / det;
            double invC = -c / det;
            double invD = a / det;

            // J^T * inv(...) * (dx, dy)
            double px = j11 * (invA * dx + invB * dy) + j21 * (invC * dx + invD * dy);
            double py = j12 * (invA * dx + invB * dy) + j22 * (invC * dx + invD * dy);

            // Convert velocity to torque (scaled)
            float[] action = new float[]{
                (float) Math.max(-1, Math.min(1, px * 3.0 + noise)),
                (float) Math.max(-1, Math.min(1, py * 3.0 + noise))
            };

            StepResult<float[]> r = env.step(action);
            renderer.render(env);
            clock.tick(60);
            step++;

            if (step % 100 == 0) {
                System.out.printf("step %d | EE=(%.2f, %.2f) | target=(%.2f, %.2f) | reward=%.3f%n",
                    step, ee[0], ee[1], tx, ty, r.reward());
            }

            // Reset target periodically
            if (step % 150 == 0 && step < maxSteps) {
                env.reset(step, null);
            }
        }

        Surface surf = renderer.getSurface();
        Image.save(surf, "robot_arm_heuristic.png");
        System.out.println("Saved screenshot to robot_arm_heuristic.png");

        Thread.sleep(2000);
        Pygame.quit();
    }
}