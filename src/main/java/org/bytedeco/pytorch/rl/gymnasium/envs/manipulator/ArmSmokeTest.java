/*
 * Quick smoke test for both RobotArmEnv and Bullet3RobotArmEnv.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

public final class ArmSmokeTest {
    public static void main(String[] args) {
        System.out.println("=== RobotArmEnv smoke ===");
        RobotArmEnv env1 = new RobotArmEnv();
        ObsResult<float[]> init1 = env1.reset(42, null);
        float[] obs1 = init1.observation();
        System.out.println("Initial obs shape: " + obs1.length);
        double totalR = 0;
        for (int i = 0; i < 50; i++) {
            float[] action = new float[]{(float) Math.sin(i * 0.1), (float) Math.cos(i * 0.1)};
            StepResult<float[]> r = env1.step(action);
            totalR += r.reward();
        }
        System.out.println("Total reward (50 steps): " + totalR);
        System.out.println("End-effector at: " + java.util.Arrays.toString(env1.forwardKinematics(env1.getQ1(), env1.getQ2())));

        System.out.println("\n=== Bullet3RobotArmEnv smoke ===");
        Bullet3RobotArmEnv env2 = new Bullet3RobotArmEnv();
        env2.reset(42, null);
        totalR = 0;
        for (int i = 0; i < 100; i++) {
            float[] action = new float[]{(float) Math.sin(i * 0.1), (float) Math.cos(i * 0.1)};
            StepResult<float[]> r = env2.step(action);
            totalR += r.reward();
        }
        System.out.println("Total reward (100 steps): " + totalR);
        double[] ee = env2.getEndEffectorPosition();
        System.out.println("Bullet3 end-effector: (" + ee[0] + ", " + ee[1] + ")");
    }
}
