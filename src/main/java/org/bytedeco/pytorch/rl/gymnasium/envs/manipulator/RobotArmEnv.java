/*
 * Copyright (C) 2024 torchMuller Project
 *
 * 2-DOF Planar Robot Arm Environment.
 *
 * A planar two-link robotic arm. The agent controls joint torques to
 * move the end-effector toward a random target position.
 *
 * State (obs): [cos(q1), sin(q1), cos(q2), sin(q2), dq1, dq2, ex, ey, evx, evy]
 *   - q1, q2: joint angles
 *   - dq1, dq2: joint angular velocities
 *   - ex, ey: target position in end-effector frame
 *   - evx, evy: target velocity in end-effector frame
 *
 * Action: [tau1, tau2] — joint torques
 *
 * Reward: reaching reward - energy penalty - time penalty
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import java.util.Map;
import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * 2-DOF planar robot arm environment.
 *
 * <h2>Observation Space</h2>
 * Box(10,)
 * <ul>
 *   <li>cos(q1), sin(q1) — joint 1 angle</li>
 *   <li>cos(q2), sin(q2) — joint 2 angle</li>
 *   <li>dq1, dq2 — joint angular velocities</li>
 *   <li>ex, ey — end-effector to target delta (in base frame)</li>
 *   <li>evx, evy — target velocity (goal is stationary)</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 * Box(2,) — torques [tau1, tau2] in [-1.0, 1.0]
 *
 * <h2>Reward</h2>
 * r = -distance_to_target + reach_bonus - energy * (tau1^2 + tau2^2) - 0.01
 */
public class RobotArmEnv implements Env<float[], float[]> {
    /**
     * Get the string representation of this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__str__}:</p>
     *
     * <pre>{@code
     * def __str__(self) -> str:
     *     if self.spec is None:
     *         return f"<{type(self).__name__} instance>"
     *     else:
     *         return f"<{type(self).__name__}<{self.spec.id}>>"
     * }</pre>
     *
     * <p>★ Java note ★ — Java forbids an interface from providing a default
     * {@code toString()}, so the shared implementation lives in
     * {@link Env#envToString()} and this method delegates to it.</p>
     *
     * @return a string identifying the environment
     */
    @Override
    public String toString() {
        return envToString();
    }


    // Arm parameters
    private static final double L1 = 0.5;    // link 1 length
    private static final double L2 = 0.4;    // link 2 length
    private static final double M1 = 1.0;    // link 1 mass
    private static final double M2 = 0.5;    // link 2 mass
    private static final double G  = 9.81;   // gravity

    // Mass matrix (simplified)
    private static final double I1 = M1 * L1 * L1 / 3.0;
    private static final double I2 = M2 * L2 * L2 / 3.0;

    // Damping
    private static final double D1 = 0.5;
    private static final double D2 = 0.5;

    // Action limits
    private static final double TAU_MAX = 5.0;  // max torque

    // Physics
    private double q1, q2;        // joint angles (rad)
    private double dq1, dq2;      // joint angular velocities
    private double tau1, tau2;     // applied torques

    // Target
    private double tx, ty;        // target position
    private double tvx, tvy;      // target velocity

    // Goal state (upright)
    private static final double Q1_GOAL = 0.0;
    private static final double Q2_GOAL = 0.0;

    // Episode
    private int steps;
    private int maxSteps = 500;
    private Random rng;

    // Spec
    private final EnvSpec<float[], float[]> spec;
    private final String renderMode;

    // Spaces
    private final Box observationSpace;
    private final Box actionSpace;

    // Reward shaping
    private static final double REACH_DIST = 0.05;
    private static final double REACH_BONUS = 10.0;
    private static final double ENERGY_WEIGHT = 0.001;
    private static final double TIME_PENALTY = 0.01;

    // Rendering state
    private float[] lastObservation;
    private double lastReward;
    private boolean lastTerminated;
    private boolean lastTruncated;

    public RobotArmEnv(Options options, int maxSteps, String renderMode, EnvSpec<float[], float[]> spec) {
        this.maxSteps = maxSteps > 0 ? maxSteps : 500;
        this.renderMode = renderMode;
        this.spec = spec;
        this.rng = new Random(System.nanoTime());

        this.observationSpace = new Box(-1.0f, 1.0f, new long[]{10});
        this.actionSpace = new Box(-1.0f, 1.0f, new long[]{2});
    }

    public RobotArmEnv() {
        this(null, 500, null, null);
    }

    // ---- gymnasium Env interface ----

    @Override
    public Space<float[]> getObservationSpace() { return observationSpace; }

    @Override
    public Space<float[]> getActionSpace() { return actionSpace; }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (options != null && seed >= 0) this.rng = new Random(seed);
        else if (seed >= 0) this.rng = new Random(seed);
        else this.rng = new Random(System.nanoTime());

        // Random initial joint positions
        q1 = rng.nextDouble() * Math.PI * 2;
        q2 = rng.nextDouble() * Math.PI * 2;
        dq1 = (rng.nextDouble() - 0.5) * 0.5;
        dq2 = (rng.nextDouble() - 0.5) * 0.5;
        tau1 = 0; tau2 = 0;
        steps = 0;

        // Random target in reachable workspace
        placeTarget();

        float[] obs = buildObservation();
        lastObservation = obs;
        lastTerminated = false;
        lastTruncated = false;
        return ObsResult.of(obs);
    }

    @Override
    public StepResult<float[]> step(float[] action) {
        if (action == null || action.length < 2) {
            action = new float[]{0, 0};
        }
        // Sanitize NaN
        if (Float.isNaN(action[0]) || Float.isInfinite(action[0])) action[0] = 0;
        if (Float.isNaN(action[1]) || Float.isInfinite(action[1])) action[1] = 0;
        action[0] = Math.max(-1.0f, Math.min(1.0f, action[0]));
        action[1] = Math.max(-1.0f, Math.min(1.0f, action[1]));
        tau1 = action[0] * TAU_MAX;
        tau2 = action[1] * TAU_MAX;

        // Semi-implicit Euler integration
        double dt = 0.02;

        // Compute accelerations
        double[] ddq = forwardDynamics(q1, q2, dq1, dq2, tau1, tau2);

        // Update velocities
        dq1 += ddq[0] * dt;
        dq2 += ddq[1] * dt;

        // Clamp velocities
        dq1 = clamp(dq1, -8.0, 8.0);
        dq2 = clamp(dq2, -8.0, 8.0);

        // Update positions
        q1 += dq1 * dt;
        q2 += dq2 * dt;

        steps++;

        // Compute reward
        double reward = computeReward();

        // Check termination
        boolean terminated = false;
        boolean truncated = steps >= maxSteps;

        float[] obs = buildObservation();
        lastObservation = obs;
        lastReward = reward;
        lastTerminated = terminated;
        lastTruncated = truncated;

        return StepResult.of(obs, (float) reward, terminated, truncated);
    }

    @Override
    public Object render() {
        if (renderMode == null || "ansi".equals(renderMode)) {
            return renderAnsi();
        }
        return null;
    }

    @Override
    public void close() {}

    // ---- Physics ----

    /**
     * Computes joint accelerations using the simplified dynamics of a 2-DOF planar arm.
     */
    private double[] forwardDynamics(double q1, double q2, double dq1, double dq2,
                                    double tau1, double tau2) {
        double c12 = Math.cos(q1 - q2);
        double s12 = Math.sin(q1 - q2);

        // Mass matrix elements
        double M11 = I1 + I2 + M2 * L1 * L1 + 2 * M2 * L1 * L2 * c12;
        double M12 = I2 + M2 * L1 * L2 * c12;
        double M21 = M12;
        double M22 = I2;

        // Coriolis and centrifugal terms
        double h = -M2 * L1 * L2 * s12;
        double C1 = h * dq2 * dq2 - 2 * h * dq1 * dq2
                   - M2 * G * L1 * Math.cos(q1) - D1 * dq1;
        double C2 = h * dq1 * dq1 - M2 * G * L2 * Math.cos(q2) - D2 * dq2;

        // Solve 2x2 linear system M * ddq = (tau - C)
        double det = M11 * M22 - M12 * M21;
        if (Math.abs(det) < 1e-8) det = 1e-8; // avoid singularity

        double det11 = M22;
        double det12 = -M12;
        double det21 = -M21;
        double det22 = M11;

        double rhs1 = tau1 - C1;
        double rhs2 = tau2 - C2;

        double ddq1 = (det11 * rhs1 + det12 * rhs2) / det;
        double ddq2 = (det21 * rhs1 + det22 * rhs2) / det;

        return new double[]{ddq1, ddq2};
    }

    private double computeReward() {
        double[] ee = forwardKinematics(q1, q2);
        double dx = tx - ee[0];
        double dy = ty - ee[1];
        double dist = Math.sqrt(dx * dx + dy * dy);

        double energy = tau1 * tau1 + tau2 * tau2;
        double reachBonus = (dist < REACH_DIST) ? REACH_BONUS : 0.0;

        // Less negative scaling: -dist not (10 * dist)
        return -dist + reachBonus * 0.1 - ENERGY_WEIGHT * energy - TIME_PENALTY;
    }

    /** Forward kinematics: returns [x, y] of end-effector. */
    public double[] forwardKinematics(double q1, double q2) {
        double x1 = L1 * Math.cos(q1);
        double y1 = L1 * Math.sin(q1);
        double x2 = x1 + L2 * Math.cos(q1 + q2);
        double y2 = y1 + L2 * Math.sin(q1 + q2);
        return new double[]{x2, y2};
    }

    /** Jacobian: returns [dx/dq1, dx/dq2, dy/dq1, dy/dq2]. */
    public double[] jacobian(double q1, double q2) {
        double x1 = L1 * Math.cos(q1);
        double y1 = L1 * Math.sin(q1);
        return new double[]{
            -L1 * Math.sin(q1) - L2 * Math.sin(q1 + q2),
            -L2 * Math.sin(q1 + q2),
             L1 * Math.cos(q1) + L2 * Math.cos(q1 + q2),
             L2 * Math.cos(q1 + q2)
        };
    }

    private void placeTarget() {
        // Place target in reachable area with some randomness
        double angle = rng.nextDouble() * Math.PI * 2;
        double radius = 0.3 + rng.nextDouble() * 0.5;
        tx = (L1 + L2 * 0.5) * Math.cos(angle);
        ty = (L1 + L2 * 0.5) * Math.sin(angle);
        tvx = 0; tvy = 0;
    }

    private float[] buildObservation() {
        double[] ee = forwardKinematics(q1, q2);
        double dx = tx - ee[0];
        double dy = ty - ee[1];

        return new float[]{
            (float) Math.cos(q1),
            (float) Math.sin(q1),
            (float) Math.cos(q2),
            (float) Math.sin(q2),
            (float) dq1,
            (float) dq2,
            (float) dx,
            (float) dy,
            (float) tvx,
            (float) tvy
        };
    }

    private Map<String, Object> info() {
        return Map.of(
            "steps", steps,
            "q1", q1, "q2", q2,
            "tx", tx, "ty", ty
        );
    }

    private String renderAnsi() {
        double[] ee = forwardKinematics(q1, q2);
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("RobotArm | step=%d | EE=(%.2f, %.2f) | target=(%.2f, %.2f)%n",
            steps, ee[0], ee[1], tx, ty));
        return sb.toString();
    }

    private static double clamp(double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    // ---- Getters for rendering ----
    public double getQ1() { return q1; }
    public double getQ2() { return q2; }
    public double getTx() { return tx; }
    public double getTy() { return ty; }
    public double getL1() { return L1; }
    public double getL2() { return L2; }
    public int getSteps() { return steps; }
    public int getMaxSteps() { return maxSteps; }
    public String getRenderMode() { return renderMode; }
    public double[] getJointAngles() { return new double[]{q1, q2}; }
    public double[] getJointVelocities() { return new double[]{dq1, dq2}; }
    public double[] getTorques() { return new double[]{tau1, tau2}; }
    public double getLastReward() { return lastReward; }
    public float[] getLastObservation() { return lastObservation; }
    public boolean isTerminated() { return lastTerminated; }
    public boolean isTruncated() { return lastTruncated; }
}
