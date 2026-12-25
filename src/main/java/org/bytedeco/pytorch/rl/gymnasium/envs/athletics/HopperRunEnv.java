/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Hopper-style 2D bipedal walker that learns to run forward.
 *
 * State:
 *   - 2 legs × 2 segments (hip, knee)
 *   - Torso with orientation
 *
 * Action:
 *   - 4 torques (hip L/R, knee L/R)
 *
 * Reward:
 *   - forward_velocity - energy_cost - fall_penalty
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

import java.util.Random;

/**
 * 2D Bipedal Hopper that learns to run forward.
 *
 * <p>Simplified analytical dynamics (like MuJoCo Hopper):
 * <ul>
 *   <li>Torso mass M=1, length L=0.5</li>
 *   <li>Each leg has 2 segments: thigh (0.4m, 1.0kg), shin (0.35m, 0.5kg)</li>
 *   <li>4 actuated joints: hip_L, knee_L, hip_R, knee_R</li>
 * </ul>
 */
public class HopperRunEnv implements Env<float[], float[]> {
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


    // Torso
    private static final double TORSO_LEN = 0.6;
    private static final double TORSO_MASS = 1.5;

    // Leg geometry
    private static final double THIGH_LEN = 0.4;
    private static final double SHIN_LEN  = 0.4;
    private static final double THIGH_MASS = 1.0;
    private static final double SHIN_MASS  = 0.5;
    private static final double G = 9.81;

    // Simulation
    private static final double DT = 0.02;
    private static final double TAU_MAX = 30.0;

    // State
    // Torso: x, y, theta, vx, vy, omega
    private double torsoX, torsoY, torsoTheta, torsoVx, torsoVy, torsoOmega;
    // Left leg: hipTheta, hipOmega, kneeTheta, kneeOmega
    private double lHipTheta, lHipOmega, lKneeTheta, lKneeOmega;
    // Right leg
    private double rHipTheta, rHipOmega, rKneeTheta, rKneeOmega;

    // Foot positions (world coords) — used for contact detection
    private double lFootX, lFootY, rFootX, rFootY;
    private boolean lFootContact, rFootContact;

    // Action
    private double[] lastAction = new double[4];
    private float[] lastObservation;

    // Episode
    private int steps;
    private int maxSteps;
    private Random rng;
    private double forwardDistance;  // total forward travel

    // Spaces
    private final Box observationSpace = new Box(-3.0f, 3.0f, new long[]{14});
    private final Box actionSpace = new Box(-1.0f, 1.0f, new long[]{4});

    public HopperRunEnv(Options options, int maxSteps) {
        this.maxSteps = maxSteps > 0 ? maxSteps : 1000;
        this.rng = new Random(System.nanoTime());
    }

    public HopperRunEnv() { this(null, 1000); }

    // ---- gymnasium Env interface ----

    @Override
    public Space<float[]> getObservationSpace() { return observationSpace; }

    @Override
    public Space<float[]> getActionSpace() { return actionSpace; }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) rng = new Random(seed);
        torsoX = 0; torsoY = 1.2; torsoTheta = 0;
        torsoVx = 0; torsoVy = 0; torsoOmega = 0;

        // Start with legs slightly bent
        lHipTheta = 0.05; lKneeTheta = -0.1;
        rHipTheta = -0.05; rKneeTheta = 0.1;
        lHipOmega = 0; lKneeOmega = 0;
        rHipOmega = 0; rKneeOmega = 0;

        lFootContact = rFootContact = true;  // start on ground
        lFootX = -0.2; lFootY = 0;
        rFootX =  0.2; rFootY = 0;
        steps = 0;
        forwardDistance = 0;

        float[] obs = buildObservation();
        return ObsResult.of(obs);
    }

    @Override
    public StepResult<float[]> step(float[] action) {
        if (action == null || action.length < 4) action = new float[]{0, 0, 0, 0};
        for (int i = 0; i < 4; i++) {
            if (Float.isNaN(action[i]) || Float.isInfinite(action[i])) action[i] = 0;
            action[i] = Math.max(-1, Math.min(1, action[i]));
            lastAction[i] = action[i];
        }

        double tHipL  = action[0] * TAU_MAX;
        double tKneeL = action[1] * TAU_MAX;
        double tHipR  = action[2] * TAU_MAX;
        double tKneeR = action[3] * TAU_MAX;

        // === Update leg joints (decoupled simple dynamics) ===
        // Each joint is a damped oscillator driven by torque + gravity effect.
        double[] newLhip = updateJoint(lHipTheta, lHipOmega, tHipL, 0.4, 0.5);
        lHipTheta = newLhip[0]; lHipOmega = newLhip[1];
        double[] newLknee = updateJoint(lKneeTheta, lKneeOmega, tKneeL, 0.2, 0.3);
        lKneeTheta = newLknee[0]; lKneeOmega = newLknee[1];
        double[] newRhip = updateJoint(rHipTheta, rHipOmega, tHipR, 0.4, 0.5);
        rHipTheta = newRhip[0]; rHipOmega = newRhip[1];
        double[] newRknee = updateJoint(rKneeTheta, rKneeOmega, tKneeR, 0.2, 0.3);
        rKneeTheta = newRknee[0]; rKneeOmega = newRknee[1];

        // === Foot contact dynamics ===
        // Compute foot positions based on torso pose and joint angles
        double[] lFoot = computeFootPosition(true);
        double[] rFoot = computeFootPosition(false);
        lFootX = lFoot[0]; lFootY = lFoot[1];
        rFootX = rFoot[0]; rFootY = rFoot[1];

        lFootContact = (lFootY <= 0.01);
        rFootContact = (rFootY <= 0.01);

        // Apply ground reaction forces
        double totalMass = TORSO_MASS + 2 * (THIGH_MASS + SHIN_MASS);
        double gAccel = -G;

        // Vertical acceleration from gravity
        torsoVy += gAccel * DT;

        // Horizontal propulsion: when a foot is in contact and the leg is pushing
        // backward, the torso moves forward (Newton's 3rd law)
        double propulsion = 0;
        if (lFootContact) {
            propulsion += -lHipOmega * 0.3;  // leg swinging backward → body forward
        }
        if (rFootContact) {
            propulsion += -rHipOmega * 0.3;
        }
        torsoVx += propulsion * DT;
        torsoVx *= 0.95;  // friction

        // Position update
        torsoX += torsoVx * DT;
        torsoY += torsoVy * DT;

        // Ground constraint
        if (torsoY < 0.25 && (lFootContact || rFootContact)) {
            torsoY = 0.25;
            if (torsoVy < 0) torsoVy = 0;
        }

        // Self-stabilization: PD controller to keep torso upright
        double kp = 30.0, kd = 5.0;
        double balanceTorque = -kp * torsoTheta - kd * torsoOmega;
        torsoOmega += balanceTorque * DT;
        torsoTheta += torsoOmega * DT;

        if (torsoTheta > Math.PI / 2) torsoTheta = Math.PI / 2;
        if (torsoTheta < -Math.PI / 2) torsoTheta = -Math.PI / 2;

        // Velocity clamps
        if (torsoVx > 4.0) torsoVx = 4.0;
        if (torsoVx < -4.0) torsoVx = -4.0;
        if (torsoY < 0) torsoY = 0;

        forwardDistance += torsoVx * DT;
        steps++;

        // === Reward ===
        double reward = torsoVx * 0.3;  // running reward
        double energy = 0;
        for (double a : lastAction) energy += a * a;
        reward -= 0.005 * energy;

        // Fall penalty (torso too low or tilted)
        boolean fell = torsoY < 0.2 || Math.abs(torsoTheta) > Math.PI / 2;
        boolean truncated = steps >= maxSteps;

        if (fell) reward -= 50;

        float[] obs = buildObservation();
        lastObservation = obs;
        return StepResult.of(obs, (float) reward, fell, truncated);
    }

    public float[] getLastObservation() { return lastObservation; }

    @Override public Object render() { return null; }
    @Override public void close() {}

    private double[] updateJoint(double theta, double omega, double torque,
                                double inertia, double damping) {
        // Damped oscillator: I * theta_dd = torque - damping * omega
        double alpha = (torque - damping * omega) / inertia;
        double newOmega = omega + alpha * DT;
        double newTheta = theta + newOmega * DT;
        // Clamp to safe joint limits
        if (newTheta > Math.PI / 2) { newTheta = Math.PI / 2; newOmega = 0; }
        if (newTheta < -Math.PI / 2) { newTheta = -Math.PI / 2; newOmega = 0; }
        return new double[]{newTheta, newOmega};
    }

    /** Computes foot world position given torso pose and joint angles. */
    public double[] computeFootPosition(boolean isLeft) {
        double hipTheta = isLeft ? lHipTheta : rHipTheta;
        double kneeTheta = isLeft ? lKneeTheta : rKneeTheta;
        double hipSign = isLeft ? -1 : 1;  // left hip is at -X side of torso

        // Hip world position
        double hipX = torsoX + hipSign * (TORSO_LEN / 2) * Math.cos(torsoTheta);
        double hipY = torsoY - (TORSO_LEN / 2) * Math.sin(torsoTheta);

        // Thigh end
        double thighAngle = torsoTheta - hipSign * Math.PI/2 - hipTheta;
        double kneeX = hipX + THIGH_LEN * Math.cos(thighAngle);
        double kneeY = hipY - THIGH_LEN * Math.sin(thighAngle);

        // Shin end
        double shinAngle = thighAngle - kneeTheta;
        double footX = kneeX + SHIN_LEN * Math.cos(shinAngle);
        double footY = kneeY - SHIN_LEN * Math.sin(shinAngle);

        return new double[]{footX, footY};
    }

    private float[] buildObservation() {
        double[] lFoot = computeFootPosition(true);
        double[] rFoot = computeFootPosition(false);
        return new float[]{
            (float) torsoX, (float) torsoY, (float) torsoTheta,
            (float) torsoVx, (float) torsoVy, (float) torsoOmega,
            (float) lHipTheta, (float) lKneeTheta,
            (float) rHipTheta, (float) rKneeTheta,
            (float) (lFoot[0] - torsoX), (float) (lFoot[1] - torsoY),
            (float) (rFoot[0] - torsoX), (float) (rFoot[1] - torsoY)
        };
    }

    // ---- Public state accessors for renderer ----

    public double getTorsoX() { return torsoX; }
    public double getTorsoY() { return torsoY; }
    public double getTorsoTheta() { return torsoTheta; }
    public double getLHipTheta() { return lHipTheta; }
    public double getRHipTheta() { return rHipTheta; }
    public double getLKneeTheta() { return lKneeTheta; }
    public double getRKneeTheta() { return rKneeTheta; }
    public double getForwardVelocity() { return torsoVx; }
    public double getForwardDistance() { return forwardDistance; }
    public int getSteps() { return steps; }
    public int getMaxSteps() { return maxSteps; }
    public boolean isFell() { return torsoY < 0.25 || Math.abs(torsoTheta) > Math.PI / 2; }
    public static double getTorsoLen() { return TORSO_LEN; }
    public static double getThighLen() { return THIGH_LEN; }
    public static double getShinLen() { return SHIN_LEN; }
}