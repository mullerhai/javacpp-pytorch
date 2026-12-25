/*
 * Copyright (C) 2024 torchMuller Project
 *
 * 1v1 Boxing environment with two agents learning to fight.
 *
 * Each boxer has:
 *   - Position (x, y)
 *   - HP
 *   - Stamina
 *   - 2 arms (left, right) with reach
 *   - Stance (left_leg, right_leg advanced)
 *
 * Action (per agent, 6-dim):
 *   [move_x, move_y, punch_left, punch_right, block_high, block_low]
 *
 * Reward:
 *   - +damage dealt, -damage received
 *   - +small for being close to opponent
 *   - -stamina usage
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
 * 1v1 Boxing match environment.
 */
public class BoxingEnv implements Env<float[], float[]> {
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


    // Boxers
    private double ax, ay;       // Agent A position (x is lateral, y is forward/backward)
    private double bx, by;       // Agent B position
    private double aVx, aVy, bVx, bVy;  // velocities
    private int aHP, bHP;
    private double aStamina, bStamina;

    // Arms (punch cooldown)
    private int aLeftCooldown, aRightCooldown;
    private int bLeftCooldown, bRightCooldown;

    // Hit detection state
    private double[] aLeftArmEnd = new double[2];
    private double[] aRightArmEnd = new double[2];
    private double[] bLeftArmEnd = new double[2];
    private double[] bRightArmEnd = new double[2];

    // Constants
    private static final double ARM_REACH = 0.8;
    private static final double PUNCH_DAMAGE = 5.0;
    private static final double PUNCH_STAMINA = 3.0;
    private static final double MOVE_SPEED = 0.05;
    private static final double STAMINA_MAX = 100;
    private static final double STAMINA_REGEN = 0.5;
    private static final int COOLDOWN_TIME = 10;

    // Episode
    private int steps;
    private int maxSteps = 500;
    private Random rng;
    private int lastWinner;  // 0=ongoing, 1=A won, 2=B won, 3=draw

    // Last action (for rendering)
    private float[] lastActionA = new float[6];
    private float[] lastObservation;
    private float[] lastActionB = new float[6];

    private final Box observationSpace = new Box(-1.0f, 1.0f, new long[]{22});
    private final Box actionSpace = new Box(-1.0f, 1.0f, new long[]{6});

    public BoxingEnv(Options options, int maxSteps) {
        this.maxSteps = maxSteps > 0 ? maxSteps : 500;
        this.rng = new Random(System.nanoTime());
    }

    public BoxingEnv() { this(null, 500); }

    @Override
    public Space<float[]> getObservationSpace() { return observationSpace; }
    @Override
    public Space<float[]> getActionSpace() { return actionSpace; }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) rng = new Random(seed);
        // Spawn A and B facing each other
        ax = -1.5; ay = 0;
        bx =  1.5; by = 0;
        aVx = aVy = bVx = bVy = 0;
        aHP = bHP = 100;
        aStamina = bStamina = STAMINA_MAX;
        aLeftCooldown = aRightCooldown = 0;
        bLeftCooldown = bRightCooldown = 0;
        steps = 0;
        lastWinner = 0;

        float[] obs = buildObservation();
        return ObsResult.of(obs);
    }

    /**
     * Step the env with joint actions for both agents.
     * @param jointAction length-12 array: [a0..a5, b0..b5]
     */
    @Override
    public StepResult<float[]> step(float[] jointAction) {
        if (jointAction == null || jointAction.length < 12) {
            jointAction = new float[12];
        }
        // Sanitize
        float[] a = new float[6];
        float[] b = new float[6];
        for (int i = 0; i < 6; i++) {
            float v = jointAction[i];
            if (Float.isNaN(v) || Float.isInfinite(v)) v = 0;
            a[i] = Math.max(-1, Math.min(1, v));
            v = jointAction[6 + i];
            if (Float.isNaN(v) || Float.isInfinite(v)) v = 0;
            b[i] = Math.max(-1, Math.min(1, v));
        }
        lastActionA = a;
        lastActionB = b;

        double aReward = 0, bReward = 0;

        // === Movement ===
        aVx += a[0] * MOVE_SPEED;
        aVy += a[1] * MOVE_SPEED;
        bVx += b[0] * MOVE_SPEED;
        bVy += b[1] * MOVE_SPEED;

        aVx *= 0.85; aVy *= 0.85;
        bVx *= 0.85; bVy *= 0.85;

        ax += aVx; ay += aVy;
        bx += bVx; by += bVy;

        // Boundary
        ax = clamp(ax, -3, 3); ay = clamp(ay, -1.5, 1.5);
        bx = clamp(bx, -3, 3); by = clamp(by, -1.5, 1.5);

        // Cooldowns
        if (aLeftCooldown > 0) aLeftCooldown--;
        if (aRightCooldown > 0) aRightCooldown--;
        if (bLeftCooldown > 0) bLeftCooldown--;
        if (bRightCooldown > 0) bRightCooldown--;

        // Stamina regen
        aStamina = Math.min(STAMINA_MAX, aStamina + STAMINA_REGEN);
        bStamina = Math.min(STAMINA_MAX, bStamina + STAMINA_REGEN);

        // === Punch resolution ===
        // A punches
        if (a[2] > 0.3 && aLeftCooldown == 0 && aStamina >= PUNCH_STAMINA) {
            aLeftArmEnd = computeArmEnd(true, true);
            aLeftCooldown = COOLDOWN_TIME;
            aStamina -= PUNCH_STAMINA;
            if (hitTest(aLeftArmEnd, bx, by)) {
                int dmg = (int) (PUNCH_DAMAGE * a[2]);
                bHP -= dmg;
                aReward += dmg;
                bReward -= dmg;
            }
        }
        if (a[3] > 0.3 && aRightCooldown == 0 && aStamina >= PUNCH_STAMINA) {
            aRightArmEnd = computeArmEnd(true, false);
            aRightCooldown = COOLDOWN_TIME;
            aStamina -= PUNCH_STAMINA;
            if (hitTest(aRightArmEnd, bx, by)) {
                int dmg = (int) (PUNCH_DAMAGE * a[3]);
                bHP -= dmg;
                aReward += dmg;
                bReward -= dmg;
            }
        }

        // B punches
        if (b[2] > 0.3 && bLeftCooldown == 0 && bStamina >= PUNCH_STAMINA) {
            bLeftArmEnd = computeArmEnd(false, true);
            bLeftCooldown = COOLDOWN_TIME;
            bStamina -= PUNCH_STAMINA;
            if (hitTest(bLeftArmEnd, ax, ay)) {
                int dmg = (int) (PUNCH_DAMAGE * b[2]);
                aHP -= dmg;
                bReward += dmg;
                aReward -= dmg;
            }
        }
        if (b[3] > 0.3 && bRightCooldown == 0 && bStamina >= PUNCH_STAMINA) {
            bRightArmEnd = computeArmEnd(false, false);
            bRightCooldown = COOLDOWN_TIME;
            bStamina -= PUNCH_STAMINA;
            if (hitTest(bRightArmEnd, ax, ay)) {
                int dmg = (int) (PUNCH_DAMAGE * b[3]);
                aHP -= dmg;
                bReward += dmg;
                aReward -= dmg;
            }
        }

        // === Reward shaping ===
        double dist = Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
        aReward += 0.05 - 0.1 * Math.max(0, dist - 1.5);
        bReward += 0.05 - 0.1 * Math.max(0, dist - 1.5);

        // Stamina usage penalty
        aReward -= 0.01 * (Math.abs(a[0]) + Math.abs(a[1]) + Math.abs(a[2]) + Math.abs(a[3]));
        bReward -= 0.01 * (Math.abs(b[0]) + Math.abs(b[1]) + Math.abs(b[2]) + Math.abs(b[3]));

        // Stance reward: facing opponent
        if (ax < bx) {
            if (a[0] >= 0) aReward += 0.01;
            if (b[0] <= 0) bReward += 0.01;
        } else {
            if (a[0] <= 0) aReward += 0.01;
            if (b[0] >= 0) bReward += 0.01;
        }

        steps++;

        boolean terminated = false;
        if (aHP <= 0 && bHP <= 0) {
            lastWinner = 3; // draw
            terminated = true;
        } else if (aHP <= 0) {
            lastWinner = 2;
            terminated = true;
        } else if (bHP <= 0) {
            lastWinner = 1;
            terminated = true;
        }
        boolean truncated = steps >= maxSteps;

        // Combined reward: difference of A and B rewards normalized
        float combinedReward = (float) ((aReward - bReward) * 0.5);

        float[] obs = buildObservation();
        lastObservation = obs;
        return StepResult.of(obs, combinedReward, terminated, truncated);
    }

    @Override public Object render() { return null; }
    @Override public void close() {}

    // === Rendering helpers ===

    /** Compute arm endpoint in world coords. */
    public double[] computeArmEnd(boolean isA, boolean isLeft) {
        double x = isA ? ax : bx;
        double y = isA ? ay : by;
        // Arm points toward opponent at full extension
        double targetX = isA ? bx : ax;
        double targetY = isA ? by : ay;
        double dx = targetX - x;
        double dy = targetY - y;
        double len = Math.sqrt(dx * dx + dy * dy);
        if (len < 1e-6) len = 1e-6;
        double reach = ARM_REACH;
        return new double[]{x + dx / len * reach, y + dy / len * reach};
    }

    private boolean hitTest(double[] armEnd, double targetX, double targetY) {
        double dx = armEnd[0] - targetX;
        double dy = armEnd[1] - targetY;
        return Math.sqrt(dx * dx + dy * dy) < 0.5;
    }

    private float[] buildObservation() {
        return new float[]{
            (float) (ax / 3.0f), (float) (ay / 1.5f),
            (float) (aVx), (float) (aVy),
            (float) (aHP / 100.0f), (float) (aStamina / STAMINA_MAX),
            (float) (aLeftCooldown / (float) COOLDOWN_TIME),
            (float) (aRightCooldown / (float) COOLDOWN_TIME),
            (float) lastActionA[0], (float) lastActionA[1], (float) lastActionA[2],
            (float) (bx / 3.0f), (float) (by / 1.5f),
            (float) (bVx), (float) (bVy),
            (float) (bHP / 100.0f), (float) (bStamina / STAMINA_MAX),
            (float) (bLeftCooldown / (float) COOLDOWN_TIME),
            (float) (bRightCooldown / (float) COOLDOWN_TIME),
            (float) lastActionB[0], (float) lastActionB[1], (float) lastActionB[2]
        };
    }

    private static double clamp(double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    // Public accessors
    public double getAx() { return ax; }
    public double getAy() { return ay; }
    public double getBx() { return bx; }
    public double getBy() { return by; }
    public int getAHP() { return aHP; }
    public int getBHP() { return bHP; }
    public double getAStamina() { return aStamina; }
    public double getBStamina() { return bStamina; }
    public float[] getLastActionA() { return lastActionA; }
    public float[] getLastActionB() { return lastActionB; }
    public int getSteps() { return steps; }
    public int getLastWinner() { return lastWinner; }
    public double[] getALeftArmEnd() { return aLeftArmEnd; }
    public double[] getARightArmEnd() { return aRightArmEnd; }
    public double[] getBLeftArmEnd() { return bLeftArmEnd; }
    public double[] getBRightArmEnd() { return bRightArmEnd; }
    public boolean isAPunchingL() { return aLeftCooldown > COOLDOWN_TIME - 3; }
    public boolean isAPunchingR() { return aRightCooldown > COOLDOWN_TIME - 3; }
    public boolean isBPunchingL() { return bLeftCooldown > COOLDOWN_TIME - 3; }
    public boolean isBPunchingR() { return bRightCooldown > COOLDOWN_TIME - 3; }
    public float getDistance() { return (float) Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by)); }
    public float[] getLastObservation() { return lastObservation; }
}