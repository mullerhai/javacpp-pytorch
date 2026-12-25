/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Martial Arts environment with multiple techniques:
 *   - Punch (拳)
 *   - Kick (腿)
 *   - Throw (摔)
 *   - Dodge (闪避)
 *   - Block (格挡)
 *
 * Two agents face off. Each learns to chain techniques and use
 * proper stance to defeat the opponent.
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
 * Martial arts combat with technique selection.
 *
 * <p>Action (12-dim):
 * <ul>
 *   <li>[0-1]: stance (move_x, move_y)</li>
 *   <li>[2]: punch power</li>
 *   <li>[3]: kick power</li>
 *   <li>[4]: throw attempt</li>
 *   <li>[5]: dodge</li>
 *   <li>[6]: block</li>
 *   <li>[7]: technique type (0=punch, 1=kick, 2=throw)</li>
 *   <li>[8-11]: reserved</li>
 * </ul>
 */
public class MartialArtsEnv implements Env<float[], float[]> {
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


    public static final double ARM_REACH = 0.85;
    public static final double LEG_REACH = 1.2;
    public static final double STANCE_RADIUS = 2.0;
    public static final double STAMINA_MAX = 100;

    // Agent A
    private double ax, ay, aVx, aVy;
    private int aHP;
    private double aStamina;
    private double aStance;  // 0=left_leg_forward, 1=right_leg_forward
    private int aTechnique;  // 0=none, 1=punch, 2=kick, 3=throw
    private int aTechniqueTimer;  // frames remaining
    private boolean aBlocking, aDodging;
    private int aBlockTimer, aDodgeTimer;

    // Agent B
    private double bx, by, bVx, bVy;
    private int bHP;
    private double bStamina;
    private double bStance;
    private int bTechnique;
    private int bTechniqueTimer;
    private boolean bBlocking, bDodging;
    private int bBlockTimer, bDodgeTimer;

    private int steps;
    private int maxSteps = 600;
    private Random rng;
    private int lastWinner;

    private float[] lastActionA = new float[12];
    private float[] lastObservation;
    private float[] lastActionB = new float[12];

    private final Box observationSpace = new Box(-1.0f, 1.0f, new long[]{28});
    private final Box actionSpace = new Box(-1.0f, 1.0f, new long[]{12});

    public MartialArtsEnv(Options options, int maxSteps) {
        this.maxSteps = maxSteps > 0 ? maxSteps : 600;
        rng = new Random(System.nanoTime());
    }

    public MartialArtsEnv() { this(null, 600); }

    @Override
    public Space<float[]> getObservationSpace() { return observationSpace; }
    @Override
    public Space<float[]> getActionSpace() { return actionSpace; }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) rng = new Random(seed);
        ax = -1.5; ay = 0; bx = 1.5; by = 0;
        aVx = aVy = bVx = bVy = 0;
        aHP = bHP = 100;
        aStamina = bStamina = STAMINA_MAX;
        aStance = bStance = 0;
        aTechnique = bTechnique = 0;
        aTechniqueTimer = bTechniqueTimer = 0;
        aBlocking = bBlocking = false; aBlockTimer = bBlockTimer = 0;
        aDodging = bDodging = false; aDodgeTimer = bDodgeTimer = 0;
        steps = 0; lastWinner = 0;

        return ObsResult.of(buildObservation());
    }

    @Override
    public StepResult<float[]> step(float[] jointAction) {
        if (jointAction == null || jointAction.length < 24) jointAction = new float[24];
        float[] a = sanitize(jointAction, 0, 12);
        float[] b = sanitize(jointAction, 12, 12);
        lastActionA = a;
        lastActionB = b;

        double aReward = 0, bReward = 0;

        // Movement (when not in technique)
        if (aTechniqueTimer == 0) {
            aVx += a[0] * 0.05;
            aVy += a[1] * 0.05;
        }
        if (bTechniqueTimer == 0) {
            bVx += b[0] * 0.05;
            bVy += b[1] * 0.05;
        }
        aVx *= 0.85; aVy *= 0.85;
        bVx *= 0.85; bVy *= 0.85;
        ax += aVx; ay += aVy;
        bx += bVx; by += bVy;
        ax = clamp(ax, -3, 3); ay = clamp(ay, -1.5, 1.5);
        bx = clamp(bx, -3, 3); by = clamp(by, -1.5, 1.5);

        // Stamina regen
        aStamina = Math.min(STAMINA_MAX, aStamina + 0.3);
        bStamina = Math.min(STAMINA_MAX, bStamina + 0.3);

        // Block / dodge decay
        if (aBlockTimer > 0) { aBlockTimer--; aBlocking = aBlockTimer > 0; }
        if (bBlockTimer > 0) { bBlockTimer--; bBlocking = bBlockTimer > 0; }
        if (aDodgeTimer > 0) { aDodgeTimer--; aDodging = aDodgeTimer > 0; }
        if (bDodgeTimer > 0) { bDodgeTimer--; bDodging = bDodgeTimer > 0; }

        // Technique resolution
        if (aTechniqueTimer > 0) aTechniqueTimer--;
        if (bTechniqueTimer > 0) bTechniqueTimer--;

        // Initiate technique
        if (aTechniqueTimer == 0 && aStamina >= 5) {
            // Choose technique based on action
            if (a[2] > 0.3 && a[2] >= Math.max(a[3], a[4])) {
                aTechnique = 1; aTechniqueTimer = 8; aStamina -= 3;
            } else if (a[3] > 0.3 && a[3] >= a[4]) {
                aTechnique = 2; aTechniqueTimer = 12; aStamina -= 6;
            } else if (a[4] > 0.3) {
                aTechnique = 3; aTechniqueTimer = 16; aStamina -= 10;
            }
        }
        if (bTechniqueTimer == 0 && bStamina >= 5) {
            if (b[2] > 0.3 && b[2] >= Math.max(b[3], b[4])) {
                bTechnique = 1; bTechniqueTimer = 8; bStamina -= 3;
            } else if (b[3] > 0.3 && b[3] >= b[4]) {
                bTechnique = 2; bTechniqueTimer = 12; bStamina -= 6;
            } else if (b[4] > 0.3) {
                bTechnique = 3; bTechniqueTimer = 16; bStamina -= 10;
            }
        }

        // Block / dodge activation
        if (a[6] > 0.5 && aStamina >= 1 && aBlockTimer == 0) {
            aBlocking = true; aBlockTimer = 10; aStamina -= 1;
        }
        if (b[6] > 0.5 && bStamina >= 1 && bBlockTimer == 0) {
            bBlocking = true; bBlockTimer = 10; bStamina -= 1;
        }
        if (a[5] > 0.5 && aStamina >= 2 && aDodgeTimer == 0) {
            aDodging = true; aDodgeTimer = 6; aStamina -= 2;
            // Quick side-step
            aVx += (rng.nextDouble() - 0.5) * 0.3;
            aVy += (rng.nextDouble() - 0.5) * 0.3;
        }
        if (b[5] > 0.5 && bStamina >= 2 && bDodgeTimer == 0) {
            bDodging = true; bDodgeTimer = 6; bStamina -= 2;
            bVx += (rng.nextDouble() - 0.5) * 0.3;
            bVy += (rng.nextDouble() - 0.5) * 0.3;
        }

        // Damage application at the peak of each technique (mid-frame)
        int aPeakFrame = aTechnique == 1 ? 4 : (aTechnique == 2 ? 6 : (aTechnique == 3 ? 10 : -1));
        int bPeakFrame = bTechnique == 1 ? 4 : (bTechnique == 2 ? 6 : (bTechnique == 3 ? 10 : -1));

        double dist = Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));

        // A's attack lands
        if (aTechniqueTimer == aPeakFrame) {
            double reach = aTechnique == 1 ? ARM_REACH : (aTechnique == 2 ? LEG_REACH : 0.5);
            double power = aTechnique == 1 ? a[2] : (aTechnique == 2 ? a[3] : a[4]);
            if (dist <= reach) {
                int dmg = (int) (8 * power);
                if (bBlocking) dmg = dmg / 3;
                if (bDodging) dmg = 0;
                bHP -= dmg;
                if (dmg > 0) {
                    aReward += dmg;
                    bReward -= dmg;
                }
            }
            aTechnique = 0;
        }

        // B's attack lands
        if (bTechniqueTimer == bPeakFrame) {
            double reach = bTechnique == 1 ? ARM_REACH : (bTechnique == 2 ? LEG_REACH : 0.5);
            double power = bTechnique == 1 ? b[2] : (bTechnique == 2 ? b[3] : b[4]);
            if (dist <= reach) {
                int dmg = (int) (8 * power);
                if (aBlocking) dmg = dmg / 3;
                if (aDodging) dmg = 0;
                aHP -= dmg;
                if (dmg > 0) {
                    bReward += dmg;
                    aReward -= dmg;
                }
            }
            bTechnique = 0;
        }

        // === Reward shaping ===
        aReward += 0.05 - 0.1 * Math.max(0, dist - 1.5);
        bReward += 0.05 - 0.1 * Math.max(0, dist - 1.5);
        // Penalty for being too far (waste of energy)
        aReward -= 0.02 * (a[2] + a[3] + a[4]);
        bReward -= 0.02 * (b[2] + b[3] + b[4]);

        // Stance bonus
        aStance = a[7] > 0 ? 1 : 0;
        bStance = b[7] > 0 ? 1 : 0;
        // Forward-facing stance bonus
        if (ax < bx) {
            aReward += 0.01;
            bReward += 0.01;
        }

        steps++;

        boolean terminated = false;
        if (aHP <= 0 && bHP <= 0) { lastWinner = 3; terminated = true; }
        else if (aHP <= 0) { lastWinner = 2; terminated = true; }
        else if (bHP <= 0) { lastWinner = 1; terminated = true; }

        boolean truncated = steps >= maxSteps;

        float combinedReward = (float) ((aReward - bReward) * 0.5);
        float[] obs = buildObservation();
        lastObservation = obs;
        return StepResult.of(obs, combinedReward, terminated, truncated);
    }

    @Override public Object render() { return null; }
    @Override public void close() {}

    private float[] buildObservation() {
        double dist = Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
        return new float[]{
            (float) (ax / 3.0f), (float) (ay / 1.5f),
            (float) aVx, (float) aVy,
            (float) (aHP / 100.0f), (float) (aStamina / STAMINA_MAX),
            (float) aStance, (float) aTechnique, (float) aTechniqueTimer,
            aBlocking ? 1 : 0, aDodging ? 1 : 0,
            (float) lastActionA[0], (float) lastActionA[1], (float) lastActionA[2], (float) lastActionA[3],
            (float) (bx / 3.0f), (float) (by / 1.5f),
            (float) bVx, (float) bVy,
            (float) (bHP / 100.0f), (float) (bStamina / STAMINA_MAX),
            (float) bStance, (float) bTechnique, (float) bTechniqueTimer,
            bBlocking ? 1 : 0, bDodging ? 1 : 0,
            (float) lastActionB[0], (float) lastActionB[1], (float) lastActionB[2], (float) lastActionB[3]
        };
    }

    private float[] sanitize(float[] src, int offset, int len) {
        float[] out = new float[len];
        for (int i = 0; i < len && offset + i < src.length; i++) {
            float v = src[offset + i];
            if (Float.isNaN(v) || Float.isInfinite(v)) v = 0;
            out[i] = Math.max(-1, Math.min(1, v));
        }
        return out;
    }

    private static double clamp(double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    // === Public accessors for renderer ===
    public double getAx() { return ax; }
    public double getAy() { return ay; }
    public double getBx() { return bx; }
    public double getBy() { return by; }
    public int getAHP() { return aHP; }
    public int getBHP() { return bHP; }
    public double getAStamina() { return aStamina; }
    public double getBStamina() { return bStamina; }
    public int getATechnique() { return aTechnique; }
    public int getBTechnique() { return bTechnique; }
    public int getATechniqueTimer() { return aTechniqueTimer; }
    public int getBTechniqueTimer() { return bTechniqueTimer; }
    public boolean isABlocking() { return aBlocking; }
    public boolean isBBlocking() { return bBlocking; }
    public boolean isADodging() { return aDodging; }
    public boolean isBDodging() { return bDodging; }
    public float[] getLastActionA() { return lastActionA; }
    public float[] getLastActionB() { return lastActionB; }
    public int getSteps() { return steps; }
    public int getLastWinner() { return lastWinner; }
    public double getDistance() { return Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by)); }
    public float[] getLastObservation() { return lastObservation; }
}