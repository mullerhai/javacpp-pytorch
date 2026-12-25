/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Snapshot of all 9 environment states for the grid renderer.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

/**
 * Holds references to the 9 environments + their reward history
 * for the 3x3 grid renderer.
 */
public final class GridSnapshot {
    public final HopperRunEnv[] hopper = new HopperRunEnv[3];
    public final BoxingEnv[] boxing = new BoxingEnv[3];
    public final MartialArtsEnv[] martial = new MartialArtsEnv[3];
    public final int[] hopperEp = new int[3];
    public final double[] hopperVel = new double[3];
    public final int[] boxingA = new int[3];
    public final int[] boxingB = new int[3];
    public final int[] martialA = new int[3];
    public final int[] martialB = new int[3];
    public final double[] rewards = new double[9];

    public static GridSnapshot from(GridState s) {
        GridSnapshot g = new GridSnapshot();
        System.arraycopy(s.hopper, 0, g.hopper, 0, 3);
        System.arraycopy(s.boxing, 0, g.boxing, 0, 3);
        System.arraycopy(s.martial, 0, g.martial, 0, 3);
        System.arraycopy(s.hopperEp, 0, g.hopperEp, 0, 3);
        System.arraycopy(s.hopperVel, 0, g.hopperVel, 0, 3);
        System.arraycopy(s.boxingA, 0, g.boxingA, 0, 3);
        System.arraycopy(s.boxingB, 0, g.boxingB, 0, 3);
        System.arraycopy(s.martialA, 0, g.martialA, 0, 3);
        System.arraycopy(s.martialB, 0, g.martialB, 0, 3);
        for (int i = 0; i < 3; i++) {
            g.rewards[i] = s.hopperRewards[i];
            g.rewards[3 + i] = s.boxingRewards[i];
            g.rewards[6 + i] = s.martialRewards[i];
        }
        return g;
    }
}