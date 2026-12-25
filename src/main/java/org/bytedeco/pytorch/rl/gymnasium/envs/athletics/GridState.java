/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Mutable grid state holding all 9 environments.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

/**
 * Live state of the 9 training environments.
 */
public final class GridState {
    public final HopperRunEnv[] hopper = new HopperRunEnv[3];
    public final BoxingEnv[] boxing = new BoxingEnv[3];
    public final MartialArtsEnv[] martial = new MartialArtsEnv[3];
    public final int[] hopperEp = new int[3];
    public final double[] hopperVel = new double[3];
    public final int[] boxingA = new int[3];
    public final int[] boxingB = new int[3];
    public final int[] martialA = new int[3];
    public final int[] martialB = new int[3];
    public final double[] hopperRewards = new double[3];
    public final double[] boxingRewards = new double[3];
    public final double[] martialRewards = new double[3];
}