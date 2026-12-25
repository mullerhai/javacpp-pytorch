/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConstraintSolver}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Pure-Java port of Bullet3's {@code btConstraintSolver}.
 * 
 * Interface for constraint solving.
 */
public abstract class btConstraintSolver {
    
    public static final int BT_SEQUENTIAL_IMPULSE_SOLVER = 1;
    public static final int BT_MLCP_SOLVER = 2;
    public static final int BT_NNCG_SOLVER = 4;
    public static final int BT_MULTIBODY_SOLVER = 8;
    public static final int BT_BLOCK_SOLVER = 16;
    
    /**
     * Prepare for solving.
     */
    public void prepareSolve(int numBodies, int numManifolds) {
    }
    
    /**
     * Solve a group of constraints.
     */
    public abstract double solveGroup(
            btCollisionObject[] bodies,
            int numBodies,
            btPersistentManifold[] manifold,
            int numManifolds,
            Object[] constraints,
            int numConstraints,
            btContactSolverInfo info,
            Object debugDrawer,
            Object dispatcher);
    
    /**
     * Called after all constraints are solved.
     */
    public void allSolved(btContactSolverInfo info, Object debugDrawer) {
    }
    
    /**
     * Reset solver state.
     */
    public abstract void reset();
    
    /**
     * Get the solver type.
     */
    public abstract int getSolverType();
}
