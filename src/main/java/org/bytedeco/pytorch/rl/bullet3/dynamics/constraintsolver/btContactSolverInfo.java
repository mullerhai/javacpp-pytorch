/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btContactSolverInfo}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

/**
 * Pure-Java port of Bullet3's {@code btContactSolverInfo}.
 */
public class btContactSolverInfo {
    
    // Solver modes
    public static final int SOLVER_RANDMIZE_ORDER = 1;
    public static final int SOLVER_FRICTION_SEPARATE = 2;
    public static final int SOLVER_USE_WARMSTARTING = 4;
    public static final int SOLVER_USE_2_FRICTION_DIRECTIONS = 16;
    public static final int SOLVER_ENABLE_FRICTION_DIRECTION_CACHING = 32;
    public static final int SOLVER_DISABLE_VELOCITY_DEPENDENT_FRICTION_DIRECTION = 64;
    public static final int SOLVER_CACHE_FRIENDLY = 128;
    public static final int SOLVER_SIMD = 256;
    public static final int SOLVER_INTERLEAVE_CONTACT_AND_FRICTION_CONSTRAINTS = 512;
    public static final int SOLVER_ALLOW_ZERO_LENGTH_FRICTION_DIRECTIONS = 1024;
    public static final int SOLVER_DISABLE_IMPLICIT_CONE_FRICTION = 2048;
    public static final int SOLVER_USE_ARTICULATED_WARMSTARTING = 4096;
    
    public double m_tau = 0.6;
    public double m_damping = 1.0;
    public double m_friction = 0.3;
    public double m_timeStep = 1.0 / 60.0;
    public double m_restitution = 0.0;
    public int m_numIterations = 10;
    public double m_maxErrorReduction = 20.0;
    public double m_sor = 1.0;  // Successive over-relaxation
    public double m_erp = 0.2;  // Error reduction for non-contact constraints
    public double m_erp2 = 0.2;  // Error reduction for contact constraints
    public double m_deformable_erp = 0.06;
    public double m_deformable_cfm = 0.01;
    public double m_deformable_maxErrorReduction = 0.1;
    public double m_globalCfm = 0.0;  // Constraint force mixing
    public double m_frictionERP = 0.2;
    public double m_frictionCFM = 0.0;
    public boolean m_splitImpulse = true;
    public double m_splitImpulsePenetrationThreshold = -0.04;
    public double m_splitImpulseTurnErp = 0.1;
    public double m_linearSlop = 0.0;
    public double m_warmstartingFactor = 0.85;
    public double m_articulatedWarmstartingFactor = 0.85;
    public int m_solverMode = SOLVER_USE_WARMSTARTING | SOLVER_SIMD;
    public int m_restingContactRestitutionThreshold = 2;
    public int m_minimumSolverBatchSize = 128;
    public double m_maxGyroscopicForce = 100.0;
    public double m_singleAxisRollingFrictionThreshold = 1e30;
    public double m_leastSquaresResidualThreshold = 0.0;
    public double m_restitutionVelocityThreshold = 0.2;
    public boolean m_jointFeedbackInWorldSpace = false;
    public boolean m_jointFeedbackInJointFrame = false;
    public int m_reportSolverAnalytics = 0;
    public int m_numNonContactInnerIterations = 1;
    
    public btContactSolverInfo() {
    }
    
    public btContactSolverInfo(double timeStep) {
        m_timeStep = timeStep;
    }
}
