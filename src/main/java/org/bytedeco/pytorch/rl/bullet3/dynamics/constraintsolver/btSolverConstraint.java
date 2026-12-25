/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSolverConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btSolverConstraint}.
 */
public class btSolverConstraint {
    
    public btSolverConstraint() {
    }
    
    // Body pointers (solver body indices)
    public int m_solverBodyIdA;
    public int m_solverBodyIdB;
    
    // Constraint or contact info
    public double m_appliedImpulse = 0.0;
    public double m_appliedPushImpulse = 0.0;
    public double m_acfm = 0.0;  // Angular constant force mixing?
    public double m_damping = 1.0;
    public double m_contactForceMixing = 0.0;  // CFM
    public double m_friction = 0.3;
    public double m_normalEnv = 0.0;
    public double m_jacDiagABInv = 0.0;
    public double m_rhs = 0.0;

    /**
     * The **target** relative velocity along {@link #m_contactNormal}.
     *
     * <p>★ V2: for a contact row this is the Baumgarte bias plus the
     * restitution term; the solver drives the relative normal velocity to
     * this value.</p>
     */
    public double m_targetVelocity = 0.0;

    /**
     * The relative velocity along {@link #m_contactNormal} at the beginning
     * of the solve.
     *
     * <p>★ V2: the target impulse is
     * {@code λ* = (target − m_relVel0) · m_jacDiagABInv}; the iteration then
     * only applies the increment {@code Δλ = λ* − λ_applied}.</p>
     */
    public double m_relVel0 = 0.0;
    public double m_lowerLimit = 0.0;
    public double m_upperLimit = 0.0;
    public double m_rhsPenetration = 0.0;
    
    // Contact normal
    public final btVector3 m_relpos1CrossNormal = new btVector3();
    public final btVector3 m_contactNormal = new btVector3();

    // ★ V2: index of the normal constraint that this (friction) constraint
    // is paired with.  The Coulomb friction bound `μ·λ_n` needs the
    // accumulated normal impulse of the *same* contact point.
    public int m_linkedNormalConstraint = -1;

    // ★ V2: the tangent direction of a friction constraint (the "contact
    // normal" of a friction row is the tangent vector).
    public final btVector3 m_tangentDirection = new btVector3();
    
    // Relative positions
    public final btVector3 m_relpos1 = new btVector3();
    public final btVector3 m_relpos2 = new btVector3();
    
    // Angular constraint components
    public final btVector3 m_angularComponentA = new btVector3();
    public final btVector3 m_angularComponentB = new btVector3();
    
    // For friction constraints
    public final btVector3 m_frictionAnchor = new btVector3();
    public final btVector3[] m_frictionConstraint = new btVector3[2];
    public final double[] m_frictionArr = new double[2];
    
    // Get Jacobi diagonal inverse
    public double getJacDiagABInv() {
        return m_jacDiagABInv;
    }
    
    public void setJacDiagABInv(double value) {
        m_jacDiagABInv = value;
    }
}
