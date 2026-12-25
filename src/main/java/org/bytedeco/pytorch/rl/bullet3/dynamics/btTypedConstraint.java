/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btTypedConstraint} base class.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btTypedConstraint}.
 */
public abstract class btTypedConstraint {

    public static final int POINT_TO_POINT = 1;
    public static final int HINGE = 2;
    public static final int CONE_TWIST = 3;
    public static final int FIXED = 4;
    public static final int D6 = 5;
    public static final int SLIDER = 6;

    public final btRigidBody m_rbA;
    public final btRigidBody m_rbB;
    public final btTransform m_frameInA = new btTransform();
    public final btTransform m_frameInB = new btTransform();
    public double m_appliedImpulse;
    public int m_type;

    public btTypedConstraint(btRigidBody rbA, btRigidBody rbB, int type) {
        m_rbA = rbA;
        m_rbB = rbB;
        m_type = type;
    }

    /** Get the pivot point in world space (in A's frame). */
    public btVector3 getPivotInA() {
        return m_rbA.m_worldTransform.transform(m_frameInA.m_origin);
    }

    /** Get the pivot point in world space (in B's frame). */
    public btVector3 getPivotInB() {
        return m_rbB.m_worldTransform.transform(m_frameInB.m_origin);
    }

    /** Apply an impulse at the constraint to push the bodies toward
     *  satisfying it. Subclasses define the actual constraint equations. */
    public abstract void applyImpulse();
    
    /**
     * Build the constraint Jacobian.
     */
    public void buildJacobian() {
    }
    
    /**
     * Solve the constraint.
     */
    public void solveConstraint(double timeStep) {
    }
}