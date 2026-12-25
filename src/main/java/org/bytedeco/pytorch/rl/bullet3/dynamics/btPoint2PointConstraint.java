/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btPoint2PointConstraint}.
 * Constrains a single world-space point to coincide between two bodies.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's point-to-point constraint.
 * Holds a pivot in each body's local frame and ensures the world-space
 * pivot points stay coincident.
 */
public final class btPoint2PointConstraint extends btTypedConstraint {

    private final btVector3 m_pivotA_world = new btVector3();
    private final btVector3 m_pivotB_world = new btVector3();
    private final btVector3 m_impulse = new btVector3();

    public btPoint2PointConstraint(btRigidBody rbA, btRigidBody rbB,
                                   btVector3 pivotInA, btVector3 pivotInB) {
        super(rbA, rbB, POINT_TO_POINT);
        m_frameInA.setOrigin(pivotInA);
        m_frameInB.setOrigin(pivotInB);
    }

    @Override
    public void applyImpulse() {
        m_pivotA_world.setValue(getPivotInA());
        m_pivotB_world.setValue(getPivotInB());
        btVector3 d = new btVector3(m_pivotB_world).sub(m_pivotA_world);
        double bias = 0.20;
        btVector3 desired = new btVector3(d).mul(1.0 + bias);
        if (m_rbA != null && m_rbA.m_invMass > 0) {
            m_rbA.applyCentralForce(new btVector3(desired).mul(-m_rbA.m_invMass * 200));
            // Cancel A's relative velocity along d
            double vn = m_rbA.m_linearVelocity.dot(d);
            if (vn > 0) m_rbA.m_linearVelocity.sub(new btVector3(d).mul(vn));
        }
        if (m_rbB != null && m_rbB.m_invMass > 0) {
            m_rbB.applyCentralForce(new btVector3(desired).mul(m_rbB.m_invMass * 200));
            double vn = m_rbB.m_linearVelocity.dot(d);
            if (vn < 0) m_rbB.m_linearVelocity.sub(new btVector3(d).mul(vn));
        }
        m_impulse.setValue(desired);
        m_appliedImpulse += desired.length();
    }
}