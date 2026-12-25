/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSolverBody}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btSolverBody}.
 * 
 * Represents a body in the constraint solver.
 */
public class btSolverBody {
    
    public btSolverBody() {
    }

    /**
     * The collision object this solver body stands for.
     *
     * <p>★ P0-7: the solver needs to map a contact manifold back to the
     * solver body it belongs to; without this back-pointer the conversion
     * step could not resolve the body indices.</p>
     */
    public Object m_collisionObject = null;

    // Position
    public btVector3 m_worldTransform = new btVector3();
    public btVector3 m_position = new btVector3();  // Same as worldTransform origin
    
    // Velocity
    public btVector3 m_linearVelocity = new btVector3();
    public btVector3 m_angularVelocity = new btVector3();
    
    // Inverse mass
    public double m_invMass = 0.0;

    /**
     * The inverse inertia tensor in world space.
     *
     * <p>★ V2: the solver needs the *real* inverse inertia of the body to
     * compute the angular part of the effective mass
     * {@code n·((I⁻¹(r×n))×r)}.  The previous implementation approximated
     * it with a spherical formula derived from the lever-arm length, which
     * produced an angular term larger than the linear mass — the effective
     * mass became negative and every contact/friction row was silently
     * dropped ({@code if (k <= 1e-12) continue;}).  That is why the solver
     * "did nothing".</p>
     */
    public final org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3 m_invInertiaTensorWorld =
            new org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3();

    /** The angular velocity of the body (kept in sync with the rigid body). */
    // (m_angularVelocity already exists above.)
    
    // Padding for SIMD alignment
    public double m_padding;
    
    // Accumulated forces
    public final btVector3 m_externalForceImpulse = new btVector3();
    public final btVector3 m_torqueImpulse = new btVector3();
    
    // Cached transform (internal use)
    public final btVector3 m_deltaLinearVelocity = new btVector3();
    public final btVector3 m_deltaAngularVelocity = new btVector3();
    public final btVector3 m_angularFactor = new btVector3(1, 1, 1);
    public final btVector3 m_linearFactor = new btVector3(1, 1, 1);
    
    // For sleeping
    public double m_deactivationTime = 0.0;
    public double m_activityTime = 0.0;
    public boolean m_islandTag = false;
    public int m_companionId = 0;
    public double m_friction = 0.5;
    public double m_restitution = 0.0;
    public int m_contactSolverType = 0;
    public boolean m_enable2dFriction = false;
    public boolean m_disableCollisionsBetweenLinkedBodies = false;
    
    // Internal method to apply impulse
    public void applyImpulse(btVector3 impulse, double inverseMass) {
        if (inverseMass > 0) {
            m_deltaLinearVelocity.add(new btVector3(impulse).mul(inverseMass));
        }
    }
    
    // Internal method to apply angular impulse
    public void applyAngularImpulse(btVector3 impulse, double inverseInertiaDiag) {
        if (inverseInertiaDiag > 0) {
            m_deltaAngularVelocity.add(new btVector3(impulse).mul(inverseInertiaDiag));
        }
    }
    
    // Write back velocity
    public void writebackVelocity() {
        m_linearVelocity.add(m_deltaLinearVelocity);
        m_angularVelocity.add(m_deltaAngularVelocity);
        m_deltaLinearVelocity.setZero();
        m_deltaAngularVelocity.setZero();
    }
    
    // Write back velocity with clamping
    public void writebackVelocity(double timeStep) {
        writebackVelocity();
    }
    
    // Get velocity factor
    public double getVelocityFactor() {
        return 1.0;
    }
}
