/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btFixedConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btTypedConstraint;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btFixedConstraint}.
 * 
 * Fixed constraint that locks all degrees of freedom between two rigid bodies,
 * maintaining a fixed relative position and orientation.
 */
public class btFixedConstraint extends btTypedConstraint {
    
    // Frames
    protected btTransform m_rbAFrame = new btTransform();
    protected btTransform m_rbBFrame = new btTransform();
    
    // Accumulated impulses for warm starting
    protected double[] m_accImpulse = new double[6];
    protected btVector3 m_linearDiff = new btVector3();
    protected btVector3 m_angularDiff = new btVector3();
    
    // Parameters
    protected double m_biasFactor = 0.3;
    protected double m_relaxationFactor = 1.0;
    
    /**
     * Create fixed constraint between two rigid bodies.
     */
    public btFixedConstraint(btRigidBody rbA, btRigidBody rbB,
                             btTransform frameInA, btTransform frameInB) {
        super(rbA, rbB, FIXED);
        m_rbAFrame.set(frameInA);
        m_rbBFrame.set(frameInB);
        
        // Initialize accumulated impulses
        for (int i = 0; i < 6; i++) {
            m_accImpulse[i] = 0.0;
        }
    }
    
    /**
     * Set the constraint frames.
     */
    public void setFrames(btTransform frameInA, btTransform frameInB) {
        m_rbAFrame.set(frameInA);
        m_rbBFrame.set(frameInB);
    }
    
    /**
     * Set bias factor for position correction.
     */
    public void setBiasFactor(double bias) {
        m_biasFactor = bias;
    }
    
    /**
     * Set relaxation factor.
     */
    public void setRelaxationFactor(double factor) {
        m_relaxationFactor = factor;
    }
    
    @Override
    public void solveConstraint(double timeStep) {
        if (m_rbA == null || m_rbB == null) return;

        btRigidBody bodyA = m_rbA;
        btRigidBody bodyB = m_rbB;

        // Get world transforms
        btTransform transA = bodyA.getWorldTransform();
        btTransform transB = bodyB.getWorldTransform();

        // Transform frames to world space
        btTransform frameAWorld = btTransform.mult(transA, m_rbAFrame);
        btTransform frameBWorld = btTransform.mult(transB, m_rbBFrame);

        // Calculate position error (difference between frames)
        btVector3 posError = frameBWorld.m_origin.op_sub(frameAWorld.m_origin);

        // Calculate orientation error
        btMatrix3x3 relRot = new btMatrix3x3(frameBWorld.m_basis);
        relRot.mulLeft(frameAWorld.m_basis.transpose());
        btQuaternion qRel = new btQuaternion();
        relRot.getRotation(qRel);

        // Extract axis-angle from quaternion
        double qLen = Math.sqrt(qRel.x() * qRel.x() + qRel.y() * qRel.y() +
                               qRel.z() * qRel.z() + qRel.w() * qRel.w());
        double scale = qLen > 1e-6 ? 2.0 * Math.acos(Math.min(1.0, qRel.w())) / qLen : 0.0;
        btVector3 angularError = new btVector3(qRel.x() * scale, qRel.y() * scale, qRel.z() * scale);

        // Get pivot point
        btVector3 pivotA = frameAWorld.getOrigin();
        btVector3 pivotB = frameBWorld.getOrigin();

        // Get constraint axes
        btVector3[] linearAxes = new btVector3[] {
            new btVector3(1, 0, 0),
            new btVector3(0, 1, 0),
            new btVector3(0, 0, 1)
        };
        btVector3[] angularAxes = new btVector3[] {
            new btVector3(1, 0, 0),
            new btVector3(0, 1, 0),
            new btVector3(0, 0, 1)
        };

        // Get relative velocity
        btVector3 linVelA = bodyA.getLinearVelocityAtPoint(pivotA);
        btVector3 linVelB = bodyB.getLinearVelocityAtPoint(pivotB);
        btVector3 relLinVel = linVelA.op_sub(linVelB);

        btVector3 relAngVel = bodyA.getAngularVelocity().op_sub(bodyB.getAngularVelocity());

        // Solve linear constraints
        for (int i = 0; i < 3; i++) {
            btVector3 axis = linearAxes[i];

            double relVel = relLinVel.dot(axis);
            double error = posError.dot(axis);

            double effectiveMass = getEffectiveMass(bodyA, bodyB, axis, pivotA, pivotB);

            // Solve constraint
            double bias = error * m_biasFactor / timeStep;
            double lambda = -(relVel + bias + m_accImpulse[i] * m_relaxationFactor) * effectiveMass;

            m_accImpulse[i] += lambda;

            if (lambda != 0) {
                btVector3 impulse = axis.op_mul(lambda);
                bodyA.applyImpulse(impulse, pivotA);
                bodyB.applyImpulse(impulse.op_mul(-1), pivotB);
            }
        }

        // Solve angular constraints
        for (int i = 0; i < 3; i++) {
            btVector3 axis = angularAxes[i];

            double relAngVelAlongAxis = relAngVel.dot(axis);
            double error = angularError.dot(axis);

            double effectiveMass = getAngularEffectiveMass(bodyA, bodyB, axis);

            // Solve constraint
            double bias = error * m_biasFactor / timeStep;
            double lambda = -(relAngVelAlongAxis + bias + m_accImpulse[3 + i] * m_relaxationFactor) * effectiveMass;

            m_accImpulse[3 + i] += lambda;

            if (lambda != 0) {
                btVector3 torque = axis.op_mul(lambda);
                bodyA.applyTorqueImpulse(torque);
                bodyB.applyTorqueImpulse(torque.op_mul(-1));
            }
        }
    }

    /**
     * Get effective mass for linear constraint.
     */
    private double getEffectiveMass(btRigidBody bodyA, btRigidBody bodyB,
                                    btVector3 axis, btVector3 pivotA, btVector3 pivotB) {
        double invMassA = bodyA.m_invMass;
        double invMassB = bodyB.m_invMass;

        // Add rotational component
        btVector3 posA = pivotA.op_sub(bodyA.getWorldTransform().getOrigin());
        btVector3 posB = pivotB.op_sub(bodyB.getWorldTransform().getOrigin());

        // ★ V2: assign the result of the static `cross` factory.
        btVector3 axisCrossA = btVector3.cross(posA, axis);
        btVector3 axisCrossB = btVector3.cross(posB, axis);

        double invInertiaA = bodyA.getInvInertiaTensor().determinant();
        double invInertiaB = bodyB.getInvInertiaTensor().determinant();

        return 1.0 / Math.max(invMassA + invMassB + invInertiaA + invInertiaB, 1e-10);
    }

    /**
     * Get angular effective mass.
     */
    private double getAngularEffectiveMass(btRigidBody bodyA, btRigidBody bodyB, btVector3 axis) {
        double invInertiaA = bodyA.getInvInertiaTensor().determinant();
        double invInertiaB = bodyB.getInvInertiaTensor().determinant();
        return 1.0 / Math.max(invInertiaA + invInertiaB, 1e-10);
    }
    
    @Override
    public void buildJacobian() {
        // Build constraint Jacobian
    }
    
    @Override
    public void applyImpulse() {
        // Legacy method - solveConstraint is preferred
    }
    
    /**
     * Get the frame in A.
     */
    public btTransform getAFrame() {
        return m_rbAFrame;
    }
    
    /**
     * Get the frame in B.
     */
    public btTransform getBFrame() {
        return m_rbBFrame;
    }
    
    /**
     * Get accumulated impulse.
     */
    public double[] getAccumulatedImpulse() {
        return m_accImpulse;
    }
}
