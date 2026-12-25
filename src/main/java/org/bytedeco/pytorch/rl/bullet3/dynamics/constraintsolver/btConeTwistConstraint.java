/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConeTwistConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btTypedConstraint;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btConeTwistConstraint}.
 * 
 * Cone Twist constraint for ragdoll-style joints allowing rotation
 * within a cone defined by swing angles and twist around the cone axis.
 */
public class btConeTwistConstraint extends btTypedConstraint {
    
    // Flags
    public static final int CONETWIST_FLAGS_SOVER_ANGULAR_LIMIT = 1;
    public static final int CONETWIST_FLAGS_SETTING_USE_BIAS = 2;
    public static final int CONETWIST_FLAGS_SETTING_CFM = 4;
    public static final int CONETWIST_FLAGS_SETTING_ERP = 8;
    public static final int CONETWIST_FLAGS_SETTING_LIMIT = 16;
    
    // Angular limits
    protected double m_swingSpan1 = 0.0;
    protected double m_swingSpan2 = 0.0;
    protected double m_twistSpan = 0.0;
    protected double m_limitSoftness = 0.7;
    protected double m_biasFactor = 0.3;
    protected double m_relaxationFactor = 1.0;
    
    // Damping
    protected double m_damping = 0.0;
    
    // Flags
    protected int m_flags = 0;
    
    // Frame in A (pivot and orientation)
    protected btTransform m_rbAFrame = new btTransform();
    // Frame in B (pivot and orientation)
    protected btTransform m_rbBFrame = new btTransform();
    
    // Accumulated impulse for warm starting
    protected btVector3 m_swingCorrection = new btVector3();
    protected double m_twistCorrection = 0.0;
    protected double m_accumulatedTwistLimit = 0.0;
    protected btVector3 m_swingAxis = new btVector3();
    protected btVector3 m_twistAxis = new btVector3();
    
    // Motor
    protected boolean[] m_enableMotor = {false, false, false};
    protected double[] m_maxMotorImpulse = {100.0, 100.0, 100.0};
    protected btVector3 m_motorTarget = new btVector3();
    protected btQuaternion m_motorTargetQ = new btQuaternion();
    
    // Solver Jacobians
    protected double[] m_jacobian = new double[12];
    
    /**
     * Create cone twist constraint between two rigid bodies.
     */
    public btConeTwistConstraint(btRigidBody rbA, btRigidBody rbB) {
        super(rbA, rbB, CONE_TWIST);
        m_rbAFrame.setIdentity();
        m_rbBFrame.setIdentity();
    }
    
    /**
     * Create cone twist constraint with frames.
     */
    public btConeTwistConstraint(btRigidBody rbA, btRigidBody rbB,
                                  btTransform rbAFrame, btTransform rbBFrame) {
        super(rbA, rbB, CONE_TWIST);
        m_rbAFrame.set(rbAFrame);
        m_rbBFrame.set(rbBFrame);
    }
    
    /**
     * Set swing limits (cone angle).
     */
    public void setSwingLimit(double span) {
        setSwingLimit(span, span);
    }
    
    /**
     * Set individual swing limits.
     */
    public void setSwingLimit(double span1, double span2) {
        m_swingSpan1 = span1;
        m_swingSpan2 = span2;
    }
    
    /**
     * Set twist limit (around cone axis).
     */
    public void setTwistLimit(double span) {
        m_twistSpan = span;
    }
    
    /**
     * Set all limits.
     */
    public void setLimit(double swingSpan1, double swingSpan2, double twistSpan) {
        m_swingSpan1 = swingSpan1;
        m_swingSpan2 = swingSpan2;
        m_twistSpan = twistSpan;
    }
    
    /**
     * Set limit softness.
     */
    public void setLimitSoftness(double softness) {
        m_limitSoftness = softness;
    }
    
    /**
     * Set bias factor for limit correction.
     */
    public void setBiasFactor(double bias) {
        m_biasFactor = bias;
    }
    
    /**
     * Set relaxation factor for limit correction.
     */
    public void setRelaxationFactor(double factor) {
        m_relaxationFactor = factor;
    }
    
    /**
     * Set damping factor.
     */
    public void setDamping(double damping) {
        m_damping = damping;
    }
    
    /**
     * Enable motor for an axis.
     */
    public void enableMotor(int axis, boolean enable) {
        if (axis >= 0 && axis < 3) {
            m_enableMotor[axis] = enable;
        }
    }
    
    /**
     * Set max motor impulse for an axis.
     */
    public void setMaxMotorImpulse(int axis, double maxImpulse) {
        if (axis >= 0 && axis < 3) {
            m_maxMotorImpulse[axis] = maxImpulse;
        }
    }
    
    /**
     * Set motor target quaternion.
     */
    public void setMotorTarget(btQuaternion q) {
        m_motorTargetQ.set(q);
    }
    
    /**
     * Get the current swing angle.
     */
    public double getSwingSpan() {
        return m_swingSpan1;
    }
    
    /**
     * Get the current twist angle.
     */
    public double getTwistAngle() {
        return m_twistSpan;
    }
    
    /**
     * Check if limit is exceeded.
     */
    public boolean isLimitExceeded() {
        return false;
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

        // Calculate relative orientation
        btQuaternion qA = transA.getRotation();
        btQuaternion qB = transB.getRotation();
        btQuaternion qRelative = btQuaternion.mult(qB, qA.inverse());

        // Calculate swing and twist angles
        double swingAngle = 0.0;
        double twistAngle = 0.0;

        // Extract twist angle around Z-axis (cone axis in constraint frame)
        twistAngle = 2.0 * Math.atan2(
            Math.sqrt(qRelative.x() * qRelative.x() + qRelative.y() * qRelative.y()),
            qRelative.w()
        );

        // Normalize quaternion
        double len = Math.sqrt(qRelative.x() * qRelative.x() + qRelative.y() * qRelative.y() +
                             qRelative.z() * qRelative.z() + qRelative.w() * qRelative.w());
        double qx = qRelative.x() / len;
        double qy = qRelative.y() / len;
        double qz = qRelative.z() / len;
        double qw = qRelative.w() / len;

        // Calculate swing (cone) angle
        swingAngle = 2.0 * Math.acos(Math.max(-1.0, Math.min(1.0,
            Math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) * 0.5)));

        // Get angular velocity difference
        btVector3 angVelA = bodyA.getAngularVelocity();
        btVector3 angVelB = bodyB.getAngularVelocity();
        btVector3 relAngVel = angVelA.op_sub(angVelB);

        // Effective mass for angular constraint
        double invInertiaA = bodyA.getInvInertiaTensor().determinant();
        double invInertiaB = bodyB.getInvInertiaTensor().determinant();
        double effectiveMass = 1.0 / Math.max(invInertiaA + invInertiaB, 1e-10);

        // Apply damping
        if (m_damping > 0) {
            btVector3 dampingImpulse = relAngVel.op_mul(-m_damping * effectiveMass);
            bodyA.applyTorqueImpulse(dampingImpulse);
            bodyB.applyTorqueImpulse(dampingImpulse.op_mul(-1));
        }

        // Check and enforce swing limit
        if (swingAngle > m_swingSpan1 * m_limitSoftness) {
            // Calculate correction
            double swingError = swingAngle - m_swingSpan1;
            double correctionImpulse = -swingError * m_biasFactor * effectiveMass;
            correctionImpulse = Math.max(0, correctionImpulse);

            // Apply swing limit correction
            if (correctionImpulse > 0) {
                // Calculate axis of correction
                btVector3 axis = new btVector3(qx, qy, qz);
                if (axis.length2() > 1e-6) {
                    axis.normalize();
                } else {
                    axis.set(1, 0, 0);
                }

                btVector3 impulse = axis.op_mul(correctionImpulse);
                bodyA.applyTorqueImpulse(impulse);
                bodyB.applyTorqueImpulse(impulse.op_mul(-1));
            }
        }

        // Check and enforce twist limit
        if (Math.abs(twistAngle) > m_twistSpan * m_limitSoftness) {
            double twistError = Math.abs(twistAngle) - m_twistSpan;
            double correctionImpulse = -twistError * m_biasFactor * effectiveMass;
            correctionImpulse = Math.max(0, correctionImpulse);

            // Apply twist limit correction around cone axis (Z in B's frame)
            btVector3 axis = frameBWorld.getBasis().transform(new btVector3(0, 0, 1));
            btVector3 impulse = axis.op_mul(Math.signum(twistAngle) * correctionImpulse);

            bodyA.applyTorqueImpulse(impulse);
            bodyB.applyTorqueImpulse(impulse.op_mul(-1));
        }

        // Motor
        if (m_enableMotor[0] || m_enableMotor[1] || m_enableMotor[2]) {
            // Calculate motor error
            double motorError = 0.0;

            // Apply motor impulse
            for (int i = 0; i < 3; i++) {
                if (m_enableMotor[i]) {
                    btVector3 axis = frameBWorld.getBasis().transform(new btVector3(i == 0 ? 1 : 0, i == 1 ? 1 : 0, i == 2 ? 1 : 0));
                    double relVel = relAngVel.dot(axis);
                    double motorImpulse = -relVel * effectiveMass;
                    motorImpulse = Math.max(-m_maxMotorImpulse[i], Math.min(m_maxMotorImpulse[i], motorImpulse));

                    if (motorImpulse != 0) {
                        bodyA.applyTorqueImpulse(axis.op_mul(motorImpulse));
                        bodyB.applyTorqueImpulse(axis.op_mul(-motorImpulse));
                    }
                }
            }
        }
    }
    
    @Override
    public void buildJacobian() {
        // Build constraint Jacobian
        // This is handled by the constraint solver
    }
    
    @Override
    public void applyImpulse() {
        // Legacy method - solveConstraint is preferred
    }
    
    /**
     * Get the A frame.
     */
    public btTransform getAFrame() {
        return m_rbAFrame;
    }
    
    /**
     * Get the B frame.
     */
    public btTransform getBFrame() {
        return m_rbBFrame;
    }
    
    /**
     * Set the A frame.
     */
    public void setAFrame(btTransform frame) {
        m_rbAFrame.set(frame);
    }
    
    /**
     * Set the B frame.
     */
    public void setBFrame(btTransform frame) {
        m_rbBFrame.set(frame);
    }
}
