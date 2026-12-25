/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btGeneric6DofConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btTypedConstraint;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btGeneric6DofConstraint}.
 * 
 * Generic 6 degrees of freedom constraint allowing independent control
 * of linear and angular motion along each axis.
 */
public class btGeneric6DofConstraint extends btTypedConstraint {
    
    // Degree of freedom indices
    public static final int TRANSLATION_X = 0;
    public static final int TRANSLATION_Y = 1;
    public static final int TRANSLATION_Z = 2;
    public static final int ROTATION_X = 3;
    public static final int ROTATION_Y = 4;
    public static final int ROTATION_Z = 5;
    
    // Limit parameters
    protected double[] m_lowerLimit = new double[6];
    protected double[] m_upperLimit = new double[6];
    protected double[] m_currentLimit = new double[6];
    protected int[] m_currentLimitIndex = new int[6];
    
    // Limit softness and bias
    protected double m_limitSoftness = 0.7;
    protected double m_biasFactor = 0.3;
    protected double m_relaxationFactor = 1.0;
    
    // Frames
    protected btTransform m_frameInA = new btTransform();
    protected btTransform m_frameInB = new btTransform();
    
    // Accumulated impulses
    protected double[] m_accImpulse = new double[6];
    protected btVector3 m_correctedVector = new btVector3();
    protected btVector3 m_relPos1CrossPart = new btVector3();
    protected btVector3 m_contactNormal1CrossPart = new btVector3();
    
    // Reference frame
    protected boolean m_useReferenceFrameA = false;
    
    /**
     * Create 6DOF constraint with frames.
     */
    public btGeneric6DofConstraint(btRigidBody rbA, btRigidBody rbB,
                                    btTransform frameInA, btTransform frameInB,
                                    boolean useReferenceFrameA) {
        super(rbA, rbB, D6);
        m_frameInA.set(frameInA);
        m_frameInB.set(frameInB);
        m_useReferenceFrameA = useReferenceFrameA;
        
        // Initialize limits (disabled by default: lower > upper)
        for (int i = 0; i < 6; i++) {
            m_lowerLimit[i] = 1.0;
            m_upperLimit[i] = -1.0;
            m_currentLimit[i] = 0.0;
            m_currentLimitIndex[i] = -1;
            m_accImpulse[i] = 0.0;
        }
    }
    
    /**
     * Set lower linear limit.
     */
    public void setLinearLowerLimit(btVector3 lowerLimit) {
        m_lowerLimit[TRANSLATION_X] = lowerLimit.x();
        m_lowerLimit[TRANSLATION_Y] = lowerLimit.y();
        m_lowerLimit[TRANSLATION_Z] = lowerLimit.z();
    }
    
    /**
     * Set upper linear limit.
     */
    public void setLinearUpperLimit(btVector3 upperLimit) {
        m_upperLimit[TRANSLATION_X] = upperLimit.x();
        m_upperLimit[TRANSLATION_Y] = upperLimit.y();
        m_upperLimit[TRANSLATION_Z] = upperLimit.z();
    }
    
    /**
     * Set lower angular limit.
     */
    public void setAngularLowerLimit(btVector3 lowerLimit) {
        m_lowerLimit[ROTATION_X] = lowerLimit.x();
        m_lowerLimit[ROTATION_Y] = lowerLimit.y();
        m_lowerLimit[ROTATION_Z] = lowerLimit.z();
    }
    
    /**
     * Set upper angular limit.
     */
    public void setAngularUpperLimit(btVector3 upperLimit) {
        m_upperLimit[ROTATION_X] = upperLimit.x();
        m_upperLimit[ROTATION_Y] = upperLimit.y();
        m_upperLimit[ROTATION_Z] = upperLimit.z();
    }
    
    /**
     * Set limit for a specific axis.
     */
    public void setLimit(int axis, double lower, double upper) {
        if (axis >= 0 && axis < 6) {
            m_lowerLimit[axis] = lower;
            m_upperLimit[axis] = upper;
        }
    }
    
    /**
     * Get limit for axis.
     */
    public void getLimit(int axis, double[] lower, double[] upper) {
        if (axis >= 0 && axis < 6) {
            lower[0] = m_lowerLimit[axis];
            upper[0] = m_upperLimit[axis];
        }
    }
    
    /**
     * Set limit softness.
     */
    public void setLimitSoftness(double softness) {
        m_limitSoftness = softness;
    }
    
    /**
     * Set bias factor.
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
    
    /**
     * Get the current constraint angles.
     */
    public btVector3 getConstraintAngles() {
        btTransform trA = m_rbA != null ? m_rbA.getWorldTransform() : new btTransform();
        btTransform trB = m_rbB != null ? m_rbB.getWorldTransform() : new btTransform();
        
        btMatrix3x3 trAInv = trA.getBasis().transpose();
        btMatrix3x3 relRot = new btMatrix3x3();
        relRot.setValue(trAInv);
        relRot.mul(trB.getBasis());
        
        return new btVector3(
            Math.atan2(relRot.getElement(2, 1), relRot.getElement(2, 2)),
            Math.atan2(-relRot.getElement(2, 0), Math.sqrt(relRot.getElement(2, 1) * relRot.getElement(2, 1) + relRot.getElement(2, 2) * relRot.getElement(2, 2))),
            Math.atan2(relRot.getElement(1, 0), relRot.getElement(0, 0))
        );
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
        btTransform frameAWorld = btTransform.mult(transA, m_frameInA);
        btTransform frameBWorld = btTransform.mult(transB, m_frameInB);
        
        // Get constraint axes in world space
        btVector3[] axes = new btVector3[6];
        for (int i = 0; i < 3; i++) {
            axes[i] = frameAWorld.getBasis().getColumn(i); // Linear axes
            axes[i + 3] = frameBWorld.getBasis().getColumn(i); // Angular axes
        }
        
        // Get pivot point
        btVector3 pivotA = frameAWorld.m_origin;
        btVector3 pivotB = frameBWorld.m_origin;
        
        // Calculate relative position
        btVector3 relPos = bodyA.getLinearVelocityAtPoint(pivotA);
        relPos.sub(bodyB.getLinearVelocityAtPoint(pivotB));
        
        // Solve linear constraints
        for (int i = 0; i < 3; i++) {
            if (isLimited(i)) {
                double relativeVelocity = relPos.dot(axes[i]);
                double error = calculatePositionError(i, pivotA, pivotB, axes[i]);
                
                double effectiveMass = getEffectiveMass(bodyA, bodyB, axes[i], pivotA, pivotB);
                
                double lambda = solveLinearAndAngular(error, relativeVelocity, effectiveMass, timeStep, i);
                
                if (lambda != 0) {
                    btVector3 impulse = axes[i].op_mul(lambda);
                    bodyA.applyImpulse(impulse, pivotA);
                    bodyB.applyImpulse(impulse.op_mul(-1), pivotB);
                }
            }
        }
        
        // Calculate relative angular velocity
        btVector3 relAngVel = bodyA.getAngularVelocity().op_sub(bodyB.getAngularVelocity());
        
        // Solve angular constraints
        for (int i = 0; i < 3; i++) {
            int axis = i + 3;
            if (isLimited(axis)) {
                double relativeVelocity = relAngVel.dot(axes[axis]);
                double error = calculateAngularError(axis);
                
                double effectiveMass = getAngularEffectiveMass(bodyA, bodyB, axes[axis]);
                
                double lambda = solveLinearAndAngular(error, relativeVelocity, effectiveMass, timeStep, axis);
                
                if (lambda != 0) {
                    btVector3 impulse = axes[axis].op_mul(lambda);
                    bodyA.applyTorqueImpulse(impulse);
                    bodyB.applyTorqueImpulse(impulse.op_mul(-1));
                }
            }
        }
    }
    
    /**
     * Check if a DOF is limited.
     */
    private boolean isLimited(int dof) {
        return m_upperLimit[dof] >= m_lowerLimit[dof];
    }
    
    /**
     * Calculate linear position error.
     */
    private double calculatePositionError(int dof, btVector3 pivotA, btVector3 pivotB, btVector3 axis) {
        btVector3 relPos = pivotA.op_sub(pivotB);
        double posError = relPos.dot(axis);
        
        // Clamp to limits
        if (posError < m_lowerLimit[dof]) {
            posError -= m_lowerLimit[dof];
        } else if (posError > m_upperLimit[dof]) {
            posError -= m_upperLimit[dof];
        } else {
            posError = 0;
        }
        
        return posError * m_limitSoftness;
    }
    
    /**
     * Calculate angular position error.
     */
    private double calculateAngularError(int dof) {
        btVector3 angles = getConstraintAngles();
        double angle = 0;
        
        switch (dof) {
            case ROTATION_X: angle = angles.x(); break;
            case ROTATION_Y: angle = angles.y(); break;
            case ROTATION_Z: angle = angles.z(); break;
        }
        
        double error = 0;
        if (angle < m_lowerLimit[dof]) {
            error = angle - m_lowerLimit[dof];
        } else if (angle > m_upperLimit[dof]) {
            error = angle - m_upperLimit[dof];
        }
        
        return error * m_limitSoftness;
    }
    
    /**
     * Get effective mass for linear constraint.
     */
    private double getEffectiveMass(btRigidBody bodyA, btRigidBody bodyB, 
                                    btVector3 axis, btVector3 pivotA, btVector3 pivotB) {
        double invMassA = bodyA.getInvMass();
        double invMassB = bodyB.getInvMass();
        
        // Add rotational component to effective mass
        btVector3 posA = pivotA.op_sub(bodyA.getWorldTransform().m_origin);
        btVector3 posB = pivotB.op_sub(bodyB.getWorldTransform().m_origin);
        
        btVector3 axisCrossA = posA.cross(axis);
        btVector3 axisCrossB = posB.cross(axis);
        
        double invInertiaA = 1.0 / bodyA.getInvInertiaTensor().getElement(0, 0);
        double invInertiaB = 1.0 / bodyB.getInvInertiaTensor().getElement(0, 0);
        
        return 1.0 / (invMassA + invMassB + invInertiaA + invInertiaB);
    }
    
    /**
     * Get angular effective mass.
     */
    private double getAngularEffectiveMass(btRigidBody bodyA, btRigidBody bodyB, btVector3 axis) {
        double invInertiaA = 1.0 / bodyA.getInvInertiaTensor().getElement(0, 0);
        double invInertiaB = 1.0 / bodyB.getInvInertiaTensor().getElement(0, 0);
        return 1.0 / (invInertiaA + invInertiaB);
    }
    
    /**
     * Solve for constraint impulse.
     */
    private double solveLinearAndAngular(double error, double relativeVelocity, 
                                         double effectiveMass, double timeStep, int dof) {
        double bias = error * m_biasFactor / timeStep;
        double lambda = -(relativeVelocity + bias + m_relaxationFactor * m_accImpulse[dof]) * effectiveMass;
        
        // Accumulate impulse
        m_accImpulse[dof] += lambda;
        
        // Clamp accumulated impulse
        double maxImpulse = 1000.0;
        m_accImpulse[dof] = Math.max(-maxImpulse, Math.min(maxImpulse, m_accImpulse[dof]));
        
        return lambda;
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
    public btTransform getFrameInA() {
        return m_frameInA;
    }
    
    /**
     * Get the frame in B.
     */
    public btTransform getFrameInB() {
        return m_frameInB;
    }
    
    /**
     * Get accumulated impulse.
     */
    public double[] getAccumulatedImpulse() {
        return m_accImpulse;
    }
}
