/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSliderConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btTypedConstraint;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btSliderConstraint}.
 * 
 * Slider (prismatic) constraint allowing relative translation along
 * one axis and rotation around that axis.
 */
public class btSliderConstraint extends btTypedConstraint {
    
    // Flags
    public static final int BT_SLIDER_FLAGS_CFM_DIR = 1;
    public static final int BT_SLIDER_FLAGS_CFM_ANG = 2;
    public static final int BT_SLIDER_FLAGS_CFM_LIN = 4;
    public static final int BT_SLIDER_FLAGS_ERP_DIR = 8;
    public static final int BT_SLIDER_FLAGS_ERP_ANG = 16;
    public static final int BT_SLIDER_FLAGS_ERP_LIN = 32;
    
    // Frames
    protected btTransform m_frameInA = new btTransform();
    protected btTransform m_frameInB = new btTransform();
    
    // Limits
    protected double m_lowerLinLimit = 1.0;
    protected double m_upperLinLimit = -1.0;
    protected double m_lowerAngLimit = 0.0;
    protected double m_upperAngLimit = 0.0;
    
    // Softness parameters
    protected double m_softnessDirLin = 0.7;
    protected double m_softnessDirAng = 0.7;
    protected double m_restitutionDirLin = 0.0;
    protected double m_restitutionDirAng = 0.0;
    protected double m_softnessLimLin = 0.7;
    protected double m_softnessLimAng = 0.7;
    protected double m_restitutionLimLin = 0.0;
    protected double m_restitutionLimAng = 0.0;
    protected double m_softnessOrthoLin = 0.7;
    protected double m_softnessOrthoAng = 0.7;
    protected double m_restitutionOrthoLin = 0.0;
    protected double m_restitutionOrthoAng = 0.0;
    
    // Damping
    protected double m_dampingDirLin = 0.0;
    protected double m_dampingDirAng = 0.0;
    protected double m_dampingLimLin = 0.0;
    protected double m_dampingLimAng = 0.0;
    protected double m_dampingOrthoLin = 0.0;
    protected double m_dampingOrthoAng = 0.0;
    
    // Accumulated impulses
    protected double[] m_accumulatedImpulse = {0.0, 0.0, 0.0, 0.0};
    
    // Reference frame
    protected boolean m_useReferenceFrameA = false;
    
    // Solver data
    protected int m_flags = 0;
    
    /**
     * Create slider constraint.
     */
    public btSliderConstraint(btRigidBody rbA, btRigidBody rbB,
                             btTransform frameInA, btTransform frameInB,
                             boolean useReferenceFrameA) {
        super(rbA, rbB, SLIDER);
        m_frameInA.set(frameInA);
        m_frameInB.set(frameInB);
        m_useReferenceFrameA = useReferenceFrameA;
    }
    
    /**
     * Set linear limits.
     */
    public void setLinearLimit(double lower, double upper) {
        m_lowerLinLimit = lower;
        m_upperLinLimit = upper;
    }
    
    /**
     * Set angular limits.
     */
    public void setAngularLimit(double lower, double upper) {
        m_lowerAngLimit = lower;
        m_upperAngLimit = upper;
    }
    
    /**
     * Set softness parameters.
     */
    public void setSoftness(double softness) {
        m_softnessDirLin = softness;
        m_softnessDirAng = softness;
        m_softnessLimLin = softness;
        m_softnessLimAng = softness;
        m_softnessOrthoLin = softness;
        m_softnessOrthoAng = softness;
    }
    
    /**
     * Set damping.
     */
    public void setDamping(double damping) {
        m_dampingDirLin = damping;
        m_dampingDirAng = damping;
    }
    
    /**
     * Get current slider position along the axis.
     */
    public double getSliderPosition() {
        if (m_rbA == null || m_rbB == null) return 0.0;
        
        btTransform transA = m_rbA.getWorldTransform();
        btTransform transB = m_rbB.getWorldTransform();
        
        // Get axis in world space
        btVector3 sliderAxis = m_frameInA.getBasis().getColumn(0);
        sliderAxis = transA.getBasis().transform(sliderAxis);
        
        // Calculate projection
        btVector3 relPos = transB.m_origin.op_sub(transA.m_origin);
        return relPos.dot(sliderAxis);
    }
    
    /**
     * Get current slider angle around the axis.
     */
    public double getSliderAngle() {
        if (m_rbA == null || m_rbB == null) return 0.0;
        
        btMatrix3x3 basisB = m_rbB.getWorldTransform().getBasis();
        btMatrix3x3 basisAInv = m_rbA.getWorldTransform().getBasis().transpose();
        btMatrix3x3 relRot = new btMatrix3x3();
        relRot.setValue(basisAInv);
        relRot.mul(basisB);
        
        // Extract angle around X axis (slider axis)
        return Math.atan2(relRot.getElement(1, 2), relRot.getElement(2, 2));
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
        
        // Get slider axis (X axis in constraint frame)
        btVector3 sliderAxis = frameAWorld.getBasis().getColumn(0);
        
        // Get pivot points
        btVector3 pivotA = frameAWorld.m_origin;
        btVector3 pivotB = frameBWorld.m_origin;
        
        // Get relative velocity
        btVector3 linVelA = bodyA.getLinearVelocityAtPoint(pivotA);
        btVector3 linVelB = bodyB.getLinearVelocityAtPoint(pivotB);
        btVector3 relVel = linVelA.op_sub(linVelB);
        
        // Get angular velocity
        btVector3 angVelA = bodyA.getAngularVelocity();
        btVector3 angVelB = bodyB.getAngularVelocity();
        btVector3 relAngVel = angVelA.op_sub(angVelB);
        
        // Solve linear constraint along slider axis
        {
            double relVelAlongAxis = relVel.dot(sliderAxis);
            
            // Calculate position error
            btVector3 relPos = pivotB.op_sub(pivotA);
            double posError = relPos.dot(sliderAxis);
            
            // Check limits
            boolean limitActive = m_upperLinLimit >= m_lowerLinLimit;
            if (limitActive) {
                if (posError < m_lowerLinLimit) {
                    posError -= m_lowerLinLimit;
                } else if (posError > m_upperLinLimit) {
                    posError -= m_upperLinLimit;
                } else {
                    posError = 0;
                }
            }
            
            // Effective mass
            double effectiveMass = getEffectiveMass(bodyA, bodyB, sliderAxis, pivotA, pivotB);
            
            // Solve
            double bias = posError * m_softnessLimLin / timeStep;
            double lambda = -(relVelAlongAxis + bias + m_accumulatedImpulse[0] * m_softnessDirLin) * effectiveMass;
            
            m_accumulatedImpulse[0] += lambda;
            
            if (lambda != 0) {
                btVector3 impulse = sliderAxis.op_mul(lambda);
                bodyA.applyImpulse(impulse, pivotA);
                bodyB.applyImpulse(impulse.op_mul(-1), pivotB);
            }
        }
        
        // Solve angular constraint around slider axis
        {
            double relAngVelAlongAxis = relAngVel.dot(sliderAxis);
            
            // Calculate angular error
            double angleError = getSliderAngle();
            
            // Check limits
            boolean limitActive = m_upperAngLimit >= m_lowerAngLimit;
            if (limitActive) {
                if (angleError < m_lowerAngLimit) {
                    angleError -= m_lowerAngLimit;
                } else if (angleError > m_upperAngLimit) {
                    angleError -= m_upperAngLimit;
                } else {
                    angleError = 0;
                }
            }
            
            // Angular effective mass
            double angularEffMass = getAngularEffectiveMass(bodyA, bodyB, sliderAxis);
            
            // Solve
            double bias = angleError * m_softnessLimAng / timeStep;
            double lambda = -(relAngVelAlongAxis + bias + m_accumulatedImpulse[1] * m_softnessDirAng) * angularEffMass;
            
            m_accumulatedImpulse[1] += lambda;
            
            if (lambda != 0) {
                btVector3 torque = sliderAxis.op_mul(lambda);
                bodyA.applyTorqueImpulse(torque);
                bodyB.applyTorqueImpulse(torque.op_mul(-1));
            }
        }
        
        // Orthogonal linear constraints
        btVector3[] orthoAxes = new btVector3[] {
            frameAWorld.getBasis().getColumn(1),
            frameAWorld.getBasis().getColumn(2)
        };
        
        for (int i = 0; i < 2; i++) {
            btVector3 axis = orthoAxes[i];
            double relVelOrtho = relVel.dot(axis);
            
            // Effective mass
            double effMass = getEffectiveMass(bodyA, bodyB, axis, pivotA, pivotB);
            
            // Damping
            double lambda = -(relVelOrtho + m_accumulatedImpulse[2 + i] * m_softnessOrthoLin) * effMass;
            
            m_accumulatedImpulse[2 + i] += lambda;
            
            if (lambda != 0) {
                btVector3 impulse = axis.op_mul(lambda);
                bodyA.applyImpulse(impulse, pivotA);
                bodyB.applyImpulse(impulse.op_mul(-1), pivotB);
            }
        }
    }
    
    /**
     * Get effective mass for linear constraint.
     */
    private double getEffectiveMass(btRigidBody bodyA, btRigidBody bodyB, 
                                    btVector3 axis, btVector3 pivotA, btVector3 pivotB) {
        double invMassA = bodyA.getInvMass();
        double invMassB = bodyB.getInvMass();
        
        // Add rotational component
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
}
