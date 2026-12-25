/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btHingeConstraint}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.constraintsolver;

import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btTypedConstraint;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btHingeConstraint}.
 * 
 * Hinge constraint between two rigid bodies allowing rotation around a single axis.
 */
public class btHingeConstraint extends btTypedConstraint {
    
    // Constraint flags
    public static final int BT_HINGE_FLAGS_CFM_NORM = 1;
    public static final int BT_HINGE_FLAGS_CFM_BIT = 2;
    public static final int BT_HINGE_FLAGS_CFM_DIR = 4;
    
    // Angular only flag
    protected boolean m_angularOnly = false;
    
    // Motor
    protected boolean m_enableAngularMotor = false;
    protected double m_motorTargetVelocity = 0.0;
    protected double m_maxMotorImpulse = 100.0;
    
    // Limits
    protected double m_upperLimit = 1.0e30;
    protected double m_lowerLimit = -1.0e30;
    protected double m_limitSign = 0.0;
    protected boolean m_solveLimit = false;
    
    // Reference frame
    protected boolean m_useReferenceFrameA = false;
    
    // Relative target velocity
    protected double m_relTarget = 0.0;
    
    // Axis
    protected btVector3 m_axisInA = new btVector3(1.0, 0.0, 0.0);
    protected btVector3 m_axisInB = new btVector3(1.0, 0.0, 0.0);
    
    // Frames (rotation matrices defining constraint frame in body space)
    protected btMatrix3x3 m_rbAFrame = new btMatrix3x3();
    protected btMatrix3x3 m_rbBFrame = new btMatrix3x3();
    
    // Pivot points
    protected btVector3 m_pivotInA = new btVector3();
    protected btVector3 m_pivotInB = new btVector3();
    
    // Solver data
    protected int m_flags = 0;
    
    /**
     * Create hinge constraint between two rigid bodies.
     */
    public btHingeConstraint(btRigidBody rbA, btRigidBody rbB, boolean useReferenceFrameA) {
        super(rbA, rbB, HINGE);
        m_useReferenceFrameA = useReferenceFrameA;
        buildFrame(rbA, rbB);
    }
    
    /**
     * Create hinge constraint with pivot point and axis.
     */
    public btHingeConstraint(btRigidBody rbA, btRigidBody rbB,
                            btVector3 pivotInA, btVector3 pivotInB,
                            btVector3 axisInA, btVector3 axisInB,
                            boolean useReferenceFrameA) {
        super(rbA, rbB, HINGE);
        m_useReferenceFrameA = useReferenceFrameA;
        m_pivotInA.set(pivotInA);
        m_pivotInB.set(pivotInB);
        m_axisInA.set(axisInA);
        m_axisInB.set(axisInB);
        buildFrame(rbA, rbB);
    }
    
    /**
     * Build the constraint frame based on pivot and axis.
     */
    private void buildFrame(btRigidBody rbA, btRigidBody rbB) {
        // Build frame A
        btMatrix3x3 frameA = new btMatrix3x3();
        frameA.setIdentity();
        
        // Use axis as z-axis of the frame
        btVector3 zAxis = m_axisInA.normalized();
        btVector3 xAxis = new btVector3();
        
        // Find perpendicular vector
        if (Math.abs(zAxis.x()) < 0.999) {
            xAxis.cross(new btVector3(1, 0, 0), zAxis);
        } else {
            xAxis.cross(new btVector3(0, 1, 0), zAxis);
        }
        xAxis.normalize();
        
        btVector3 yAxis = new btVector3();
        yAxis = btVector3.cross(zAxis, xAxis);
        
        frameA.setValue(
            xAxis.x(), yAxis.x(), zAxis.x(),
            xAxis.y(), yAxis.y(), zAxis.y(),
            xAxis.z(), yAxis.z(), zAxis.z()
        );
        
        m_rbAFrame.setValue(frameA);
        
        // Build frame B based on relative orientation
        btMatrix3x3 frameB = new btMatrix3x3();
        frameB.setIdentity();
        
        // Transform axis to B's local frame
        btVector3 zAxisB = m_axisInB.normalized();
        btVector3 xAxisB = new btVector3();
        
        if (Math.abs(zAxisB.x()) < 0.999) {
            xAxisB.cross(new btVector3(1, 0, 0), zAxisB);
        } else {
            xAxisB.cross(new btVector3(0, 1, 0), zAxisB);
        }
        xAxisB.normalize();
        
        btVector3 yAxisB = new btVector3();
        yAxisB = btVector3.cross(zAxisB, xAxisB);
        
        frameB.setValue(
            xAxisB.x(), yAxisB.x(), zAxisB.x(),
            xAxisB.y(), yAxisB.y(), zAxisB.y(),
            xAxisB.z(), yAxisB.z(), zAxisB.z()
        );
        
        m_rbBFrame.setValue(frameB);
    }
    
    /**
     * Set the hinge limits.
     */
    public void setLimit(double low, double high) {
        m_lowerLimit = low;
        m_upperLimit = high;
    }
    
    /**
     * Set the angular limit only (no linear constraint).
     */
    public void setAngularOnly(boolean angularOnly) {
        m_angularOnly = angularOnly;
    }
    
    /**
     * Enable or disable the motor.
     */
    public void enableMotor(boolean enableMotor) {
        m_enableAngularMotor = enableMotor;
    }
    
    /**
     * Set the motor target velocity.
     */
    public void setMotorTargetVelocity(double targetVelocity) {
        m_motorTargetVelocity = targetVelocity;
    }
    
    /**
     * Set maximum motor impulse.
     */
    public void setMaxMotorImpulse(double maxImpulse) {
        m_maxMotorImpulse = maxImpulse;
    }
    
    /**
     * Set the hinge axis.
     */
    public void setAxis(btVector3 axisInB) {
        m_axisInB.set(axisInB);
        if (m_rbB != null) {
            btVector3 axisInA = m_rbB.getWorldTransform().getBasis().transpose().transform(axisInB);
            m_axisInA.set(axisInA);
        }
    }
    
    /**
     * Get the hinge angle between the two bodies.
     */
    public double getHingeAngle() {
        if (m_rbB == null) return 0.0;
        
        btTransform trA = m_rbB.getWorldTransform();
        btTransform trB = m_rbA != null ? m_rbA.getWorldTransform() : new btTransform();
        
        btVector3 axisA0 = m_rbBFrame.getColumn(2);
        btVector3 axisB0 = new btVector3();
        
        // Transform axis from B to world, then to A's local space
        axisA0 = trB.getBasis().transform(axisA0);
        if (m_rbA != null) {
            axisB0 = m_rbA.getWorldTransform().getBasis().transpose().transform(axisA0);
        } else {
            axisB0 = axisA0;
        }
        
        // Calculate angle based on axis alignment
        double sinAngle = axisB0.y() * m_rbAFrame.getElement(0, 2) - axisB0.z() * m_rbAFrame.getElement(1, 2);
        double cosAngle = axisB0.z() * m_rbAFrame.getElement(2, 2) + axisB0.x() * m_rbAFrame.getElement(0, 2) + axisB0.y() * m_rbAFrame.getElement(1, 2);
        double angle = Math.atan2(sinAngle, cosAngle);
        
        return angle;
    }
    
    /**
     * Get the constraint axis in world coordinates.
     */
    public btVector3 getAxis() {
        btVector3 axis = new btVector3();
        if (m_rbB != null) {
            axis = m_rbB.getWorldTransform().getBasis().transform(m_rbBFrame.getColumn(2));
        }
        return axis;
    }
    
    /**
     * Get the pivot point in world coordinates.
     */
    public btVector3 getPivot() {
        if (m_rbB != null) {
            return m_rbB.getWorldTransform().transform(m_pivotInB);
        }
        return m_pivotInB;
    }
    
    @Override
    public void buildJacobian() {
        // Build the constraint Jacobian for the hinge
        // This is handled by the constraint solver
    }
    
    @Override
    public void solveConstraint(double timeStep) {
        // Solve the hinge constraint
        if (m_rbA == null || m_rbB == null) return;
        
        btRigidBody bodyA = m_rbA;
        btRigidBody bodyB = m_rbB;
        
        // Get world transforms
        btTransform transA = bodyA.getWorldTransform();
        btTransform transB = bodyB.getWorldTransform();
        
        // Get pivot points in world space
        btVector3 pivotA = transA.transform(m_pivotInA);
        btVector3 pivotB = transB.transform(m_pivotInB);
        
        // Get hinge axis in world space
        btVector3 axisB = transB.getBasis().transform(m_rbBFrame.getColumn(2));
        btVector3 axisA = transA.getBasis().transform(m_rbAFrame.getColumn(2));
        btVector3 hingeAxisWorld = axisB;
        
        // Linear constraint (if not angular only)
        if (!m_angularOnly) {
            // Calculate relative velocity at pivot points
            btVector3 relVel = bodyA.getLinearVelocityAtPoint(pivotA);
            relVel.sub(bodyB.getLinearVelocityAtPoint(pivotB));
            
            // Calculate constraint impulse
            double relVelAlongAxis = relVel.dot(hingeAxisWorld);
            double desiredVel = 0.0;
            double error = 0.0; // Position correction would go here
            
            // Effective mass
            double effectiveMass = getEffectiveMass();
            
            // Lambda (impulse magnitude)
            double lambda = -(desiredVel - relVelAlongAxis + error * 0.8) * effectiveMass;
            lambda = Math.max(lambda, -m_maxMotorImpulse);
            lambda = Math.min(lambda, m_maxMotorImpulse);
            
            // Apply impulse
            if (lambda != 0) {
                btVector3 impulse = hingeAxisWorld.op_mul(lambda);
                bodyA.applyImpulse(impulse, pivotA);
                bodyB.applyImpulse(impulse.op_mul(-1), pivotB);
            }
        }
        
        // Angular constraint
        {
            // Calculate relative angular velocity
            btVector3 relAngVel = bodyA.getAngularVelocity().op_sub(bodyB.getAngularVelocity());
            
            // Angular error
            double angularError = 0.0;
            
            // Motor
            double motorTarget = m_motorTargetVelocity;
            
            // Effective angular mass
            double angularEffMass = getAngularEffectiveMass();
            
            // Lambda for angular
            double angularLambda = -(motorTarget - relAngVel.dot(hingeAxisWorld) + angularError * 0.8) * angularEffMass;
            
            // Clamp to motor limits
            if (m_enableAngularMotor) {
                angularLambda = Math.max(angularLambda, -m_maxMotorImpulse);
                angularLambda = Math.min(angularLambda, m_maxMotorImpulse);
            }
            
            // Apply angular impulse
            if (angularLambda != 0) {
                btVector3 angularImpulse = hingeAxisWorld.op_mul(angularLambda);
                bodyA.applyTorqueImpulse(angularImpulse);
                bodyB.applyTorqueImpulse(angularImpulse.op_mul(-1));
            }
        }
    }
    
    /**
     * Get effective mass for linear constraint.
     */
    private double getEffectiveMass() {
        if (m_rbA == null || m_rbB == null) return 1.0;
        
        double invMassA = m_rbA.getInvMass();
        double invMassB = m_rbB.getInvMass();
        
        return 1.0 / (invMassA + invMassB);
    }
    
    /**
     * Get angular effective mass.
     */
    private double getAngularEffectiveMass() {
        if (m_rbA == null || m_rbB == null) return 1.0;
        
        double invInertiaA = m_rbA.getInvInertiaTensor().getElement(0, 0);
        double invInertiaB = m_rbB.getInvInertiaTensor().getElement(0, 0);
        
        return 1.0 / (invInertiaA + invInertiaB);
    }
    
    @Override
    public void applyImpulse() {
        // Legacy method - solveConstraint is preferred
    }
    
    /**
     * Get the A reference to B transform.
     */
    public btTransform getAFrame() {
        btTransform frame = new btTransform();
        frame.setOrigin(m_pivotInA);
        frame.setBasis(m_rbAFrame);
        return frame;
    }
    
    /**
     * Get the B reference to A transform.
     */
    public btTransform getBFrame() {
        btTransform frame = new btTransform();
        frame.setOrigin(m_pivotInB);
        frame.setBasis(m_rbBFrame);
        return frame;
    }
}
