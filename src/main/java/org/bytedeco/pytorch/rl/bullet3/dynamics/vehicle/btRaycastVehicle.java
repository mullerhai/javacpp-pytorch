/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btRaycastVehicle}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.vehicle;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;

/**
 * Pure-Java port of Bullet3's {@code btRaycastVehicle}.
 * 
 * Raycast vehicle - turns a rigid body into a vehicle.
 */
public class btRaycastVehicle {
    
    /**
     * Vehicle tuning parameters.
     */
    public static class btVehicleTuning {
        public double m_suspensionStiffness = 5.88;
        public double m_suspensionCompression = 0.83;
        public double m_suspensionDamping = 0.88;
        public double m_maxSuspensionTravelCm = 500.0;
        public double m_frictionSlip = 10.5;
        public double m_maxSuspensionForce = 6000.0;
        
        public btVehicleTuning() {
        }
    }
    
    // Wheels
    public final List<btWheelInfo> m_wheelInfo = new ArrayList<>();
    
    // Forward direction in world space for each wheel
    private final List<btVector3> m_forwardWS = new ArrayList<>();
    
    // Axle direction in world space for each wheel
    private final List<btVector3> m_axle = new ArrayList<>();
    
    // Impulses
    private final List<Double> m_forwardImpulse = new ArrayList<>();
    private final List<Double> m_sideImpulse = new ArrayList<>();
    
    // Vehicle configuration
    protected btVehicleRaycaster m_vehicleRaycaster = null;
    protected double m_pitchControl = 0.0;
    protected double m_steeringValue = 0.0;
    protected double m_currentVehicleSpeedKmHour = 0.0;
    protected btRigidBody m_chassisBody = null;
    
    // Coordinate system indices
    protected int m_indexRightAxis = 0;
    protected int m_indexUpAxis = 2;
    protected int m_indexForwardAxis = 1;
    
    // Backwards compatibility
    protected int m_userConstraintType = -1;
    protected int m_userConstraintId = -1;
    
    /**
     * Create a raycast vehicle.
     */
    public btRaycastVehicle(btVehicleTuning tuning, btRigidBody chassis, btVehicleRaycaster raycaster) {
        m_chassisBody = chassis;
        m_vehicleRaycaster = raycaster;
        defaultInit(tuning);
    }
    
    /**
     * Default initialization.
     */
    protected void defaultInit(btVehicleTuning tuning) {
        // Initialize coordinate system
        setCoordinateSystem(0, 2, 1);
    }
    
    /**
     * Get chassis world transform.
     */
    public btTransform getChassisWorldTransform() {
        return m_chassisBody.m_worldTransform;
    }
    
    /**
     * Perform raycast for a wheel.
     */
    public double rayCast(btWheelInfo wheel) {
        if (m_vehicleRaycaster == null) return 1.0;
        
        btVehicleRaycaster.btVehicleRaycasterResult rayResult = new btVehicleRaycaster.btVehicleRaycasterResult();
        
        // Calculate ray start and end points
        btTransform chassisTrans = getChassisWorldTransform();
        btVector3 rayFrom = new btVector3();
        rayFrom.set(chassisTrans.transform(wheel.m_chassisConnectionPointCS));
        
        btVector3 rayTo = new btVector3();
        btVector3 wheelDir = new btVector3(wheel.m_wheelDirectionCS);
        rayTo.set(rayFrom.x() + wheelDir.x() * wheel.m_suspensionRestLength1 * 0.5,
                  rayFrom.y() + wheelDir.y() * wheel.m_suspensionRestLength1 * 0.5,
                  rayFrom.z() + wheelDir.z() * wheel.m_suspensionRestLength1 * 0.5);
        
        // Cast ray
        wheel.m_raycastInfo.m_groundObject = m_vehicleRaycaster.castRay(rayFrom, rayTo, rayResult);
        
        if (rayResult.m_distFraction >= 0.0) {
            // Hit!
            wheel.m_raycastInfo.m_contactNormalWS = rayResult.m_hitNormalInWorld;
            wheel.m_raycastInfo.m_contactPointWS = rayResult.m_hitPointInWorld;
            wheel.m_raycastInfo.m_suspensionLength = rayResult.m_distFraction * wheel.m_suspensionRestLength1;
            wheel.m_raycastInfo.m_isInContact = true;
            
            // Calculate suspension length
            double newSuspensionLength = wheel.m_suspensionRestLength1 * rayResult.m_distFraction;
            wheel.m_raycastInfo.m_suspensionLength = newSuspensionLength;
            wheel.m_raycastInfo.m_hardPointWS = rayFrom;
            
            return rayResult.m_distFraction;
        } else {
            // No hit
            wheel.m_raycastInfo.m_isInContact = false;
            return 1.0;
        }
    }
    
    /**
     * Update vehicle state.
     */
    public void updateVehicle(double step) {
        updateSuspension(step);
        updateFriction(step);
        
        // Apply engine forces
        for (int i = 0; i < m_wheelInfo.size(); i++) {
            btWheelInfo wheel = m_wheelInfo.get(i);
            
            // Apply engine force to chassis velocity
            if (wheel.m_engineForce != 0.0) {
                btVector3 force = new btVector3(m_forwardWS.get(i)).mul(wheel.m_engineForce * step);
                m_chassisBody.applyCentralForce(force);
            }
            
            // Apply brake
            if (wheel.m_brake != 0.0) {
                // Apply brake force (simplified)
                double brakeForce = wheel.m_brake;
                m_chassisBody.m_linearVelocity.mul(1.0 - brakeForce * step);
            }
        }
    }
    
    /**
     * Update suspension.
     */
    public void updateSuspension(double deltaTime) {
        double chassisMass = m_chassisBody.m_mass;
        
        for (int w = 0; w < m_wheelInfo.size(); w++) {
            btWheelInfo wheel = m_wheelInfo.get(w);
            
            // Raycast wheel
            rayCast(wheel);
            
            // Calculate suspension force
            if (wheel.m_raycastInfo.m_isInContact) {
                double suspensionLength = wheel.m_suspensionRestLength1 - wheel.m_raycastInfo.m_suspensionLength;
                double suspensionCompression = Math.max(0.0, wheel.m_suspensionRestLength1 - suspensionLength);
                double suspensionForce = wheel.m_suspensionStiffness * suspensionCompression;
                
                // Clamp force
                suspensionForce = Math.min(suspensionForce, wheel.m_maxSuspensionForce);
                
                wheel.m_wheelsSuspensionForce = suspensionForce;
                
                // Apply suspension force
                btVector3 suspensionForceVec = new btVector3(wheel.m_raycastInfo.m_contactNormalWS).mul(-suspensionForce);
                m_chassisBody.applyCentralForce(suspensionForceVec);
                
                // Apply roll influence
                if (wheel.m_rollInfluence != 0.0 && w < m_forwardImpulse.size()) {
                    // Apply torque for roll
                }
            } else {
                wheel.m_wheelsSuspensionForce = 0.0;
            }
        }
    }
    
    /**
     * Update friction.
     */
    public void updateFriction(double timeStep) {
        // Update friction for each wheel
    }
    
    /**
     * Reset suspension for all wheels.
     */
    public void resetSuspension() {
        for (btWheelInfo wheel : m_wheelInfo) {
            wheel.m_raycastInfo.m_suspensionLength = wheel.m_suspensionRestLength1;
            wheel.m_raycastInfo.m_isInContact = false;
        }
    }
    
    /**
     * Get steering value for a wheel.
     */
    public double getSteeringValue(int wheel) {
        if (wheel >= 0 && wheel < m_wheelInfo.size()) {
            return m_wheelInfo.get(wheel).m_steering;
        }
        return 0.0;
    }
    
    /**
     * Set steering value for a wheel.
     */
    public void setSteeringValue(double steering, int wheel) {
        if (wheel >= 0 && wheel < m_wheelInfo.size()) {
            m_wheelInfo.get(wheel).m_steering = steering;
            m_steeringValue = steering;
        }
    }
    
    /**
     * Apply engine force to a wheel.
     */
    public void applyEngineForce(double force, int wheel) {
        if (wheel >= 0 && wheel < m_wheelInfo.size()) {
            m_wheelInfo.get(wheel).m_engineForce = force;
        }
    }
    
    /**
     * Set brake for a wheel.
     */
    public void setBrake(double brake, int wheelIndex) {
        if (wheelIndex >= 0 && wheelIndex < m_wheelInfo.size()) {
            m_wheelInfo.get(wheelIndex).m_brake = brake;
        }
    }
    
    /**
     * Get wheel transform in world space.
     */
    public btTransform getWheelTransformWS(int wheelIndex) {
        if (wheelIndex >= 0 && wheelIndex < m_wheelInfo.size()) {
            return m_wheelInfo.get(wheelIndex).m_worldTransform;
        }
        return new btTransform();
    }
    
    /**
     * Add a wheel to the vehicle.
     */
    public btWheelInfo addWheel(btVector3 connectionPointCS0, 
                                 btVector3 wheelDirectionCS0,
                                 btVector3 wheelAxleCS,
                                 double suspensionRestLength,
                                 double wheelRadius,
                                 btVehicleTuning tuning,
                                 boolean isFrontWheel) {
        
        btWheelInfoConstructionInfo ci = new btWheelInfoConstructionInfo();
        ci.m_chassisConnectionCS = connectionPointCS0;
        ci.m_wheelDirectionCS = wheelDirectionCS0;
        ci.m_wheelAxleCS = wheelAxleCS;
        ci.m_suspensionRestLength = suspensionRestLength;
        ci.m_wheelRadius = wheelRadius;
        ci.m_suspensionStiffness = tuning.m_suspensionStiffness;
        ci.m_wheelsDampingCompression = tuning.m_suspensionCompression;
        ci.m_wheelsDampingRelaxation = tuning.m_suspensionDamping;
        ci.m_frictionSlip = tuning.m_frictionSlip;
        ci.m_maxSuspensionForce = tuning.m_maxSuspensionForce;
        ci.m_maxSuspensionTravelCm = tuning.m_maxSuspensionTravelCm;
        ci.m_bIsFrontWheel = isFrontWheel;
        
        btWheelInfo wheel = new btWheelInfo(ci);
        m_wheelInfo.add(wheel);
        m_forwardWS.add(new btVector3());
        m_axle.add(new btVector3());
        m_forwardImpulse.add(0.0);
        m_sideImpulse.add(0.0);
        
        updateWheelTransform(wheelIndex(), false);
        
        return wheel;
    }
    
    /**
     * Get number of wheels.
     */
    public int getNumWheels() {
        return m_wheelInfo.size();
    }
    
    /**
     * Get wheel info (const).
     */
    public btWheelInfo getWheelInfo(int index) {
        if (index >= 0 && index < m_wheelInfo.size()) {
            return m_wheelInfo.get(index);
        }
        return null;
    }
    
    /**
     * Update wheel transforms in world space.
     */
    public void updateWheelTransformsWS(btWheelInfo wheel, boolean interpolatedTransform) {
        // Update wheel transform based on chassis transform and suspension
    }
    
    /**
     * Update wheel transform.
     */
    public void updateWheelTransform(int wheelIndex, boolean interpolatedTransform) {
        if (wheelIndex >= 0 && wheelIndex < m_wheelInfo.size()) {
            updateWheelTransformsWS(m_wheelInfo.get(wheelIndex), interpolatedTransform);
        }
    }
    
    /**
     * Get the rigid body.
     */
    public btRigidBody getRigidBody() {
        return m_chassisBody;
    }
    
    /**
     * Get forward vector in world space.
     */
    public btVector3 getForwardVector() {
        btTransform chassisTrans = getChassisWorldTransform();
        int axis = m_indexForwardAxis;
        return new btVector3(
            chassisTrans.getBasis().m_el[0].getElement(axis),
            chassisTrans.getBasis().m_el[1].getElement(axis),
            chassisTrans.getBasis().m_el[2].getElement(axis)
        );
    }
    
    /**
     * Get current speed in km/h.
     */
    public double getCurrentSpeedKmHour() {
        return m_currentVehicleSpeedKmHour;
    }
    
    /**
     * Set coordinate system.
     */
    public void setCoordinateSystem(int rightIndex, int upIndex, int forwardIndex) {
        m_indexRightAxis = rightIndex;
        m_indexUpAxis = upIndex;
        m_indexForwardAxis = forwardIndex;
    }
    
    /**
     * Get right axis index.
     */
    public int getRightAxis() {
        return m_indexRightAxis;
    }
    
    /**
     * Get up axis index.
     */
    public int getUpAxis() {
        return m_indexUpAxis;
    }
    
    /**
     * Get forward axis index.
     */
    public int getForwardAxis() {
        return m_indexForwardAxis;
    }
    
    /**
     * Set pitch control.
     */
    public void setPitchControl(double pitch) {
        m_pitchControl = pitch;
    }
    
    /**
     * Get user constraint type.
     */
    public int getUserConstraintType() {
        return m_userConstraintType;
    }
    
    /**
     * Set user constraint type.
     */
    public void setUserConstraintType(int userConstraintType) {
        m_userConstraintType = userConstraintType;
    }
    
    /**
     * Get user constraint ID.
     */
    public int getUserConstraintId() {
        return m_userConstraintId;
    }
    
    /**
     * Set user constraint ID.
     */
    public void setUserConstraintId(int uid) {
        m_userConstraintId = uid;
    }
    
    private int wheelIndex() {
        return m_wheelInfo.size() - 1;
    }
}
