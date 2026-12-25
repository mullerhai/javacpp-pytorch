/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btWheelInfo}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.vehicle;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;

/**
 * Pure-Java port of Bullet3's {@code btWheelInfo}.
 */
public class btWheelInfo {
    
    /**
     * Raycast information - set by raycaster.
     */
    public static class RaycastInfo {
        public btVector3 m_contactNormalWS = new btVector3();     // Contact normal
        public btVector3 m_contactPointWS = new btVector3();       // Raycast hit point
        public double m_suspensionLength = 0.0;                  // Suspension length
        public btVector3 m_hardPointWS = new btVector3();         // Raycast starting point
        public btVector3 m_wheelDirectionWS = new btVector3();    // Direction in world space
        public btVector3 m_wheelAxleWS = new btVector3();        // Axle in world space
        public boolean m_isInContact = false;                     // Whether wheel is in contact
        public Object m_groundObject = null;                      // Object the wheel is touching
    }
    
    // Raycast info
    public RaycastInfo m_raycastInfo = new RaycastInfo();
    
    // World transform
    public btTransform m_worldTransform = new btTransform();
    
    // Connection point in chassis frame
    public btVector3 m_chassisConnectionPointCS = new btVector3();
    
    // Wheel direction in chassis frame
    public btVector3 m_wheelDirectionCS = new btVector3();
    
    // Wheel axle in chassis frame
    public btVector3 m_wheelAxleCS = new btVector3();
    
    // Suspension rest length
    public double m_suspensionRestLength1 = 0.0;
    
    // Max suspension travel
    public double m_maxSuspensionTravelCm = 500.0;
    
    // Wheel radius
    public double m_wheelsRadius = 0.0;
    
    // Suspension stiffness
    public double m_suspensionStiffness = 5.88;
    
    // Suspension damping (compression)
    public double m_wheelsDampingCompression = 0.83;
    
    // Suspension damping (relaxation)
    public double m_wheelsDampingRelaxation = 0.88;
    
    // Friction slip
    public double m_frictionSlip = 10.5;
    
    // Steering
    public double m_steering = 0.0;
    
    // Rotation
    public double m_rotation = 0.0;
    
    // Delta rotation
    public double m_deltaRotation = 0.0;
    
    // Roll influence
    public double m_rollInfluence = 0.1;
    
    // Max suspension force
    public double m_maxSuspensionForce = 6000.0;
    
    // Engine force
    public double m_engineForce = 0.0;
    
    // Brake
    public double m_brake = 0.0;
    
    // Is front wheel
    public boolean m_bIsFrontWheel = false;
    
    // Client info (user data)
    public Object m_clientInfo = null;
    
    // Calculated values
    public double m_clippedInvContactDotSuspension = 0.0;
    public double m_suspensionRelativeVelocity = 0.0;
    public double m_wheelsSuspensionForce = 0.0;
    public double m_skidInfo = 0.0;
    
    public btWheelInfo() {
    }
    
    /**
     * Constructor with construction info.
     */
    public btWheelInfo(btWheelInfoConstructionInfo ci) {
        m_suspensionRestLength1 = ci.m_suspensionRestLength;
        m_maxSuspensionTravelCm = ci.m_maxSuspensionTravelCm;
        m_wheelsRadius = ci.m_wheelRadius;
        m_suspensionStiffness = ci.m_suspensionStiffness;
        m_wheelsDampingCompression = ci.m_wheelsDampingCompression;
        m_wheelsDampingRelaxation = ci.m_wheelsDampingRelaxation;
        m_chassisConnectionPointCS = ci.m_chassisConnectionCS;
        m_wheelDirectionCS = ci.m_wheelDirectionCS;
        m_wheelAxleCS = ci.m_wheelAxleCS;
        m_frictionSlip = ci.m_frictionSlip;
        m_steering = 0.0;
        m_engineForce = 0.0;
        m_rotation = 0.0;
        m_deltaRotation = 0.0;
        m_brake = 0.0;
        m_rollInfluence = 0.1;
        m_bIsFrontWheel = ci.m_bIsFrontWheel;
        m_maxSuspensionForce = ci.m_maxSuspensionForce;
    }
    
    /**
     * Get suspension rest length.
     */
    public double getSuspensionRestLength() {
        return m_suspensionRestLength1;
    }
    
    /**
     * Update wheel from raycast info.
     */
    public void updateWheel(btRigidBody chassis, RaycastInfo raycastInfo) {
        m_raycastInfo = raycastInfo;
    }
}
