/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btVehicleRaycaster}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.vehicle;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btVehicleRaycaster}.
 * 
 * Interface for vehicle raycasting.
 */
public interface btVehicleRaycaster {
    
    /**
     * Result of a raycast.
     */
    class btVehicleRaycasterResult {
        public btVector3 m_hitPointInWorld = new btVector3();
        public btVector3 m_hitNormalInWorld = new btVector3();
        public double m_distFraction = -1.0;
        
        public btVehicleRaycasterResult() {
        }
    }
    
    /**
     * Cast a ray from one point to another.
     * 
     * @param from Start point of ray
     * @param to End point of ray
     * @param result Result of the raycast
     * @return User data of hit object, or null if no hit
     */
    Object castRay(btVector3 from, btVector3 to, btVehicleRaycasterResult result);
}
