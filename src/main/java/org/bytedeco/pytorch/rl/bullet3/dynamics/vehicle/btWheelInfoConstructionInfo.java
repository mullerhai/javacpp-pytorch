/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btWheelInfoConstructionInfo}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics.vehicle;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btWheelInfoConstructionInfo}.
 * 
 * Construction information for wheel info.
 */
public class btWheelInfoConstructionInfo {
    
    public btVector3 m_chassisConnectionCS = new btVector3();
    public btVector3 m_wheelDirectionCS = new btVector3();
    public btVector3 m_wheelAxleCS = new btVector3();
    public double m_suspensionRestLength = 0.0;
    public double m_maxSuspensionTravelCm = 500.0;
    public double m_wheelRadius = 0.0;
    public double m_suspensionStiffness = 5.88;
    public double m_wheelsDampingCompression = 0.83;
    public double m_wheelsDampingRelaxation = 0.88;
    public double m_frictionSlip = 10.5;
    public double m_maxSuspensionForce = 6000.0;
    public boolean m_bIsFrontWheel = false;
    
    public btWheelInfoConstructionInfo() {
    }
}
