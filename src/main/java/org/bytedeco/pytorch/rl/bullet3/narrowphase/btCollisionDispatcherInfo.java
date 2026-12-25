/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionDispatcherInfo}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

/**
 * Pure-Java port of Bullet3's {@code btCollisionDispatcherInfo}.
 */
public class btCollisionDispatcherInfo {
    
    public double m_timeStep = 0.0;
    public int m_stepCount = 0;
    public int m_dispatchFunc = 0;
    public double m_timeOfImpact = 1.0;
    public boolean m_useContinuous = true;
    public Object m_debugDraw = null;
    public boolean m_enableSatConvex = false;
    public boolean m_enableSPU = true;
    public boolean m_useEpa = true;
    public double m_allowedCcdPenetration = 0.04;
    public boolean m_useConvexConservativeDistanceUtil = false;
    public double m_convexConservativeDistanceThreshold = 0.0;
    public boolean m_deterministicOverlappingPairs = false;
    public Object m_dispatcher = null; // Added for compatibility
    
    public btCollisionDispatcherInfo() {
    }
}
