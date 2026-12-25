/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btDispatcherInfo}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

/**
 * Pure-Java port of Bullet3's {@code btDispatcherInfo}.
 * 
 * Contains information for collision dispatching.
 */
public class btDispatcherInfo {
    
    public enum DispatchFunc {
        DISPATCH_DISCRETE(1),
        DISPATCH_CONTINUOUS(2);
        
        public final int value;
        DispatchFunc(int value) { this.value = value; }
    }
    
    public double m_timeStep = 0.0;
    public int m_stepCount = 0;
    public DispatchFunc m_dispatchFunc = DispatchFunc.DISPATCH_DISCRETE;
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
    
    public btDispatcherInfo() {
    }
    
    public btDispatcherInfo(double timeStep) {
        m_timeStep = timeStep;
    }
}
