/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btBroadphasePair}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

/**
 * Pure-Java port of Bullet3's {@code btBroadphasePair}.
 */
public class btBroadphasePair {
    
    public btBroadphaseProxy m_pProxy0 = null;
    public btBroadphaseProxy m_pProxy1 = null;
    public Object m_algorithm = null;
    public Object m_userInfo = null;
    
    public int m_overrideNumSolverIterations = 0;
    
    public btBroadphasePair() {
    }
    
    public btBroadphasePair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        m_pProxy0 = proxy0;
        m_pProxy1 = proxy1;
    }
    
    /**
     * Get the other proxy in the pair.
     */
    public btBroadphaseProxy getOther(btBroadphaseProxy proxy) {
        if (m_pProxy0 == proxy) {
            return m_pProxy1;
        }
        return m_pProxy0;
    }
    
    /**
     * Equality check.
     */
    public boolean equals(btBroadphasePair other) {
        return (m_pProxy0 == other.m_pProxy0 && m_pProxy1 == other.m_pProxy1) ||
               (m_pProxy0 == other.m_pProxy1 && m_pProxy1 == other.m_pProxy0);
    }
    
    @Override
    public boolean equals(Object obj) {
        if (obj instanceof btBroadphasePair) {
            return equals((btBroadphasePair) obj);
        }
        return false;
    }
    
    @Override
    public int hashCode() {
        int h0 = m_pProxy0 != null ? m_pProxy0.getUid() : 0;
        int h1 = m_pProxy1 != null ? m_pProxy1.getUid() : 0;
        return h0 ^ h1;
    }
}
