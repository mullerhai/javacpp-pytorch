/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btManifoldPoint}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btManifoldPoint}.
 */
public class btManifoldPoint {
    
    public final btVector3 m_localPointA = new btVector3();
    public final btVector3 m_localPointB = new btVector3();
    public final btVector3 m_positionWorldOnB = new btVector3();
    public final btVector3 m_positionWorldOnA = new btVector3();
    public final btVector3 m_normalWorldOnB = new btVector3();
    
    public double m_distance1 = 0.0;
    public double m_combinedContactDamping1 = 0.0;
    public double m_combinedContactStiffness1 = 1.0;
    public double m_combinedFriction = 0.5;
    public double m_combinedRestitution = 0.0;
    public double m_combinedRollingFriction = 0.0;
    public double m_combinedSpinningFriction = 0.0;
    
    public int m_partId0 = 0;
    public int m_partId1 = 0;
    public int m_index0 = 0;
    public int m_index1 = 0;
    
    public int m_userPersistentData = 0;
    public double m_contactMotion1 = 0.0;
    public double m_contactMotion2 = 0.0;
    public double m_contactCFM1 = 0.0;
    public double m_contactCFM2 = 0.0;
    
    public boolean m_invalidContact = false;
    
    // Derived data - only valid after call to processJoint
    public double m_frictionCFM = 0.0;
    public double m_restitutionCFM = 0.0;
    public double m_jacDiagABInv = 0.0;
    public double m_appliedImpulse = 0.0;
    public double m_appliedImpulseLateral1 = 0.0;
    public double m_appliedImpulseLateral2 = 0.0;
    public double m_contactPointFunc = 0.0;
    
    public btManifoldPoint() {
    }
    
    public btManifoldPoint(btVector3 localPointA, btVector3 localPointB,
                            btVector3 positionWorldOnB, btVector3 normalWorldOnB,
                            double distance) {
        m_localPointA.set(localPointA);
        m_localPointB.set(localPointB);
        m_positionWorldOnB.set(positionWorldOnB);
        m_normalWorldOnB.set(normalWorldOnB);
        m_distance1 = distance;
    }
    
    /**
     * Get the contact normal.
     */
    public btVector3 getContactNormal() {
        return m_normalWorldOnB;
    }
    
    /**
     * Get the position on object A.
     */
    public btVector3 getPositionOnA() {
        return m_positionWorldOnA;
    }
    
    /**
     * Get the position on object B.
     */
    public btVector3 getPositionOnB() {
        return m_positionWorldOnB;
    }
    
    /**
     * Get distance.
     */
    public double getDistance() {
        return m_distance1;
    }
    
    /**
     * Get applied impulse.
     */
    public double getAppliedImpulse() {
        return m_appliedImpulse;
    }
    
    /**
     * Set distance.
     */
    public void setDistance(double dist) {
        m_distance1 = dist;
    }
}
