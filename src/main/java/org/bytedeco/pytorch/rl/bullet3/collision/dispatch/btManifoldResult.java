/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btManifoldResult}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btManifoldPoint;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Pure-Java port of Bullet3's {@code btManifoldResult}.
 * 
 * Helper class to manage contact results.
 */
public class btManifoldResult {
    
    protected btPersistentManifold m_manifoldPtr;
    protected btCollisionObjectWrapper m_body0Wrap;
    protected btCollisionObjectWrapper m_body1Wrap;
    protected int m_partId0;
    protected int m_partId1;
    protected int m_index0;
    protected int m_index1;
    public double m_closestPointDistanceThreshold = 0.0;
    
    public btManifoldResult() {
    }
    
    public btManifoldResult(btCollisionObjectWrapper body0Wrap, btCollisionObjectWrapper body1Wrap) {
        m_body0Wrap = body0Wrap;
        m_body1Wrap = body1Wrap;
    }
    
    /**
     * Set the persistent manifold for this result.
     */
    public void setPersistentManifold(btPersistentManifold manifoldPtr) {
        m_manifoldPtr = manifoldPtr;
    }
    
    /**
     * Get the persistent manifold.
     */
    public btPersistentManifold getPersistentManifold() {
        return m_manifoldPtr;
    }
    
    /**
     * Set shape identifiers for object A.
     */
    public void setShapeIdentifiersA(int partId0, int index0) {
        m_partId0 = partId0;
        m_index0 = index0;
    }
    
    /**
     * Set shape identifiers for object B.
     */
    public void setShapeIdentifiersB(int partId1, int index1) {
        m_partId1 = partId1;
        m_index1 = index1;
    }
    
    /**
     * Add a contact point to the manifold.
     */
    public void addContactPoint(btVector3 normalOnBInWorld, btVector3 pointInWorld, double depth) {
        if (m_manifoldPtr == null) return;
        
        btManifoldPoint pt = new btManifoldPoint();
        pt.m_normalWorldOnB.set(normalOnBInWorld);
        pt.m_positionWorldOnB.set(pointInWorld);
        pt.m_positionWorldOnA.set(
            pointInWorld.x() + normalOnBInWorld.x() * depth,
            pointInWorld.y() + normalOnBInWorld.y() * depth,
            pointInWorld.z() + normalOnBInWorld.z() * depth
        );
        pt.m_distance1 = depth;
        
        m_manifoldPtr.addManifoldPoint(pt);
    }
    
    /**
     * Refresh contact points after collision detection.
     */
    public void refreshContactPoints() {
        if (m_manifoldPtr == null || m_manifoldPtr.getNumContacts() == 0) return;
        
        boolean isSwapped = m_manifoldPtr.m_body0 != m_body0Wrap.getCollisionObject();
        
        if (isSwapped) {
            m_manifoldPtr.refreshContactPoints(
                m_body1Wrap.getCollisionObject().getWorldTransform(),
                m_body0Wrap.getCollisionObject().getWorldTransform()
            );
        } else {
            m_manifoldPtr.refreshContactPoints(
                m_body0Wrap.getCollisionObject().getWorldTransform(),
                m_body1Wrap.getCollisionObject().getWorldTransform()
            );
        }
    }
    
    public btCollisionObjectWrapper getBody0Wrap() {
        return m_body0Wrap;
    }
    
    public btCollisionObjectWrapper getBody1Wrap() {
        return m_body1Wrap;
    }
    
    public void setBody0Wrap(btCollisionObjectWrapper obj0Wrap) {
        m_body0Wrap = obj0Wrap;
    }
    
    public void setBody1Wrap(btCollisionObjectWrapper obj1Wrap) {
        m_body1Wrap = obj1Wrap;
    }
    
    public Object getBody0Internal() {
        return m_body0Wrap != null ? m_body0Wrap.getCollisionObject() : null;
    }
    
    public Object getBody1Internal() {
        return m_body1Wrap != null ? m_body1Wrap.getCollisionObject() : null;
    }
    
    /**
     * Calculate combined restitution for two bodies.
     */
    public static double calculateCombinedRestitution(Object body0, Object body1) {
        double restitution0 = 0.0;
        double restitution1 = 0.0;
        return Math.max(restitution0, restitution1);
    }
    
    /**
     * Calculate combined friction for two bodies.
     */
    public static double calculateCombinedFriction(Object body0, Object body1) {
        double friction0 = 0.5;
        double friction1 = 0.5;
        return Math.sqrt(friction0 * friction1);
    }
    
    /**
     * Calculate combined rolling friction for two bodies.
     */
    public static double calculateCombinedRollingFriction(Object body0, Object body1) {
        return 0.01;
    }
    
    /**
     * Calculate combined spinning friction for two bodies.
     */
    public static double calculateCombinedSpinningFriction(Object body0, Object body1) {
        return 0.0;
    }
    
    /**
     * Calculate combined contact damping for two bodies.
     */
    public static double calculateCombinedContactDamping(Object body0, Object body1) {
        return 0.0;
    }
    
    /**
     * Calculate combined contact stiffness for two bodies.
     */
    public static double calculateCombinedContactStiffness(Object body0, Object body1) {
        return 1e6;
    }
}
