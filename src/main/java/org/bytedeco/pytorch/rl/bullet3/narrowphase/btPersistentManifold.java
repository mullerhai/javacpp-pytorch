/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btPersistentManifold}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btPersistentManifold}.
 */
public class btPersistentManifold {
    
    public static final int STATIC_CONTACT = 0;
    public static final int CACHED_POINT = 1;
    public static final int DISABLED_CONTACT_POINT = 2;
    public static final int CONTACT_STIFFNESS = 4;
    public static final int CONTACT_DAMPING = 8;
    
    public static final int NUM_TETS = 2;
    public static final double CONTACT_ERROR_THRESHOLD = 0.0001;
    public static final double CONTACT_STIFFNESS_THRESHOLD = 100000000.0;
    
    public static final int MAX_CONTACT_MANIFOLD_CACHE_SIZE = 4;
    
    public Object m_body0 = null;
    public Object m_body1 = null;
    public int m_cachedPoints = 0;
    public double m_constraintDirty = 0.0;
    public int m_companionIdA = 0;
    public int m_companionIdB = 0;
    public int m_index1a = 0;
    public int m_contactCount = 0;
    
    public final List<btManifoldPoint> m_contactPointCache = new ArrayList<>();
    
    public int m_contactBreakingThreshold = 0;
    public int m_contactProcessingThreshold = 0;
    
    public btPersistentManifold() {
        clearManifold();
    }
    
    /**
     * Constructor with body references.
     */
    public btPersistentManifold(Object body0, Object body1, int compIndexA) {
        m_body0 = body0;
        m_body1 = body1;
        m_companionIdA = compIndexA;
        clearManifold();
    }
    
    /**
     * Clear the manifold.
     */
    public void clearManifold() {
        m_cachedPoints = 0;
        m_contactPointCache.clear();
    }
    
    /**
     * Get the number of contacts.
     */
    public int getNumContacts() {
        return m_cachedPoints;
    }
    
    /**
     * Get body 0.
     */
    public Object getBody0() {
        return m_body0;
    }
    
    /**
     * Get body 1.
     */
    public Object getBody1() {
        return m_body1;
    }
    
    /**
     * Add a contact point.
     */
    public void addContactPoint(btVector3 normalOnB, btVector3 point, double depth) {
        btManifoldPoint pt = new btManifoldPoint();
        pt.m_normalWorldOnB.set(normalOnB);
        pt.m_positionWorldOnB.set(point);
        pt.m_positionWorldOnA.set(
            point.x() - normalOnB.x() * depth,
            point.y() - normalOnB.y() * depth,
            point.z() - normalOnB.z() * depth
        );
        pt.m_distance1 = depth;
        addManifoldPoint(pt);
    }
    
    /**
     * Add a contact point with separate A and B positions.
     */
    public void addContactPoint(btVector3 normalOnB, btVector3 ptB, btVector3 ptA, double depth) {
        btManifoldPoint pt = new btManifoldPoint();
        pt.m_normalWorldOnB.set(normalOnB);
        pt.m_positionWorldOnB.set(ptB);
        pt.m_positionWorldOnA.set(ptA);
        pt.m_distance1 = depth;
        addManifoldPoint(pt);
    }
    
    /**
     * Add a contact point with flag.
     */
    public void addManifoldPoint(btManifoldPoint newPoint, boolean isSwapped) {
        // Find existing point or add new one
        int insertIndex = -1;
        for (int i = 0; i < m_cachedPoints; i++) {
            if (m_contactPointCache.size() > i) {
                btManifoldPoint pt = m_contactPointCache.get(i);
                if (pt.m_invalidContact) {
                    insertIndex = i;
                    m_contactPointCache.set(i, newPoint);
                    return;
                }
            }
        }

        // Add new point if there's room
        if (m_cachedPoints < MAX_CONTACT_MANIFOLD_CACHE_SIZE) {
            if (insertIndex < 0) {
                m_contactPointCache.add(newPoint);
                m_cachedPoints++;
            }
        }
    }

    /**
     * Add a contact manifold point.
     */
    public void addManifoldPoint(btManifoldPoint newPoint) {
        addManifoldPoint(newPoint, false);
    }

    /**
     * Get contact point by index.
     */
    public btManifoldPoint getContactPoint(int index) {
        if (index >= 0 && index < m_contactPointCache.size()) {
            return m_contactPointCache.get(index);
        }
        return null;
    }
    
    /**
     * Refresh contact points.
     */
    public void refreshContactPoints(btTransform trA, btTransform trB) {
        // Refresh contact points based on new transforms
    }
    
    /**
     * Get bottom friction.
     */
    public double getBottomPointer() {
        return 0.0;
    }
    
    /**
     * Get top friction.
     */
    public double getTopPointer() {
        return 0.0;
    }
    
    /**
     * Clear friction.
     */
    public void clearFriction(Object body0, Object body1, double threshold) {
    }
    
    /**
     * Clear cached rotation data.
     */
    public void clearCachedRotationData() {
    }
    
    /**
     * Set contact processing threshold.
     */
    public void setContactProcessingThreshold(double threshold) {
        m_contactProcessingThreshold = (int) threshold;
    }
    
    /**
     * Get contact breaking threshold.
     */
    public double getContactBreakingThreshold() {
        return m_contactBreakingThreshold;
    }
}
