/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btBroadphaseProxy}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btBroadphaseProxy}.
 */
public class btBroadphaseProxy {
    
    // Collision filter groups
    public static final int DefaultFilter = 1;
    public static final int StaticFilter = 2;
    public static final int KinematicFilter = 4;
    public static final int DebrisFilter = 8;
    public static final int SensorTrigger = 16;
    public static final int CharacterFilter = 32;
    public static final int AllFilter = -1;
    
    // AABB
    public final btVector3 m_aabbMin = new btVector3();
    public final btVector3 m_aabbMax = new btVector3();
    
    // Collision filter
    public int m_collisionFilterGroup = DefaultFilter;
    public int m_collisionFilterMask = AllFilter;
    
    // Client object (back pointer)
    public Object m_clientObject = null;
    
    // Unique ID
    public int m_uniqueId = 0;
    
    // Handle for array access
    public int m_handle = 0;
    
    public btBroadphaseProxy() {
    }
    
    public btBroadphaseProxy(btVector3 aabbMin, btVector3 aabbMax, Object clientObject) {
        m_aabbMin.set(aabbMin);
        m_aabbMax.set(aabbMax);
        m_clientObject = clientObject;
    }
    
    /**
     * Get unique ID.
     */
    public int getUid() {
        return m_uniqueId;
    }
    
    /**
     * Check if AABB is overlapping with another proxy.
     */
    public boolean isAabbOverlapping(btBroadphaseProxy other) {
        return m_aabbMin.x() <= other.m_aabbMax.x() &&
               m_aabbMax.x() >= other.m_aabbMin.x() &&
               m_aabbMin.y() <= other.m_aabbMax.y() &&
               m_aabbMax.y() >= other.m_aabbMin.y() &&
               m_aabbMin.z() <= other.m_aabbMax.z() &&
               m_aabbMax.z() >= other.m_aabbMin.z();
    }
    
    /**
     * Check if needs collision with another proxy.
     */
    public boolean needsCollision(btBroadphaseProxy other) {
        boolean collides = (m_collisionFilterGroup & other.m_collisionFilterMask) != 0;
        collides = collides && (other.m_collisionFilterGroup & m_collisionFilterMask) != 0;
        return collides;
    }
}
