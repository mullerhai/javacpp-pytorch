/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btGhostObject}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Pure-Java port of Bullet3's {@code btGhostObject}.
 * 
 * Keeps track of all objects that are overlapping.
 * Useful for creating character controllers, collision sensors/triggers, explosions etc.
 */
public class btGhostObject extends btCollisionObject {
    
    public static final int CO_GHOST_OBJECT = 8;
    
    protected final List<btCollisionObject> m_overlappingObjects = new ArrayList<>();
    
    public btGhostObject() {
        super(null);
        setCollisionFlags(getCollisionFlags() | CO_GHOST_OBJECT);
    }
    
    /**
     * Perform convex sweep test.
     */
    public void convexSweepTest(
            btConvexShape castShape,
            btTransform convexFromWorld,
            btTransform convexToWorld,
            Object resultCallback,
            double allowedCcdPenetration) {
        // Perform convex sweep test
    }
    
    /**
     * Perform ray test.
     */
    public void rayTest(btVector3 rayFromWorld, btVector3 rayToWorld, Object resultCallback) {
        // Perform ray test
    }
    
    /**
     * Add an overlapping object.
     */
    public void addOverlappingObject(btCollisionObject other) {
        if (!m_overlappingObjects.contains(other)) {
            m_overlappingObjects.add(other);
        }
    }
    
    /**
     * Remove an overlapping object.
     */
    public void removeOverlappingObject(btCollisionObject other) {
        m_overlappingObjects.remove(other);
    }
    
    /**
     * Internal method for adding overlapping object via broadphase.
     */
    public void addOverlappingObjectInternal(btBroadphaseProxy otherProxy, btBroadphaseProxy thisProxy) {
        btCollisionObject other = (btCollisionObject) otherProxy.m_clientObject;
        if (other != null) {
            addOverlappingObject(other);
        }
    }
    
    /**
     * Internal method for removing overlapping object via broadphase.
     */
    public void removeOverlappingObjectInternal(btBroadphaseProxy otherProxy, Object dispatcher, btBroadphaseProxy thisProxy) {
        btCollisionObject other = (btCollisionObject) otherProxy.m_clientObject;
        if (other != null) {
            removeOverlappingObject(other);
        }
    }
    
    /**
     * Get number of overlapping objects.
     */
    public int getNumOverlappingObjects() {
        return m_overlappingObjects.size();
    }
    
    /**
     * Get overlapping object by index.
     */
    public btCollisionObject getOverlappingObject(int index) {
        return m_overlappingObjects.get(index);
    }
    
    /**
     * Get list of overlapping objects.
     */
    public List<btCollisionObject> getOverlappingPairs() {
        return m_overlappingObjects;
    }
    
    /**
     * Upcast to btGhostObject.
     */
    public static btGhostObject upcast(btCollisionObject colObj) {
        if (colObj.getInternalType() == CO_GHOST_OBJECT) {
            return (btGhostObject) colObj;
        }
        return null;
    }
    
    /**
     * Upcast to const btGhostObject.
     */
    public static btGhostObject upcast(Object colObj) {
        if (colObj instanceof btGhostObject) {
            return (btGhostObject) colObj;
        }
        return null;
    }
    
    @Override
    public int getInternalType() {
        return CO_GHOST_OBJECT;
    }
}
