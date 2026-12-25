/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btDispatcher}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithm;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Pure-Java port of Bullet3's {@code btDispatcher}.
 * 
 * Interface for dispatching collision calculations for overlapping pairs.
 */
public interface btDispatcher {
    
    /**
     * Find collision algorithm for two bodies.
     */
    btCollisionAlgorithm findAlgorithm(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btPersistentManifold sharedManifold,
            int queryType);
    
    /**
     * Get new manifold for a pair of objects.
     */
    btPersistentManifold getNewManifold(Object b0, Object b1);
    
    /**
     * Release a manifold.
     */
    void releaseManifold(btPersistentManifold manifold);
    
    /**
     * Clear a manifold.
     */
    void clearManifold(btPersistentManifold manifold);
    
    /**
     * Check if two bodies need collision.
     */
    boolean needsCollision(btCollisionObject body0, btCollisionObject body1);
    
    /**
     * Check if two bodies need response.
     */
    boolean needsResponse(btCollisionObject body0, btCollisionObject body1);
    
    /**
     * Dispatch all collision pairs.
     */
    void dispatchAllCollisionPairs(Object pairCache, btDispatcherInfo dispatchInfo, btDispatcher dispatcher);
    
    /**
     * Get number of manifolds.
     */
    int getNumManifolds();
    
    /**
     * Get manifold by index.
     */
    btPersistentManifold getManifoldByIndexInternal(int index);
    
    /**
     * Get internal manifold pointer.
     */
    btPersistentManifold[] getInternalManifoldPointer();
    
    /**
     * Get internal manifold pool.
     */
    Object getInternalManifoldPool();
    
    /**
     * Allocate collision algorithm memory.
     */
    default Object allocateCollisionAlgorithm(int size) { return null; }
    
    /**
     * Free collision algorithm memory.
     */
    default void freeCollisionAlgorithm(Object ptr) {}
}
