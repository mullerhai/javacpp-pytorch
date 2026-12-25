/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btOverlappingPairCache}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btDispatcher;

/**
 * Pure-Java port of Bullet3's {@code btOverlappingPairCache}.
 * 
 * Provides interface for overlapping pair management.
 */
public abstract class btOverlappingPairCache extends btOverlappingPairCallback {
    
    public btOverlappingPairCache() {
        super();
    }
    
    /**
     * Get overlapping pair array.
     */
    public abstract btBroadphasePair[] getOverlappingPairArrayPtr();
    
    /**
     * Get overlapping pair array as list.
     */
    public abstract List<btBroadphasePair> getOverlappingPairArray();
    
    /**
     * Clean an overlapping pair.
     */
    public abstract void cleanOverlappingPair(btBroadphasePair pair, btDispatcher dispatcher);
    
    /**
     * Get number of overlapping pairs.
     */
    public abstract int getNumOverlappingPairs();
    
    /**
     * Check if two proxies need broadphase collision.
     */
    public abstract boolean needsBroadphaseCollision(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1);
    
    /**
     * Get overlap filter callback.
     */
    public abstract btOverlapFilterCallback getOverlapFilterCallback();
    
    /**
     * Set overlap filter callback.
     */
    public abstract void setOverlapFilterCallback(btOverlapFilterCallback callback);
    
    /**
     * Clean proxy from all pairs.
     */
    public abstract void cleanProxyFromPairs(btBroadphaseProxy proxy, btDispatcher dispatcher);
    
    /**
     * Process all overlapping pairs.
     */
    public abstract void processAllOverlappingPairs(btOverlapCallback callback, btDispatcher dispatcher);
    
    /**
     * Find a pair.
     */
    public abstract btBroadphasePair findPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1);
    
    /**
     * Check if deferred removal is used.
     */
    public abstract boolean hasDeferredRemoval();
    
    /**
     * Set internal ghost pair callback.
     */
    public abstract void setInternalGhostPairCallback(btOverlappingPairCallback ghostPairCallback);
    
    /**
     * Sort overlapping pairs.
     */
    public abstract void sortOverlappingPairs(btDispatcher dispatcher);
    
    /**
     * Interface for overlap callbacks.
     */
    public interface btOverlapCallback {
        boolean processOverlap(btBroadphasePair pair);
    }
    
    /**
     * Interface for overlap filter callbacks.
     */
    public interface btOverlapFilterCallback {
        boolean needBroadphaseCollision(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1);
    }
}
