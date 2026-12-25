/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btPairCachingGhostObject}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btHashedOverlappingPairCache;

/**
 * Pure-Java port of Bullet3's {@code btPairCachingGhostObject}.
 * 
 * Ghost object that uses a hashed pair cache for overlap tracking.
 */
public class btPairCachingGhostObject extends btGhostObject {
    
    protected btHashedOverlappingPairCache m_hashPairCache;
    
    public btPairCachingGhostObject() {
        super();
        m_hashPairCache = new btHashedOverlappingPairCache();
    }
    
    /**
     * Internal method for adding overlapping object via broadphase.
     */
    @Override
    public void addOverlappingObjectInternal(btBroadphaseProxy thisProxy, btBroadphaseProxy otherProxy) {
        super.addOverlappingObjectInternal(thisProxy, otherProxy);
        m_hashPairCache.addOverlappingPair(thisProxy, otherProxy);
    }
    
    /**
     * Internal method for removing overlapping object via broadphase.
     */
    @Override
    public void removeOverlappingObjectInternal(btBroadphaseProxy otherProxy, Object dispatcher, btBroadphaseProxy thisProxy) {
        super.removeOverlappingObjectInternal(otherProxy, dispatcher, thisProxy);
        if (dispatcher instanceof btDispatcher) {
            m_hashPairCache.removeOverlappingPair(thisProxy, otherProxy, (btDispatcher) dispatcher);
        }
    }
    
    /**
     * Get the pair cache.
     */
    public btHashedOverlappingPairCache getOverlappingPairCache() {
        return m_hashPairCache;
    }
}
