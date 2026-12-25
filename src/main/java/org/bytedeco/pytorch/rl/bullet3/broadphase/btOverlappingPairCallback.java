/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btOverlappingPairCallback}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btDispatcher;

/**
 * Pure-Java port of Bullet3's {@code btOverlappingPairCallback}.
 */
public abstract class btOverlappingPairCallback {
    
    public btOverlappingPairCallback() {
    }
    
    /**
     * Add an overlapping pair.
     */
    public btBroadphasePair addOverlappingPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        return null;
    }
    
    /**
     * Remove an overlapping pair.
     */
    public Object removeOverlappingPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1, btDispatcher dispatcher) {
        return null;
    }
    
    /**
     * Remove all pairs containing a proxy.
     */
    public void removeOverlappingPairsContainingProxy(btBroadphaseProxy proxy0, btDispatcher dispatcher) {
    }
}
