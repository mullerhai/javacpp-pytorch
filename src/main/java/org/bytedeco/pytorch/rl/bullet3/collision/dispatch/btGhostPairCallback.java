/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btGhostPairCallback}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btOverlappingPairCallback;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Pure-Java port of Bullet3's {@code btGhostPairCallback}.
 * 
 * Forwards adding and removal of overlapping pairs from broadphase to ghost objects.
 */
public class btGhostPairCallback extends btOverlappingPairCallback {
    
    public btGhostPairCallback() {
    }
    
    @Override
    public btBroadphasePair addOverlappingPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        btCollisionObject colObj0 = (btCollisionObject) proxy0.m_clientObject;
        btCollisionObject colObj1 = (btCollisionObject) proxy1.m_clientObject;
        
        btGhostObject ghost0 = btGhostObject.upcast(colObj0);
        btGhostObject ghost1 = btGhostObject.upcast(colObj1);
        
        if (ghost0 != null) {
            ghost0.addOverlappingObjectInternal(proxy1, proxy0);
        }
        if (ghost1 != null) {
            ghost1.addOverlappingObjectInternal(proxy0, proxy1);
        }
        
        return null;
    }
    
    @Override
    public Object removeOverlappingPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1, btDispatcher dispatcher) {
        btCollisionObject colObj0 = (btCollisionObject) proxy0.m_clientObject;
        btCollisionObject colObj1 = (btCollisionObject) proxy1.m_clientObject;
        
        btGhostObject ghost0 = btGhostObject.upcast(colObj0);
        btGhostObject ghost1 = btGhostObject.upcast(colObj1);
        
        if (ghost0 != null) {
            ghost0.removeOverlappingObjectInternal(proxy1, dispatcher, proxy0);
        }
        if (ghost1 != null) {
            ghost1.removeOverlappingObjectInternal(proxy0, dispatcher, proxy1);
        }
        
        return null;
    }
    
    @Override
    public void removeOverlappingPairsContainingProxy(btBroadphaseProxy proxy0, btDispatcher dispatcher) {
        // Need to track all ghost objects and call them here
    }
}
