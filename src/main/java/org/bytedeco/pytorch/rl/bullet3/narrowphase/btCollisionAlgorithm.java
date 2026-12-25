/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;

/**
 * Pure-Java port of Bullet3's {@code btCollisionAlgorithm}.
 */
public class btCollisionAlgorithm {
    
    protected Object m_dispatcher = null;
    
    public btCollisionAlgorithm() {
    }
    
    public btCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        m_dispatcher = ci.m_dispatcher1;
    }
    
    /**
     * Process collision between two objects.
     */
    public void processCollision(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
    }
    
    /**
     * Calculate time of impact.
     */
    public double calculateTimeOfImpact(
            btCollisionObject body0,
            btCollisionObject body1,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        return 1.0;
    }
    
    /**
     * Get all contact manifolds.
     */
    public void getAllContactManifolds(btManifoldArray manifoldArray) {
    }
}
