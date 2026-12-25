/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btEmptyCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;

/**
 * Pure-Java port of Bullet3's {@code btEmptyCollisionAlgorithm}.
 * 
 * Empty collision algorithm for shapes that don't need collision detection.
 */
public class btEmptyCollisionAlgorithm extends btCollisionAlgorithm {
    
    /**
     * Create empty algorithm.
     */
    public btEmptyCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    @Override
    public void processCollision(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        // No collision detection needed
    }
    
    @Override
    public double calculateTimeOfImpact(
            btCollisionObject body0,
            btCollisionObject body1,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        return 1.0;
    }
}
