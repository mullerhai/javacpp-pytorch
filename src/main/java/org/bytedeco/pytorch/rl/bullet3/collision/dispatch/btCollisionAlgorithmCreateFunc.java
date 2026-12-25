/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionAlgorithmCreateFunc}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithm;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithmConstructionInfo;

/**
 * Pure-Java port of Bullet3's {@code btCollisionAlgorithmCreateFunc}.
 * 
 * Used by the btCollisionDispatcher to register and create instances for btCollisionAlgorithm.
 */
public class btCollisionAlgorithmCreateFunc {
    
    public boolean m_swapped = false;
    
    public btCollisionAlgorithmCreateFunc() {
    }
    
    /**
     * Create a collision algorithm instance.
     */
    public btCollisionAlgorithm CreateCollisionAlgorithm(
            btCollisionAlgorithmConstructionInfo ci,
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap) {
        return null;
    }
    
    public void setSwapped(boolean swapped) {
        m_swapped = swapped;
    }
    
    public boolean getSwapped() {
        return m_swapped;
    }
}
