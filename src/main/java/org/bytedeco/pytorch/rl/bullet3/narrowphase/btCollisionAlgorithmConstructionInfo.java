/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionAlgorithmConstructionInfo}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

/**
 * Pure-Java port of Bullet3's {@code btCollisionAlgorithmConstructionInfo}.
 */
public class btCollisionAlgorithmConstructionInfo {
    
    public Object m_dispatcher1 = null;
    public btPersistentManifold m_manifold = null;
    
    public btCollisionAlgorithmConstructionInfo() {
    }
    
    public btCollisionAlgorithmConstructionInfo(Object dispatcher, int temp) {
        m_dispatcher1 = dispatcher;
    }
}
