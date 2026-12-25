/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionConfiguration}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

/**
 * Pure-Java port of Bullet3's {@code btCollisionConfiguration}.
 * 
 * Allows configuration of Bullet collision detection stack allocator size,
 * default collision algorithms, and persistent manifold pool size.
 */
public abstract class btCollisionConfiguration {
    
    /**
     * Get the persistent manifold pool allocator.
     */
    public abstract btPoolAllocator getPersistentManifoldPool();
    
    /**
     * Get the collision algorithm pool allocator.
     */
    public abstract btPoolAllocator getCollisionAlgorithmPool();
    
    /**
     * Get the collision algorithm create function for the given proxy types.
     */
    public abstract btCollisionAlgorithmCreateFunc getCollisionAlgorithmCreateFunc(int proxyType0, int proxyType1);
    
    /**
     * Get the closest points algorithm create function for the given proxy types.
     */
    public abstract btCollisionAlgorithmCreateFunc getClosestPointsAlgorithmCreateFunc(int proxyType0, int proxyType1);
}
