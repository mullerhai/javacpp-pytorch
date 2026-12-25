/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btActionInterface}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics;

/**
 * Pure-Java port of Bullet3's {@code btActionInterface}.
 */
public interface btActionInterface {
    
    /**
     * Update action.
     */
    void updateAction(Object collisionWorld, double step);
    
    /**
     * Debug draw.
     */
    void debugDraw(Object debugDrawer);
}
