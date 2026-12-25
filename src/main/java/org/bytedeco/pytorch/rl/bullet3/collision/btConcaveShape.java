/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConcaveShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btConcaveShape}.
 */
public abstract class btConcaveShape extends btCollisionShape {
    
    public btConcaveShape(int shapeType) {
        super(shapeType);
    }
    
    /**
     * Process all triangles in AABB.
     */
    public void processAllTriangles(Object callback, btVector3 aabbMin, btVector3 aabbMax) {
    }
    
    /**
     * Recalculate local AABB.
     */
    public abstract void recalculateLocalAabb();
}
