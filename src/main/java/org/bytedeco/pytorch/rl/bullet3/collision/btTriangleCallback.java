/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btTriangleCallback}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btTriangleCallback}.
 * 
 * Interface for iterating over triangles in concave shapes.
 */
public interface btTriangleCallback {
    
    /**
     * Process a single triangle.
     * 
     * @param triangle Array of 3 vertices forming the triangle
     * @param partId Triangle mesh part ID
     * @param triangleIndex Index of the triangle
     */
    void processTriangle(btVector3[] triangle, int partId, int triangleIndex);
}
