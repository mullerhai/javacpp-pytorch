/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btConvexShape}.
 */
public abstract class btConvexShape extends btCollisionShape {
    
    /**
     * Constructor with ShapeType enum.
     */
    public btConvexShape(ShapeType shapeType) {
        super(0.04);
        m_shapeType = shapeType;
    }
    
    public btConvexShape(int shapeType) {
        super(shapeType);
    }
    
    @Override
    public boolean isConvex() {
        return true;
    }
    
    /**
     * Get the local supporting vertex without margin.
     */
    public abstract btVector3 localGetSupportingVertex(btVector3 vec);
    
    /**
     * Batch support without margin.
     */
    public void batchedUnitVectorGetSupportingVertexWithoutMargin(btVector3[] vectors, btVector3[] supportVerticesOut, int numVectors) {
        for (int i = 0; i < numVectors; i++) {
            supportVerticesOut[i] = localGetSupportingVertex(vectors[i]);
        }
    }
    
    /**
     * Get margin.
     */
    public double getMargin() {
        return m_collisionMargin;
    }
    
    /**
     * Set margin.
     */
    public void setMargin(double margin) {
        m_collisionMargin = margin;
    }
    
    /**
     * Get margin without margin offset.
     */
    public double getMarginL() {
        return m_collisionMargin;
    }
    
    /**
     * Get local bounds.
     */
    public void getLocalScaling(btVector3 scaling) {
        scaling.set(m_localScaling);
    }
    
    /**
     * Set local scaling.
     */
    public void setLocalScaling(btVector3 scaling) {
        m_localScaling.set(scaling);
    }
    
    /**
     * Implicitly calculate local oriented bounding box.
     */
    public void implicitGetLocalSupportingVertex(btVector3 vec, double margin, btVector3 supporting) {
        supporting.set(localGetSupportingVertex(vec));
    }
}
