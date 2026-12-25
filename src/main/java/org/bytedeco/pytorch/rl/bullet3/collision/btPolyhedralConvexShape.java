/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btPolyhedralConvexShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btPolyhedralConvexShape}.
 */
public abstract class btPolyhedralConvexShape extends btConvexShape {
    
    public btPolyhedralConvexShape(int shapeType) {
        super(shapeType);
    }
    
    /**
     * Get number of vertices.
     */
    public abstract int getNumVertices();
    
    /**
     * Get number of edges.
     */
    public abstract int getNumEdges();
    
    /**
     * Get number of planes.
     */
    public abstract int getNumPlanes();
    
    /**
     * Get an edge.
     */
    public abstract void getEdge(int i, btVector3 pa, btVector3 pb);
    
    /**
     * Get a plane.
     */
    public abstract void getPlane(btVector3 planeNormal, btVector3 planeSupport, int index);
    
    /**
     * Check if point is inside.
     */
    public abstract boolean isInside(btVector3 pt, double tolerance);
    
    /**
     * Get vertex.
     */
    public void getVertex(int index, btVector3 vertex) {
        vertex.set(0, 0, 0);
    }
}
