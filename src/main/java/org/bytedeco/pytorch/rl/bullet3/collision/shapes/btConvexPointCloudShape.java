/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexPointCloudShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexHullShape;

/**
 * Pure-Java port of Bullet3's {@code btConvexPointCloudShape}.
 * 
 * Convex hull shape from a cloud of points.
 */
public class btConvexPointCloudShape extends btConvexHullShape {
    
    public btConvexPointCloudShape() {
        super();
    }
    
    /**
     * Set points and compute convex hull.
     */
    public btConvexPointCloudShape(List<btVector3> points) {
        super();
        for (btVector3 p : points) {
            addPoint(p);
        }
        recalculateLocalAabb();
    }
    
    /**
     * Set points with scaling.
     */
    public btConvexPointCloudShape(List<btVector3> points, btVector3 localScaling) {
        super();
        setLocalScaling(localScaling);
        for (btVector3 p : points) {
            addPoint(p);
        }
        recalculateLocalAabb();
    }
    
    @Override
    public String toString() {
        return "ConvexPointCloudShape(numPoints=" + getNumPoints() + ")";
    }
}
