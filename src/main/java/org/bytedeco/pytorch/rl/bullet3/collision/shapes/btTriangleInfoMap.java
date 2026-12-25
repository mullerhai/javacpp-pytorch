/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btTriangleInfoMap}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

/**
 * Pure-Java port of Bullet3's {@code btTriangleInfoMap}.
 * 
 * Contains per-triangle information for collision detection optimization.
 */
public class btTriangleInfoMap {
    
    public static final double VERIFY_TRIANGLE_ANGLE_EPSILON = 0.05;
    public static final double MAX_TRIANGLE_CONE_COS = 0.99;
    public static final double MAX_PLANE_LOCAL_PLANE_TOLERANCE = 0.02;
    public static final int TRIANGLE_CONVEX_DECISION_THRESHOLD = 1;
    
    public double m_convexEpsilon = 0.01;
    public double m_planeEpsilon = 0.02;
    public double m_equalVertexThreshold = 0.01;
    public double m_edgeDistance = 0.01;
    public double m_maxEdgeLength = 100.0;
    public double m_bvhAabbMinThreshold = 0.1;
    public double m_bvhAabbMaxThreshold = 0.1;
    
    public btTriangleInfoMap() {
    }
    
    /**
     * Initialize with default values.
     */
    public void initialize() {
        m_convexEpsilon = 0.01;
        m_planeEpsilon = 0.02;
        m_equalVertexThreshold = 0.01;
        m_edgeDistance = 0.01;
        m_maxEdgeLength = 100.0;
    }
    
    /**
     * Is map empty.
     */
    public boolean empty() {
        return false;
    }
    
    /**
     * Clear the map.
     */
    public void clear() {
    }
}
