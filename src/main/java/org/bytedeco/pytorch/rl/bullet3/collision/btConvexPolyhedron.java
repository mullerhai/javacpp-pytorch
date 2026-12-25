/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexPolyhedron}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;

/**
 * Pure-Java port of Bullet3's {@code btConvexPolyhedron}.
 */
public class btConvexPolyhedron {
    
    public static class Face {
        public List<Integer> m_indices = new ArrayList<>();
        public int m_planeIndex = -1;
    }
    
    public List<btVector3> m_vertices = new ArrayList<>();
    public List<List<Integer>> m_faces = new ArrayList<>();
    public List<btVector3> m_planeEquations = new ArrayList<>();
    
    // Optional local AABB
    public btVector3 m_localCenter = new btVector3();
    public btVector3 m_extents = new btVector3();
    public double m_radius = 0.0;
    public int m_uniqueEdges = 0;
    
    public btConvexPolyhedron() {
    }
    
    /**
     * Get number of vertices.
     */
    public int getNumVertices() {
        return m_vertices.size();
    }
    
    /**
     * Get number of faces.
     */
    public int getNumFaces() {
        return m_faces.size();
    }
    
    /**
     * Get number of edges.
     */
    public int getNumEdges() {
        return m_uniqueEdges;
    }
    
    /**
     * Initialize from shape.
     */
    public void initialize(btConvexShape shape, int numVertices, int numFaces) {
        m_vertices.clear();
        m_faces.clear();
        m_planeEquations.clear();
    }
    
    /**
     * Project onto axis.
     */
    public void project(btTransform trans, btVector3 dir, double[] min, double[] max) {
        if (m_vertices.isEmpty()) {
            min[0] = 0;
            max[0] = 0;
            return;
        }
        
        btVector3 v = new btVector3();
        v.set(trans.transform(m_vertices.get(0)));
        double dmin = v.dot(dir);
        double dmax = dmin;
        
        for (int i = 1; i < m_vertices.size(); i++) {
            v.set(trans.transform(m_vertices.get(i)));
            double d = v.dot(dir);
            dmin = Math.min(dmin, d);
            dmax = Math.max(dmax, d);
        }
        
        min[0] = dmin;
        max[0] = dmax;
    }
}
