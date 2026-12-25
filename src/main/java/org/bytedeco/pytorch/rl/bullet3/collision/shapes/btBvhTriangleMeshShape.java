/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btBvhTriangleMeshShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.collision.btTriangleCallback;
import org.bytedeco.pytorch.rl.bullet3.collision.btTriangleMesh;
import org.bytedeco.pytorch.rl.bullet3.collision.btTriangleMeshShape;
import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btBvhTriangleMeshShape}.
 * 
 * Triangle mesh shape with optimized BVH (Bounding Volume Hierarchy)
 * for efficient collision queries against large triangle meshes.
 */
public class btBvhTriangleMeshShape extends btTriangleMeshShape {
    
    // BVH data
    protected btOptimizedBvh m_bvh = null;
    protected boolean m_useQuantizedAabbCompression = true;
    
    // BVH AABB bounds
    protected btVector3 m_bvhAabbMin = new btVector3();
    protected btVector3 m_bvhAabbMax = new btVector3();
    
    // Triangle info map
    protected boolean m_triangleInfoMapEnabled = false;
    protected btTriangleInfoMap m_triangleInfoMap = null;
    
    // Mesh data
    protected List<btVector3[]> m_triangles = new ArrayList<>();
    protected List<int[]> m_indices = new ArrayList<>();
    
    /**
     * Create BVH triangle mesh shape.
     */
    public btBvhTriangleMeshShape() {
        super(new btTriangleMesh());
        m_bvh = new btOptimizedBvh();
    }
    
    @Override
    public ShapeType getShapeType() {
        return ShapeType.TRIANGLE_MESH;
    }
    
    /**
     * Build BVH from the mesh.
     */
    public void buildBvh() {
        if (m_triangles.isEmpty()) return;
        
        // Build BVH
        int[] indices = new int[m_triangles.size()];
        for (int i = 0; i < indices.length; i++) {
            indices[i] = i;
        }
        m_bvh.build(m_triangles, indices);
        
        // Set BVH AABB
        m_bvhAabbMin.set(m_bvh.getAabbMin());
        m_bvhAabbMax.set(m_bvh.getAabbMax());
    }
    
    /**
     * Set mesh data.
     */
    public void setMeshData(List<btVector3[]> triangles, List<int[]> indices) {
        m_triangles = triangles;
        m_indices = indices;
        buildBvh();
    }
    
    /**
     * Add triangle to the mesh.
     */
    public void addTriangle(btVector3 v0, btVector3 v1, btVector3 v2) {
        m_triangles.add(new btVector3[] {v0.copy(), v1.copy(), v2.copy()});
    }
    
    /**
     * Process all triangles overlapping with AABB.
     * This is an overloaded method (not overriding the parent).
     */
    public void processAllTriangles(btTriangleCallback callback, btVector3 aabbMin, btVector3 aabbMax) {
        if (m_bvh == null || m_triangles.isEmpty()) return;
        
        // Find overlapping triangles using BVH
        List<Integer> overlapping = new ArrayList<>();
        m_bvh.aabbQuery(aabbMin, aabbMax, overlapping);
        
        // Process each overlapping triangle
        for (int triIndex : overlapping) {
            if (triIndex >= 0 && triIndex < m_triangles.size()) {
                btVector3[] triangle = m_triangles.get(triIndex);
                callback.processTriangle(triangle, 0, triIndex);
            }
        }
    }
    
    /**
     * Process all triangles (alternative signature for compatibility with btTriangleMeshShape.TriangleCallback).
     */
    public void processAllTriangles(btTriangleMeshShape.TriangleCallback callback,
                                   btVector3 aabbMin, btVector3 aabbMax) {
        if (m_bvh == null || m_triangles.isEmpty()) return;
        
        // Find overlapping triangles using BVH
        List<Integer> overlapping = new ArrayList<>();
        m_bvh.aabbQuery(aabbMin, aabbMax, overlapping);
        
        // Process each overlapping triangle
        for (int triIndex : overlapping) {
            if (triIndex >= 0 && triIndex < m_triangles.size()) {
                btVector3[] tri = m_triangles.get(triIndex);
                callback.processTriangle(tri[0], tri[1], tri[2], triIndex);
            }
        }
    }
    
    /**
     * Process all triangles (alternative signature for compatibility).
     */
    public void processAllTriangles(Object callback, btVector3 aabbMin, btVector3 aabbMax) {
        if (!(callback instanceof btTriangleCallback)) return;
        processAllTriangles((btTriangleCallback) callback, aabbMin, aabbMax);
    }
    
    /**
     * Set use quantized AABB compression.
     */
    public void setQuantizedAabbCompression(boolean use) {
        m_useQuantizedAabbCompression = use;
    }
    
    /**
     * Check if using quantized AABB compression.
     */
    public boolean getQuantizedAabbCompression() {
        return m_useQuantizedAabbCompression;
    }
    
    /**
     * Set BVH AABB bounds.
     */
    public void setBvhAabb(btVector3 aabbMin, btVector3 aabbMax) {
        m_bvhAabbMin.set(aabbMin);
        m_bvhAabbMax.set(aabbMax);
    }
    
    /**
     * Get BVH AABB min.
     */
    public btVector3 getBvhAabbMin() {
        return m_bvhAabbMin;
    }
    
    /**
     * Get BVH AABB max.
     */
    public btVector3 getBvhAabbMax() {
        return m_bvhAabbMax;
    }
    
    /**
     * Set triangle info map.
     */
    public void setTriangleInfoMap(btTriangleInfoMap infoMap) {
        m_triangleInfoMap = infoMap;
        m_triangleInfoMapEnabled = (infoMap != null);
    }
    
    /**
     * Get triangle info map.
     */
    public btTriangleInfoMap getTriangleInfoMap() {
        return m_triangleInfoMap;
    }
    
    /**
     * Check if triangle info map is enabled.
     */
    public boolean getTriangleInfoMapEnabled() {
        return m_triangleInfoMapEnabled;
    }
    
    /**
     * Get the BVH structure.
     */
    public btOptimizedBvh getBvh() {
        return m_bvh;
    }
    
    /**
     * Get number of triangles.
     */
    public int getNumTriangles() {
        return m_triangles.size();
    }
    
    /**
     * Get number of sub parts.
     */
    public int getNumSubParts() {
        return m_triangles.size();
    }
    
    @Override
    public void recalculateLocalAabb() {
        if (m_triangles.isEmpty()) {
            m_localAabbMin.set(0, 0, 0);
            m_localAabbMax.set(0, 0, 0);
            return;
        }
        
        btVector3 min = new btVector3(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE);
        btVector3 max = new btVector3(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE);
        
        for (btVector3[] tri : m_triangles) {
            for (btVector3 v : tri) {
                min.setX(Math.min(min.x(), v.x()));
                min.setY(Math.min(min.y(), v.y()));
                min.setZ(Math.min(min.z(), v.z()));
                max.setX(Math.max(max.x(), v.x()));
                max.setY(Math.max(max.y(), v.y()));
                max.setZ(Math.max(max.z(), v.z()));
            }
        }
        
        m_localAabbMin.set(min);
        m_localAabbMax.set(max);
    }
    
    @Override
    public String toString() {
        return "BvhTriangleMeshShape(triangles=" + getNumTriangles() + ")";
    }
}
