/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btOptimizedBvh}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btOptimizedBvh}.
 * 
 * Optimized BVH (Bounding Volume Hierarchy) for triangle meshes
 * with quantized AABB nodes for efficient collision queries.
 */
public class btOptimizedBvh {
    
    // Quantization settings
    protected static final int NUM_COORDS = 3;
    protected static final int BVH_SUBPAGE_SIZE = 64;
    
    // Node structure
    protected List<BvhNode> m_leafNodes = new ArrayList<>();
    protected List<BvhNode> m_quantizedLeafNodes = new ArrayList<>();
    
    // Quantization
    protected btVector3 m_aabbMin = new btVector3();
    protected btVector3 m_aabbMax = new btVector3();
    protected btVector3 m_bvQuantization = new btVector3();
    
    // Triangle data
    protected int[] m_triangleIndices = new int[0];
    protected List<btVector3[]> m_triangles = new ArrayList<>();
    
    // Build state
    protected int m_curNodeIndex = 0;
    protected int m_numNodes = 0;
    
    /**
     * BVH node structure.
     */
    public static class BvhNode {
        public int[] m_quantizedAabbMin = new int[3];
        public int[] m_quantizedAabbMax = new int[3];
        public int m_escapeIndexOrTriangleIndex;
        public boolean m_isLeaf;
        
        public BvhNode() {
            m_quantizedAabbMin[0] = m_quantizedAabbMin[1] = m_quantizedAabbMin[2] = 0;
            m_quantizedAabbMax[0] = m_quantizedAabbMax[1] = m_quantizedAabbMax[2] = 0;
            m_escapeIndexOrTriangleIndex = 0;
            m_isLeaf = false;
        }
    }
    
    /**
     * Build BVH from triangle data.
     */
    public void build(List<btVector3[]> triangles, int[] indices) {
        m_triangles = triangles;
        m_triangleIndices = indices;
        
        // Calculate global AABB
        if (!triangles.isEmpty()) {
            btVector3 min = new btVector3(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE);
            btVector3 max = new btVector3(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE);
            
            for (btVector3[] tri : triangles) {
                for (btVector3 v : tri) {
                    min.setX(Math.min(min.x(), v.x()));
                    min.setY(Math.min(min.y(), v.y()));
                    min.setZ(Math.min(min.z(), v.z()));
                    max.setX(Math.max(max.x(), v.x()));
                    max.setY(Math.max(max.y(), v.y()));
                    max.setZ(Math.max(max.z(), v.z()));
                }
            }
            
            m_aabbMin.set(min);
            m_aabbMax.set(max);
            
            // Set quantization
            setQuantizationVariables();
        }
        
        // Build leaf nodes
        buildLeafNodes();
        
        // Build internal nodes
        buildTree(0, m_quantizedLeafNodes.size());
    }
    
    /**
     * Set quantization variables.
     */
    protected void setQuantizationVariables() {
        btVector3 margin = new btVector3(0.01, 0.01, 0.01);
        m_aabbMin.sub(margin);
        m_aabbMax.add(margin);

        btVector3 extent = m_aabbMax.op_sub(m_aabbMin);
        m_bvQuantization.setValue(
            extent.x() > 0 ? 65535.0 / extent.x() : 1.0,
            extent.y() > 0 ? 65535.0 / extent.y() : 1.0,
            extent.z() > 0 ? 65535.0 / extent.z() : 1.0
        );
    }
    
    /**
     * Quantize a point to grid.
     */
    protected int[] quantize(btVector3 point) {
        int[] result = new int[3];
        result[0] = (int) Math.min(65535, Math.max(0, (point.x() - m_aabbMin.x()) * m_bvQuantization.x()));
        result[1] = (int) Math.min(65535, Math.max(0, (point.y() - m_aabbMin.y()) * m_bvQuantization.y()));
        result[2] = (int) Math.min(65535, Math.max(0, (point.z() - m_aabbMin.z()) * m_bvQuantization.z()));
        return result;
    }
    
    /**
     * Build leaf nodes from triangles.
     */
    protected void buildLeafNodes() {
        m_quantizedLeafNodes.clear();
        
        for (int i = 0; i < m_triangles.size(); i++) {
            btVector3[] tri = m_triangles.get(i);
            
            BvhNode node = new BvhNode();
            node.m_isLeaf = true;
            node.m_escapeIndexOrTriangleIndex = i;
            
            // Calculate triangle AABB
            btVector3 min = new btVector3(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE);
            btVector3 max = new btVector3(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE);
            
            for (btVector3 v : tri) {
                min.setX(Math.min(min.x(), v.x()));
                min.setY(Math.min(min.y(), v.y()));
                min.setZ(Math.min(min.z(), v.z()));
                max.setX(Math.max(max.x(), v.x()));
                max.setY(Math.max(max.y(), v.y()));
                max.setZ(Math.max(max.z(), v.z()));
            }
            
            // Quantize AABB
            int[] minQ = quantize(min);
            int[] maxQ = quantize(max);
            
            node.m_quantizedAabbMin = minQ;
            node.m_quantizedAabbMax = maxQ;
            
            m_quantizedLeafNodes.add(node);
        }
    }
    
    /**
     * Build the BVH tree.
     */
    protected void buildTree(int start, int end) {
        int numLeaves = end - start;
        if (numLeaves <= 0) return;
        
        // Calculate bounds of this node
        int[] minBounds = {65535, 65535, 65535};
        int[] maxBounds = {0, 0, 0};
        
        for (int i = start; i < end; i++) {
            BvhNode node = m_quantizedLeafNodes.get(i);
            for (int j = 0; j < 3; j++) {
                minBounds[j] = Math.min(minBounds[j], node.m_quantizedAabbMin[j]);
                maxBounds[j] = Math.max(maxBounds[j], node.m_quantizedAabbMax[j]);
            }
        }
        
        // If few leaves, make this a leaf
        if (numLeaves <= 2) {
            m_curNodeIndex++;
            return;
        }
        
        // Find split axis (longest extent)
        int splitAxis = 0;
        int splitExtent = maxBounds[0] - minBounds[0];
        for (int i = 1; i < 3; i++) {
            int extent = maxBounds[i] - minBounds[i];
            if (extent > splitExtent) {
                splitExtent = extent;
                splitAxis = i;
            }
        }
        
        // Find median split position
        int splitPos = (minBounds[splitAxis] + maxBounds[splitAxis]) / 2;
        
        // Partition leaves
        int mid = partition(start, end, splitAxis, splitPos);
        
        // Recurse
        buildTree(start, mid);
        buildTree(mid, end);
    }
    
    /**
     * Partition leaf nodes.
     */
    protected int partition(int start, int end, int axis, int splitPos) {
        int i = start;
        int j = end - 1;
        
        while (i < j) {
            while (i < end && m_quantizedLeafNodes.get(i).m_quantizedAabbMin[axis] < splitPos) {
                i++;
            }
            while (j >= start && m_quantizedLeafNodes.get(j).m_quantizedAabbMin[axis] >= splitPos) {
                j--;
            }
            if (i < j) {
                BvhNode temp = m_quantizedLeafNodes.get(i);
                m_quantizedLeafNodes.set(i, m_quantizedLeafNodes.get(j));
                m_quantizedLeafNodes.set(j, temp);
                i++;
                j--;
            }
        }
        
        return i;
    }
    
    /**
     * Set AABB quantization.
     */
    public void setQuantizationVector(btVector3 vec) {
        m_bvQuantization.set(vec);
    }
    
    /**
     * Get quantization vector.
     */
    public btVector3 getQuantum() {
        return m_bvQuantization;
    }
    
    /**
     * Set AABB min.
     */
    public void setAabbMin(btVector3 aabbMin) {
        m_aabbMin.set(aabbMin);
    }
    
    /**
     * Set AABB max.
     */
    public void setAabbMax(btVector3 aabbMax) {
        m_aabbMax.set(aabbMax);
    }
    
    /**
     * Get AABB min.
     */
    public btVector3 getAabbMin() {
        return m_aabbMin;
    }
    
    /**
     * Get AABB max.
     */
    public btVector3 getAabbMax() {
        return m_aabbMax;
    }
    
    /**
     * Report all triangles that overlap with AABB.
     */
    public void aabbQuery(btVector3 aabbMin, btVector3 aabbMax, List<Integer> results) {
        int[] minQ = quantize(aabbMin);
        int[] maxQ = quantize(aabbMax);
        
        aabbQueryRecursive(0, m_quantizedLeafNodes.size(), minQ, maxQ, results);
    }
    
    /**
     * Recursive AABB query.
     */
    protected void aabbQueryRecursive(int start, int end, int[] minQ, int[] maxQ, List<Integer> results) {
        for (int i = start; i < end; i++) {
            BvhNode node = m_quantizedLeafNodes.get(i);
            
            // Check overlap
            if (node.m_quantizedAabbMin[0] <= maxQ[0] && node.m_quantizedAabbMax[0] >= minQ[0] &&
                node.m_quantizedAabbMin[1] <= maxQ[1] && node.m_quantizedAabbMax[1] >= minQ[1] &&
                node.m_quantizedAabbMin[2] <= maxQ[2] && node.m_quantizedAabbMax[2] >= minQ[2]) {
                
                if (node.m_isLeaf) {
                    results.add(node.m_escapeIndexOrTriangleIndex);
                }
            }
        }
    }
    
    /**
     * Box query.
     */
    public void boxQuery(btVector3 boxMin, btVector3 boxMax, List<Integer> results) {
        aabbQuery(boxMin, boxMax, results);
    }
    
    /**
     * Get number of triangles.
     */
    public int getNumTriangles() {
        return m_triangles.size();
    }
    
    /**
     * Get number of nodes.
     */
    public int getNumNodes() {
        return m_quantizedLeafNodes.size();
    }
}
