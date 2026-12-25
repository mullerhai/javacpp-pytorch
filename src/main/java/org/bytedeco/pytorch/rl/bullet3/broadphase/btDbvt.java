/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btDbvt}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btDbvt}.
 * 
 * Dynamic AABB tree broadphase implementation for efficient collision
 * pair generation using recursive partitioning.
 */
public class btDbvt {
    
    // Volume types
    public static final int STATIC_BOUNDING_VOLUME = 0;
    public static final int DYNAMIC_BOUNDING_VOLUME = 1;
    
    // Stack types
    public static final int DOUBLE_STACK = 0;
    
    // Default parameters
    protected static final int MAX_STACK_DEPTH = 64;
    protected static final double MARGIN = 0.01;
    
    // Tree state
    protected btDbvtNode m_root = null;
    protected btDbvtNode m_free = null;
    protected int m_numNodes = 0;
    protected int m_numLeaf = 0;
    protected int m_maxStackDepth = MAX_STACK_DEPTH;
    protected int m_collisionRounds = 2;
    
    // Stats
    protected int m_updates = 0;
    protected int m_updatesNeeded = 0;
    protected int m_findMinLeaves = 0;
    protected int m_findMaxLeaves = 0;
    protected int m_depth = 0;
    
    /**
     * Node in the Dbvt tree.
     */
    public static class btDbvtNode {
        public btVector3 m_aabbMin;
        public btVector3 m_aabbMax;
        public btDbvtNode m_parent = null;
        
        // For leaf nodes, m_childs[0] contains user data (stored as int index)
        // For internal nodes, m_childs[0] and m_childs[1] are children
        public btDbvtNode m_childs0 = null;
        public btDbvtNode m_childs1 = null;
        
        public int m_data = 0;  // User data index for leaf nodes
        public byte m_bullet3DbvtVolumeType = DYNAMIC_BOUNDING_VOLUME;
        
        public btDbvtNode() {
            m_aabbMin = new btVector3();
            m_aabbMax = new btVector3();
        }
        
        public btDbvtNode(btVector3 min, btVector3 max) {
            m_aabbMin = new btVector3(min);
            m_aabbMax = new btVector3(max);
        }
        
        public boolean isLeaf() {
            return m_childs1 == null;
        }
    }
    
    public btDbvt() {
    }
    
    /**
     * Insert a leaf node into the tree.
     */
    public btDbvtNode insert(btVector3 aabbMin, btVector3 aabbMax, int userData) {
        btDbvtNode leaf = allocNode();
        leaf.m_aabbMin.set(aabbMin);
        leaf.m_aabbMax.set(aabbMax);
        leaf.m_data = userData;
        leaf.m_bullet3DbvtVolumeType = DYNAMIC_BOUNDING_VOLUME;
        
        if (m_root == null) {
            m_root = leaf;
            m_numNodes = 1;
            m_numLeaf = 1;
        } else {
            // Insert leaf into tree
            btDbvtNode sibling = findBestSibling(m_root, aabbMin, aabbMax);
            btDbvtNode parent = sibling.m_parent;
            
            btDbvtNode newNode = allocNode();
            newNode.m_parent = parent;
            newNode.m_aabbMin.set(
                Math.min(aabbMin.x(), sibling.m_aabbMin.x()),
                Math.min(aabbMin.y(), sibling.m_aabbMin.y()),
                Math.min(aabbMin.z(), sibling.m_aabbMin.z())
            );
            newNode.m_aabbMax.set(
                Math.max(aabbMax.x(), sibling.m_aabbMax.x()),
                Math.max(aabbMax.y(), sibling.m_aabbMax.y()),
                Math.max(aabbMax.z(), sibling.m_aabbMax.z())
            );
            
            if (parent != null) {
                if (parent.m_childs0 == sibling) {
                    parent.m_childs0 = newNode;
                } else {
                    parent.m_childs1 = newNode;
                }
            } else {
                m_root = newNode;
            }
            
            newNode.m_childs0 = leaf;
            newNode.m_childs1 = sibling;
            leaf.m_parent = newNode;
            sibling.m_parent = newNode;
            
            // Recursively fix ancestors
            fixAncestors(leaf);
            
            m_numNodes++;
            m_numLeaf++;
        }
        
        return leaf;
    }
    
    /**
     * Remove a leaf node from the tree.
     */
    public void remove(btDbvtNode leaf) {
        if (leaf == m_root) {
            m_root = null;
        } else {
            btDbvtNode parent = leaf.m_parent;
            btDbvtNode sibling = (parent.m_childs0 == leaf) ? parent.m_childs1 : parent.m_childs0;
            btDbvtNode grandparent = parent.m_parent;
            
            if (grandparent != null) {
                if (grandparent.m_childs0 == parent) {
                    grandparent.m_childs0 = sibling;
                } else {
                    grandparent.m_childs1 = sibling;
                }
                sibling.m_parent = grandparent;
                freeNode(parent);
                fixAncestors(sibling);
            } else {
                m_root = sibling;
                sibling.m_parent = null;
                freeNode(parent);
            }
        }
        
        freeNode(leaf);
        m_numLeaf--;
    }
    
    /**
     * Update a leaf node.
     */
    public boolean update(btDbvtNode leaf, btVector3 aabbMin, btVector3 aabbMax) {
        boolean needUpdate = !aabbEqual(leaf.m_aabbMin, aabbMin) || !aabbEqual(leaf.m_aabbMax, aabbMax);
        
        if (needUpdate) {
            remove(leaf);
            insert(aabbMin, aabbMax, leaf.m_data);
        }
        
        return needUpdate;
    }
    
    /**
     * Query AABB for overlapping nodes.
     */
    public void query(btVector3 aabbMin, btVector3 aabbMax, List<Integer> results) {
        if (m_root == null) return;
        
        queryRecursive(m_root, aabbMin, aabbMax, results);
    }
    
    /**
     * Recursive query helper.
     */
    private void queryRecursive(btDbvtNode node, btVector3 aabbMin, btVector3 aabbMax, List<Integer> results) {
        if (node == null) return;
        
        if (node.isLeaf()) {
            if (aabbOverlap(node, aabbMin, aabbMax)) {
                results.add(node.m_data);
            }
        } else {
            // Check children
            if (aabbOverlap(node.m_childs0, aabbMin, aabbMax)) {
                queryRecursive(node.m_childs0, aabbMin, aabbMax, results);
            }
            if (aabbOverlap(node.m_childs1, aabbMin, aabbMax)) {
                queryRecursive(node.m_childs1, aabbMin, aabbMax, results);
            }
        }
    }
    
    /**
     * Ray test against the tree.
     */
    public void rayTest(btVector3 rayFrom, btVector3 rayTo, List<Integer> results) {
        if (m_root == null) return;
        
        rayTestRecursive(m_root, rayFrom, rayTo, results);
    }
    
    /**
     * Recursive ray test helper.
     */
    private void rayTestRecursive(btDbvtNode node, btVector3 rayFrom, btVector3 rayTo, List<Integer> results) {
        if (node == null) return;
        
        if (node.isLeaf()) {
            if (rayAabbIntersect(rayFrom, rayTo, node.m_aabbMin, node.m_aabbMax)) {
                results.add(node.m_data);
            }
        } else {
            // Check children
            rayTestRecursive(node.m_childs0, rayFrom, rayTo, results);
            rayTestRecursive(node.m_childs1, rayFrom, rayTo, results);
        }
    }
    
    /**
     * Ray-AABB intersection test.
     */
    private boolean rayAabbIntersect(btVector3 rayFrom, btVector3 rayTo, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 rayDir = new btVector3(
            rayTo.x() - rayFrom.x(),
            rayTo.y() - rayFrom.y(),
            rayTo.z() - rayFrom.z()
        );
        
        double tmin = 0.0;
        double tmax = 1.0;
        
        for (int i = 0; i < 3; i++) {
            if (Math.abs(rayDir.get(i)) < 1e-8) {
                // Ray is parallel to this slab
                if (rayFrom.get(i) < aabbMin.get(i) || rayFrom.get(i) > aabbMax.get(i)) {
                    return false;
                }
            } else {
                double invD = 1.0 / rayDir.get(i);
                double t1 = (aabbMin.get(i) - rayFrom.get(i)) * invD;
                double t2 = (aabbMax.get(i) - rayFrom.get(i)) * invD;
                
                if (t1 > t2) {
                    double temp = t1;
                    t1 = t2;
                    t2 = temp;
                }
                
                tmin = Math.max(tmin, t1);
                tmax = Math.min(tmax, t2);
                
                if (tmin > tmax) {
                    return false;
                }
            }
        }
        
        return true;
    }
    
    /**
     * Find best sibling for new leaf.
     */
    private btDbvtNode findBestSibling(btDbvtNode root, btVector3 aabbMin, btVector3 aabbMax) {
        btDbvtNode best = root;
        double bestVolume = calculateVolume(root, aabbMin, aabbMax);
        
        if (root.m_childs0 != null) {
            double volume0 = calculateVolume(root.m_childs0, aabbMin, aabbMax);
            if (volume0 < bestVolume) {
                best = root.m_childs0;
                bestVolume = volume0;
            }
        }
        
        if (root.m_childs1 != null) {
            double volume1 = calculateVolume(root.m_childs1, aabbMin, aabbMax);
            if (volume1 < bestVolume) {
                best = root.m_childs1;
            }
        }
        
        return best;
    }
    
    /**
     * Calculate combined volume for node and new AABB.
     */
    private double calculateVolume(btDbvtNode node, btVector3 aabbMin, btVector3 aabbMax) {
        double minX = Math.min(node.m_aabbMin.x(), aabbMin.x());
        double minY = Math.min(node.m_aabbMin.y(), aabbMin.y());
        double minZ = Math.min(node.m_aabbMin.z(), aabbMin.z());
        double maxX = Math.max(node.m_aabbMax.x(), aabbMax.x());
        double maxY = Math.max(node.m_aabbMax.y(), aabbMax.y());
        double maxZ = Math.max(node.m_aabbMax.z(), aabbMax.z());
        
        return (maxX - minX) * (maxY - minY) * (maxZ - minZ);
    }
    
    /**
     * Check if AABB overlaps with query AABB.
     */
    private boolean aabbOverlap(btDbvtNode node, btVector3 aabbMin, btVector3 aabbMax) {
        if (node == null) return false;
        
        return node.m_aabbMin.x() <= aabbMax.x() && node.m_aabbMax.x() >= aabbMin.x() &&
               node.m_aabbMin.y() <= aabbMax.y() && node.m_aabbMax.y() >= aabbMin.y() &&
               node.m_aabbMin.z() <= aabbMax.z() && node.m_aabbMax.z() >= aabbMin.z();
    }
    
    /**
     * Check if two AABBs are equal.
     */
    private boolean aabbEqual(btVector3 a, btVector3 b) {
        final double EPSILON = 1e-6;
        return Math.abs(a.x() - b.x()) < EPSILON &&
               Math.abs(a.y() - b.y()) < EPSILON &&
               Math.abs(a.z() - b.z()) < EPSILON;
    }
    
    /**
     * Fix ancestors after insert.
     */
    private void fixAncestors(btDbvtNode leaf) {
        btDbvtNode node = leaf.m_parent;
        while (node != null) {
            btDbvtNode child0 = node.m_childs0;
            btDbvtNode child1 = node.m_childs1;
            
            // Update node bounds
            node.m_aabbMin.set(
                Math.min(child0.m_aabbMin.x(), child1.m_aabbMin.x()),
                Math.min(child0.m_aabbMin.y(), child1.m_aabbMin.y()),
                Math.min(child0.m_aabbMin.z(), child1.m_aabbMin.z())
            );
            node.m_aabbMax.set(
                Math.max(child0.m_aabbMax.x(), child1.m_aabbMax.x()),
                Math.max(child0.m_aabbMax.y(), child1.m_aabbMax.y()),
                Math.max(child0.m_aabbMax.z(), child1.m_aabbMax.z())
            );
            
            node = node.m_parent;
        }
    }
    
    /**
     * Allocate a new node.
     */
    private btDbvtNode allocNode() {
        btDbvtNode node;
        if (m_free != null) {
            node = m_free;
            m_free = null;
        } else {
            node = new btDbvtNode();
        }
        node.m_childs0 = null;
        node.m_childs1 = null;
        node.m_parent = null;
        node.m_data = 0;
        node.m_bullet3DbvtVolumeType = DYNAMIC_BOUNDING_VOLUME;
        return node;
    }
    
    /**
     * Free a node.
     */
    private void freeNode(btDbvtNode node) {
        node.m_childs0 = m_free;
        m_free = node;
        m_numNodes--;
    }
    
    /**
     * Clear the tree.
     */
    public void clear() {
        m_root = null;
        m_free = null;
        m_numNodes = 0;
        m_numLeaf = 0;
    }
    
    /**
     * Get root node.
     */
    public btDbvtNode getRoot() {
        return m_root;
    }
    
    /**
     * Get number of nodes.
     */
    public int getNumNodes() {
        return m_numNodes;
    }
    
    /**
     * Get number of leaves.
     */
    public int getNumLeaf() {
        return m_numLeaf;
    }
    
    /**
     * Optimize the tree structure.
     */
    public void optimize() {
        // Rebuild tree for better structure
        if (m_root == null || m_root.isLeaf()) return;
        
        // Collect all leaves
        List<btDbvtNode> leaves = new ArrayList<>();
        collectLeaves(m_root, leaves);
        
        // Rebuild tree
        if (leaves.size() > 1) {
            rebuild(leaves, 0, leaves.size());
        }
    }
    
    /**
     * Collect all leaves.
     */
    private void collectLeaves(btDbvtNode node, List<btDbvtNode> leaves) {
        if (node == null) return;
        
        if (node.isLeaf()) {
            leaves.add(node);
        } else {
            collectLeaves(node.m_childs0, leaves);
            collectLeaves(node.m_childs1, leaves);
        }
    }
    
    /**
     * Rebuild tree from leaves.
     */
    private void rebuild(List<btDbvtNode> leaves, int start, int end) {
        if (end - start <= 0) return;
        
        // Create parent node
        btDbvtNode node = allocNode();
        node.m_bullet3DbvtVolumeType = DYNAMIC_BOUNDING_VOLUME;
        
        // Calculate bounds
        node.m_aabbMin.set(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE);
        node.m_aabbMax.set(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE);
        
        for (int i = start; i < end; i++) {
            btDbvtNode leaf = leaves.get(i);
            node.m_aabbMin.set(
                Math.min(node.m_aabbMin.x(), leaf.m_aabbMin.x()),
                Math.min(node.m_aabbMin.y(), leaf.m_aabbMin.y()),
                Math.min(node.m_aabbMin.z(), leaf.m_aabbMin.z())
            );
            node.m_aabbMax.set(
                Math.max(node.m_aabbMax.x(), leaf.m_aabbMax.x()),
                Math.max(node.m_aabbMax.y(), leaf.m_aabbMax.y()),
                Math.max(node.m_aabbMax.z(), leaf.m_aabbMax.z())
            );
        }
        
        if (end - start == 1) {
            // Single leaf
            leaves.get(start).m_parent = m_root;
        }
    }
}
