/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btUnionFind}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import java.util.ArrayList;
import java.util.List;

/**
 * Pure-Java port of Bullet3's {@code btUnionFind}.
 * 
 * Implements weighted Quick Union with path compression for
 * finding connected subsets (islands in physics simulation).
 */
public class btUnionFind {
    
    public static class Element {
        public int m_id;
        public int m_sz;
        
        public Element() {}
        
        public Element(int id, int sz) {
            m_id = id;
            m_sz = sz;
        }
    }
    
    private final List<Element> m_elements = new ArrayList<>();
    
    public btUnionFind() {
    }
    
    /**
     * Sort elements based on island id for easy iteration.
     */
    public void sortIslands() {
        // Sort elements by m_id
        m_elements.sort((a, b) -> Integer.compare(a.m_id, b.m_id));
    }
    
    /**
     * Reset the union-find structure with N elements.
     */
    public void reset(int N) {
        m_elements.clear();
        for (int i = 0; i < N; i++) {
            m_elements.add(new Element(i, 1));
        }
    }
    
    /**
     * Get the number of elements.
     */
    public int getNumElements() {
        return m_elements.size();
    }
    
    /**
     * Check if element is a root.
     */
    public boolean isRoot(int x) {
        return x == m_elements.get(x).m_id;
    }
    
    /**
     * Get element by index.
     */
    public Element getElement(int index) {
        return m_elements.get(index);
    }
    
    /**
     * Allocate space for N elements.
     */
    public void allocate(int N) {
        reset(N);
    }
    
    /**
     * Free all elements.
     */
    public void free() {
        m_elements.clear();
    }
    
    /**
     * Check if two elements are connected.
     */
    public boolean find(int p, int q) {
        return find(p) == find(q);
    }
    
    /**
     * Unite two elements into the same set.
     */
    public void unite(int p, int q) {
        int i = find(p);
        int j = find(q);
        if (i == j) return;
        
        Element elemI = m_elements.get(i);
        Element elemJ = m_elements.get(j);
        
        // Weighted union - attach smaller tree to larger
        if (elemI.m_sz < elemJ.m_sz) {
            elemI.m_id = j;
            elemJ.m_sz += elemI.m_sz;
        } else {
            elemJ.m_id = i;
            elemI.m_sz += elemJ.m_sz;
        }
    }
    
    /**
     * Find the root of element with path compression.
     */
    public int find(int x) {
        Element elem = m_elements.get(x);
        
        while (x != elem.m_id) {
            // Path compression
            Element parent = m_elements.get(elem.m_id);
            elem.m_id = parent.m_id;
            x = elem.m_id;
            elem = parent;
        }
        
        return x;
    }
}
