/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btPoolAllocator}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import java.util.ArrayList;
import java.util.List;

/**
 * Pure-Java port of Bullet3's {@code btPoolAllocator}.
 * 
 * A simple pool allocator for reuse of fixed-size memory blocks.
 */
public class btPoolAllocator {
    
    public static final int INVALID_POOL_ID = -1;
    
    private final int m_elemSize;
    private final List<byte[]> m_freeList = new ArrayList<>();
    private final List<byte[]> m_allocatedList = new ArrayList<>();
    
    public btPoolAllocator(int elemSize) {
        this.m_elemSize = elemSize;
    }
    
    public int getElementSize() {
        return m_elemSize;
    }
    
    /**
     * Allocate a block of memory from the pool.
     */
    public synchronized byte[] allocate(int size) {
        if (size != m_elemSize) {
            throw new IllegalArgumentException("Invalid allocation size: " + size + ", expected: " + m_elemSize);
        }
        
        byte[] ptr;
        if (!m_freeList.isEmpty()) {
            ptr = m_freeList.remove(m_freeList.size() - 1);
        } else {
            ptr = new byte[m_elemSize];
        }
        m_allocatedList.add(ptr);
        return ptr;
    }
    
    /**
     * Free a block of memory back to the pool.
     */
    public synchronized void free(byte[] ptr) {
        m_allocatedList.remove(ptr);
        m_freeList.add(ptr);
    }
    
    /**
     * Free all allocated blocks and return to initial state.
     */
    public synchronized void freeAll() {
        m_freeList.addAll(m_allocatedList);
        m_allocatedList.clear();
    }
    
    /**
     * Get the number of allocated blocks.
     */
    public int getNumAllocated() {
        return m_allocatedList.size();
    }
}
