/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btHashedOverlappingPairCache}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btDispatcher;

/**
 * Pure-Java port of Bullet3's {@code btHashedOverlappingPairCache}.
 * 
 * Hash-space based pair cache.
 */
public class btHashedOverlappingPairCache extends btOverlappingPairCache {
    
    public static final int BT_NULL_PAIR = 0xFFFFFFFF;
    
    protected final List<btBroadphasePair> m_overlappingPairArray = new ArrayList<>();
    protected btOverlapFilterCallback m_overlapFilterCallback = null;
    protected final List<Integer> m_hashTable = new ArrayList<>();
    protected final List<Integer> m_next = new ArrayList<>();
    protected btOverlappingPairCallback m_ghostPairCallback = null;
    
    public btHashedOverlappingPairCache() {
        super();
        growTables();
    }
    
    protected void growTables() {
        int newSize = m_overlappingPairArray.size() * 2;
        if (newSize < 1) newSize = 1;
        
        m_hashTable.clear();
        m_next.clear();
        for (int i = 0; i < newSize; i++) {
            m_hashTable.add(BT_NULL_PAIR);
            m_next.add(BT_NULL_PAIR);
        }
    }
    
    @Override
    public btBroadphasePair[] getOverlappingPairArrayPtr() {
        return m_overlappingPairArray.toArray(new btBroadphasePair[0]);
    }
    
    @Override
    public List<btBroadphasePair> getOverlappingPairArray() {
        return m_overlappingPairArray;
    }
    
    @Override
    public int getNumOverlappingPairs() {
        return m_overlappingPairArray.size();
    }
    
    @Override
    public boolean needsBroadphaseCollision(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        if (m_overlapFilterCallback != null) {
            return m_overlapFilterCallback.needBroadphaseCollision(proxy0, proxy1);
        }
        
        boolean collides = (proxy0.m_collisionFilterGroup & proxy1.m_collisionFilterMask) != 0;
        collides = collides && (proxy1.m_collisionFilterGroup & proxy0.m_collisionFilterMask) != 0;
        return collides;
    }
    
    @Override
    public btBroadphasePair addOverlappingPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        if (!needsBroadphaseCollision(proxy0, proxy1)) {
            return null;
        }
        return internalAddPair(proxy0, proxy1);
    }
    
    protected btBroadphasePair internalAddPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        int proxyId0 = proxy0.getUid();
        int proxyId1 = proxy1.getUid();
        
        // Grow tables if needed
        if (m_hashTable.size() < m_overlappingPairArray.size() * 2) {
            growTables();
        }
        
        // Hash
        int hash = getHash(proxyId0, proxyId1);
        
        // Find existing pair
        int index = m_hashTable.get(hash);
        while (index != BT_NULL_PAIR) {
            btBroadphasePair pair = m_overlappingPairArray.get(index);
            if (pair.m_pProxy0.getUid() == proxyId0 && pair.m_pProxy1.getUid() == proxyId1) {
                return pair;
            }
            index = m_next.get(index);
        }
        
        // Add new pair
        btBroadphasePair newPair = new btBroadphasePair(proxy0, proxy1);
        int newIndex = m_overlappingPairArray.size();
        m_overlappingPairArray.add(newPair);
        
        // Update hash table
        m_next.add(m_hashTable.get(hash));
        m_hashTable.set(hash, newIndex);
        
        return newPair;
    }
    
    @Override
    public Object removeOverlappingPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1, btDispatcher dispatcher) {
        int proxyId0 = proxy0.getUid();
        int proxyId1 = proxy1.getUid();
        
        int hash = getHash(proxyId0, proxyId1);
        int index = m_hashTable.get(hash);
        int prevIndex = BT_NULL_PAIR;
        
        while (index != BT_NULL_PAIR) {
            btBroadphasePair pair = m_overlappingPairArray.get(index);
            if (pair.m_pProxy0.getUid() == proxyId0 && pair.m_pProxy1.getUid() == proxyId1) {
                // Remove from linked list
                if (prevIndex == BT_NULL_PAIR) {
                    m_hashTable.set(hash, m_next.get(index));
                } else {
                    m_next.set(prevIndex, m_next.get(index));
                }
                m_overlappingPairArray.remove(index);
                return null;
            }
            prevIndex = index;
            index = m_next.get(index);
        }
        
        return null;
    }
    
    @Override
    public void removeOverlappingPairsContainingProxy(btBroadphaseProxy proxy, btDispatcher dispatcher) {
        int proxyId = proxy.getUid();
        List<Integer> toRemove = new ArrayList<>();
        
        for (int i = 0; i < m_overlappingPairArray.size(); i++) {
            btBroadphasePair pair = m_overlappingPairArray.get(i);
            if (pair.m_pProxy0.getUid() == proxyId || pair.m_pProxy1.getUid() == proxyId) {
                toRemove.add(i);
            }
        }
        
        // Remove in reverse order
        for (int i = toRemove.size() - 1; i >= 0; i--) {
            m_overlappingPairArray.remove(toRemove.get(i).intValue());
        }
    }
    
    @Override
    public void cleanProxyFromPairs(btBroadphaseProxy proxy, btDispatcher dispatcher) {
        removeOverlappingPairsContainingProxy(proxy, dispatcher);
    }
    
    @Override
    public void processAllOverlappingPairs(btOverlapCallback callback, btDispatcher dispatcher) {
        for (int i = 0; i < m_overlappingPairArray.size(); i++) {
            btBroadphasePair pair = m_overlappingPairArray.get(i);
            if (callback.processOverlap(pair)) {
                m_overlappingPairArray.remove(i);
                i--;
            }
        }
    }
    
    @Override
    public btBroadphasePair findPair(btBroadphaseProxy proxy0, btBroadphaseProxy proxy1) {
        int proxyId0 = proxy0.getUid();
        int proxyId1 = proxy1.getUid();
        
        int hash = getHash(proxyId0, proxyId1);
        int index = m_hashTable.get(hash);
        
        while (index != BT_NULL_PAIR) {
            btBroadphasePair pair = m_overlappingPairArray.get(index);
            if (pair.m_pProxy0.getUid() == proxyId0 && pair.m_pProxy1.getUid() == proxyId1) {
                return pair;
            }
            index = m_next.get(index);
        }
        
        return null;
    }
    
    @Override
    public void cleanOverlappingPair(btBroadphasePair pair, btDispatcher dispatcher) {
        // Clean the pair
    }
    
    @Override
    public btOverlapFilterCallback getOverlapFilterCallback() {
        return m_overlapFilterCallback;
    }
    
    @Override
    public void setOverlapFilterCallback(btOverlapFilterCallback callback) {
        m_overlapFilterCallback = callback;
    }
    
    @Override
    public boolean hasDeferredRemoval() {
        return false;
    }
    
    @Override
    public void setInternalGhostPairCallback(btOverlappingPairCallback ghostPairCallback) {
        m_ghostPairCallback = ghostPairCallback;
    }
    
    @Override
    public void sortOverlappingPairs(btDispatcher dispatcher) {
        // Sort pairs
    }
    
    protected int getHash(int proxyId1, int proxyId2) {
        int key = proxyId1 | (proxyId2 << 16);
        
        // Thomas Wang's hash
        key += ~(key << 15);
        key ^= (key >>> 10);
        key += (key << 3);
        key ^= (key >>> 6);
        key += ~(key << 11);
        key ^= (key >>> 16);
        
        return Math.abs(key) % m_hashTable.size();
    }
}
