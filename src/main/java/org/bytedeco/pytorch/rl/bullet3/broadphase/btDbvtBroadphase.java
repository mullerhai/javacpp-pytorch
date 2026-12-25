/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btDbvtBroadphase}.
 * Maintains a {@link btDbvt} per proxy and queries it on demand.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Broadphase that wraps a dynamic bounding-volume tree. Uses the DBVT
 * internally to answer overlap queries in roughly O(log N + K).
 */
public final class btDbvtBroadphase implements btBroadphaseInterface {

    private final btDbvt m_tree = new btDbvt();
    private final Map<Integer, Object> m_nodeByProxyId = new HashMap<>();
    private final List<btBroadphaseProxy> m_proxies = new ArrayList<>();
    private int m_uid = 0;

    @Override
    public btBroadphaseProxy createProxy(btBroadphaseProxy proxy) {
        if (proxy.m_uniqueId == 0) proxy.m_uniqueId = ++m_uid;
        m_proxies.add(proxy);
        Object node = m_tree.insert(proxy.m_aabbMin, proxy.m_aabbMax, proxy.m_uniqueId);
        m_nodeByProxyId.put(proxy.m_uniqueId, node);
        return proxy;
    }

    @Override
    public void destroyProxy(btBroadphaseProxy proxy) {
        m_proxies.remove(proxy);
        m_nodeByProxyId.remove(proxy.m_uniqueId);
        // Full tree rebuild on next compute.
        rebuildTree();
    }

    @Override
    public void setAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax) {
        proxy.m_aabbMin.set(aabbMin);
        proxy.m_aabbMax.set(aabbMax);
        // For simplicity, rebuild on every AABB change.
        rebuildTree();
    }

    /** Rebuild the DBVT from scratch. */
    public void rebuildTree() {
        m_tree.clear();
        m_nodeByProxyId.clear();
        for (btBroadphaseProxy p : m_proxies) {
            Object node = m_tree.insert(p.m_aabbMin, p.m_aabbMax, p.m_uniqueId);
            m_nodeByProxyId.put(p.m_uniqueId, node);
        }
    }

    @Override
    public void computeOverlappingPairs(List<btBroadphasePair> outPairs) {
        List<Integer> candidateIds = new ArrayList<>();
        for (btBroadphaseProxy p : m_proxies) {
            candidateIds.clear();
            m_tree.query(p.m_aabbMin, p.m_aabbMax, candidateIds);
            for (Integer qId : candidateIds) {
                // Find proxy by ID
                btBroadphaseProxy q = findProxyById(qId);
                if (q == null) continue;
                if (q.m_uniqueId <= p.m_uniqueId) continue; // report each pair once
                if (!p.needsCollision(q)) continue;
                if (!p.isAabbOverlapping(q)) continue;
                outPairs.add(new btBroadphasePair(p, q));
            }
        }
    }
    
    /**
     * Find proxy by ID.
     */
    private btBroadphaseProxy findProxyById(int id) {
        for (btBroadphaseProxy p : m_proxies) {
            if (p.m_uniqueId == id) return p;
        }
        return null;
    }

    @Override
    public int getNumProxies() { return m_proxies.size(); }

    @Override
    public btBroadphaseProxy getProxy(int i) { return m_proxies.get(i); }

    @Override
    public List<btBroadphaseProxy> getAllProxies() { return m_proxies; }
}
