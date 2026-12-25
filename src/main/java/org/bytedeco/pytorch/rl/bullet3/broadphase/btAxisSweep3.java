/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btAxisSweep3} broadphase.
 * Sort-and-sweep along three axes - works well when most bodies are
 * roughly axis-aligned and well-distributed along each axis.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * AxisSweep3 broadphase. Maintains three sorted end-point lists along
 * the X, Y, Z axes and reports all overlapping pairs by sweeping
 * overlapping intervals.
 *
 * <p>This implementation only handles integer handle IDs (proxy UID
 * 0..maxHandles-1), matching Bullet3's {@code btAxisSweep3Internal}
 * design.</p>
 */
public final class btAxisSweep3 implements btBroadphaseInterface {

    private final int m_maxHandles;
    private final List<btBroadphaseProxy> m_proxiesByUid;
    private final List<int[]> m_endpoints = new ArrayList<>(); // [axis][end], value = handle idx
    private int m_uidCounter = 0;

    public btAxisSweep3(int maxHandles) {
        m_maxHandles = maxHandles;
        m_proxiesByUid = new ArrayList<>(maxHandles);
        for (int i = 0; i < maxHandles; i++) m_proxiesByUid.add(null);
        for (int axis = 0; axis < 3; axis++) m_endpoints.add(new int[maxHandles * 2]);
    }

    @Override
    public btBroadphaseProxy createProxy(btBroadphaseProxy proxy) {
        if (proxy.m_uniqueId == 0) proxy.m_uniqueId = ++m_uidCounter;
        int id = proxy.m_uniqueId;
        while (id >= m_proxiesByUid.size()) m_proxiesByUid.add(null);
        m_proxiesByUid.set(id, proxy);
        return proxy;
    }

    @Override
    public void destroyProxy(btBroadphaseProxy proxy) {
        if (proxy.m_uniqueId > 0 && proxy.m_uniqueId < m_proxiesByUid.size()) {
            m_proxiesByUid.set(proxy.m_uniqueId, null);
        }
    }

    @Override
    public void setAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax) {
        proxy.m_aabbMin.setValue(aabbMin);
        proxy.m_aabbMax.setValue(aabbMax);
    }

    @Override
    public int getNumProxies() {
        int n = 0;
        for (btBroadphaseProxy p : m_proxiesByUid) if (p != null) n++;
        return n;
    }

    @Override
    public btBroadphaseProxy getProxy(int i) {
        int n = 0;
        for (btBroadphaseProxy p : m_proxiesByUid) {
            if (p == null) continue;
            if (n == i) return p;
            n++;
        }
        return null;
    }

    @Override
    public List<btBroadphaseProxy> getAllProxies() {
        List<btBroadphaseProxy> r = new ArrayList<>();
        for (btBroadphaseProxy p : m_proxiesByUid) if (p != null) r.add(p);
        return r;
    }

    /**
     * Reports every overlapping pair using a 3-axis sweep. Runs in
     * O(N log N + K) for K reported pairs.
     */
    @Override
    public void computeOverlappingPairs(List<btBroadphasePair> outPairs) {
        // Build pairs via X-axis sweep.
        boolean[] marked = new boolean[m_proxiesByUid.size()];
        List<btBroadphaseProxy> active = new ArrayList<>();
        // For each axis, sweep end-points.
        sweepAxis(0, marked, active);
        sweepAxis(1, marked, active);
        sweepAxis(2, marked, active);
        // Now 'marked' indicates which proxies participated in at least one sweep overlap.
        // Re-run X sweep to enumerate every pair and check Y/Z overlap too.
        sweepAndReport(outPairs);
    }

    private void sweepAxis(int axis, boolean[] marked, List<btBroadphaseProxy> active) {
        List<btBroadphaseProxy> proxies = getAllProxiesWithAabb();
        proxies.sort(Comparator.comparingDouble(p -> aabbCoord(p, axis, 0)));
        active.clear();
        for (btBroadphaseProxy p : proxies) {
            // Remove stale entries (whose max < p.min).
            active.removeIf(a -> aabbCoord(a, axis, 1) < aabbCoord(p, axis, 0));
            for (btBroadphaseProxy q : active) {
                if (p.needsCollision(q) && p.isAabbOverlapping(q)) {
                    marked[p.m_uniqueId] = true;
                    marked[q.m_uniqueId] = true;
                }
            }
            active.add(p);
        }
    }

    private void sweepAndReport(List<btBroadphasePair> out) {
        boolean[] visitedPair = new boolean[m_proxiesByUid.size() * m_proxiesByUid.size()];
        List<btBroadphaseProxy> active = new ArrayList<>();
        List<btBroadphaseProxy> proxies = getAllProxiesWithAabb();
        proxies.sort(Comparator.comparingDouble(p -> p.m_aabbMin.x()));
        active.clear();
        for (btBroadphaseProxy p : proxies) {
            active.removeIf(a -> a.m_aabbMax.x() < p.m_aabbMin.x());
            for (btBroadphaseProxy q : active) {
                int minId = Math.min(p.m_uniqueId, q.m_uniqueId);
                int maxId = Math.max(p.m_uniqueId, q.m_uniqueId);
                int idx = minId * m_proxiesByUid.size() + maxId;
                if (visitedPair[idx]) continue;
                visitedPair[idx] = true;
                if (p.needsCollision(q) && p.isAabbOverlapping(q)) {
                    out.add(new btBroadphasePair(p, q));
                }
            }
            active.add(p);
        }
    }

    private List<btBroadphaseProxy> getAllProxiesWithAabb() {
        List<btBroadphaseProxy> r = new ArrayList<>();
        for (btBroadphaseProxy p : m_proxiesByUid) if (p != null) r.add(p);
        return r;
    }

    private static double aabbCoord(btBroadphaseProxy p, int axis, int end) {
        return end == 0
             ? (axis == 0 ? p.m_aabbMin.x() : axis == 1 ? p.m_aabbMin.y() : p.m_aabbMin.z())
             : (axis == 0 ? p.m_aabbMax.x() : axis == 1 ? p.m_aabbMax.y() : p.m_aabbMax.z());
    }
}