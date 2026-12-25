/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSimpleBroadphase}.
 * Brute-force O(N^2) AABB overlap query - correct but inefficient.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/** Naive brute-force broadphase. Mainly useful as a correctness reference. */
public final class btSimpleBroadphase implements btBroadphaseInterface {

    private final List<btBroadphaseProxy> m_proxies = new ArrayList<>();
    private int m_uid = 0;

    @Override
    public btBroadphaseProxy createProxy(btBroadphaseProxy proxy) {
        if (proxy.m_uniqueId == 0) {
            proxy.m_uniqueId = ++m_uid;
        }
        m_proxies.add(proxy);
        return proxy;
    }

    @Override
    public void destroyProxy(btBroadphaseProxy proxy) {
        m_proxies.remove(proxy);
    }

    @Override
    public void setAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax) {
        proxy.m_aabbMin.setValue(aabbMin);
        proxy.m_aabbMax.setValue(aabbMax);
    }

    @Override
    public int getNumProxies() { return m_proxies.size(); }

    @Override
    public btBroadphaseProxy getProxy(int i) { return m_proxies.get(i); }

    @Override
    public List<btBroadphaseProxy> getAllProxies() { return m_proxies; }
}