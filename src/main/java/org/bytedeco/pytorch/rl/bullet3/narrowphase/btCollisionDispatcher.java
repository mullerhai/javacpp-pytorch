/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's collision dispatcher.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Map;

/** Identity-based ordered key for a (a,b) pair. */
final class btPairKey {
    final Object a;
    final Object b;
    btPairKey(Object a, Object b) { this.a = a; this.b = b; }
    @Override public boolean equals(Object o) {
        if (!(o instanceof btPairKey)) return false;
        btPairKey p = (btPairKey) o;
        return p.a == a && p.b == b;
    }
    @Override public int hashCode() { return System.identityHashCode(a) ^ System.identityHashCode(b); }
}

/**
 * Pure-Java port of Bullet3's {@code btCollisionDispatcher}.
 * Maintains stable unique ids for each object-pair so persistent
 * manifolds can be reused across frames.
 */
public class btCollisionDispatcher {

    private final Map<btPairKey, Integer> m_manifoldUid = new HashMap<>();
    private final Map<Object, btPersistentManifold> m_lastManifoldByObject = new IdentityHashMap<>();
    private int m_nextManifoldIndex = 0;

    /** Allocates a manifold uid pair so we can identify persistent manifolds. */
    public int getManifoldUid(Object a, Object b) {
        btPairKey key = new btPairKey(
            System.identityHashCode(a) < System.identityHashCode(b) ? a : b,
            System.identityHashCode(a) < System.identityHashCode(b) ? b : a);
        return m_manifoldUid.computeIfAbsent(key, k -> m_nextManifoldIndex++);
    }

    public btPersistentManifold getLastManifold(Object a, Object b) {
        return m_lastManifoldByObject.get(a);
    }

    public void recordLastManifold(Object a, btPersistentManifold m) {
        m_lastManifoldByObject.put(a, m);
    }
}