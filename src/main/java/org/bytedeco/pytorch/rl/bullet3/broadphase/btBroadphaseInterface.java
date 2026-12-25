/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Broadphase interface. Pure-Java port of Bullet3's
 * {@code btBroadphaseInterface}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

import java.util.List;

/**
 * Common contract for every broadphase implementation.
 *
 * <ul>
 *   <li>{@link #createProxy} returns a unique proxy whose AABB is
 *       stored internally.</li>
 *   <li>{@link #computeOverlappingPairs} populates {@code outPairs} with
 *       every disjoint AABB-overlapping pair that also passes the
 *       collision filter check.</li>
 * </ul>
 */
public interface btBroadphaseInterface {
    btBroadphaseProxy createProxy(btBroadphaseProxy proxy);

    void destroyProxy(btBroadphaseProxy proxy);

    void setAabb(btBroadphaseProxy proxy,
                 btVector3 aabbMin,
                 btVector3 aabbMax);

    default void computeOverlappingPairs(List<btBroadphasePair> outPairs) {
        for (int i = 0; i < getNumProxies(); i++) {
            btBroadphaseProxy a = getProxy(i);
            for (int j = i + 1; j < getNumProxies(); j++) {
                btBroadphaseProxy b = getProxy(j);
                if (a.needsCollision(b) && a.isAabbOverlapping(b)) {
                    outPairs.add(new btBroadphasePair(a, b));
                }
            }
        }
    }

    int getNumProxies();
    btBroadphaseProxy getProxy(int i);
    List<btBroadphaseProxy> getAllProxies();
}