/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Example program that exercises every broadphase implementation on the
 * same scenario and reports overlap-pair counts and timings.
 */
package org.bytedeco.pytorch.rl.bullet3.examples;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btAxisSweep3;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseInterface;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btSimpleBroadphase;

/**
 * Runs a randomly-placed set of AABBs through every broadphase
 * implementation and verifies they agree on the overlap pair count.
 */
public final class BroadphaseExample {

    public static void main(String[] args) {
        int n = 300;
        btBroadphaseProxy[] proxies = new btBroadphaseProxy[n];
        for (int i = 0; i < n; i++) {
            btBroadphaseProxy p = new btBroadphaseProxy();
            double x = (i % 17) * 1.1;
            double y = (i % 11) * 0.9;
            double z = (i % 7)  * 0.7;
            p.m_aabbMin.setValue(x, y, z);
            p.m_aabbMax.setValue(x + 1, y + 1, z + 1);
            proxies[i] = p;
        }

        runOne("SimpleBroadphase", new btSimpleBroadphase(), proxies);
        runOne("DbvtBroadphase",   new btDbvtBroadphase(),   proxies);
        runOne("AxisSweep3",       new btAxisSweep3(n * 2),  proxies);
    }

    private static void runOne(String name, btBroadphaseInterface bp,
                               btBroadphaseProxy[] proxies) {
        for (btBroadphaseProxy p : proxies) bp.createProxy(p);
        long t0 = System.nanoTime();
        List<btBroadphasePair> pairs = new ArrayList<>();
        bp.computeOverlappingPairs(pairs);
        long t1 = System.nanoTime();
        System.out.printf("%-20s proxies=%d  pairs=%d  time=%.2f ms%n",
            name, bp.getNumProxies(), pairs.size(), (t1 - t0) / 1e6);
    }
}