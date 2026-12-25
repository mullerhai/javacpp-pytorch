/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's narrowphase pair callback.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

/**
 * Callable that runs the narrow-phase algorithm for one pair of objects
 * and adds the resulting contact points to a supplied manifold.
 */
@FunctionalInterface
public interface btCollisionPairCallback {
    void processPair(Object bodyA, Object bodyB);
}