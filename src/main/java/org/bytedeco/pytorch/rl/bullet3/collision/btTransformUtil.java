/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of {@code btTransformUtil::btTransformAabb}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Static helpers for working with world transforms of AABBs.
 */
public final class btTransformUtil {

    private btTransformUtil() {}

    /**
     * Transforms a local-space AABB defined by half extents into world space
     * and writes the resulting AABB corners into {@code aabbMin}/{@code aabbMax}.
     * Mirrors Bullet3's {@code btTransformAabb}.
     */
    public static void transformAabb(btVector3 halfExtents, double margin,
                                     btTransform t,
                                     btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 halfExtentsWithMargin = new btVector3(
            halfExtents.x() + margin,
            halfExtents.y() + margin,
            halfExtents.z() + margin);

        double[] m = new double[16];
        t.getOpenGLMatrix(m); // column-major 4x4

        btVector3 absRow0 = new btVector3(Math.abs(m[0]), Math.abs(m[4]), Math.abs(m[8]));
        btVector3 absRow1 = new btVector3(Math.abs(m[1]), Math.abs(m[5]), Math.abs(m[9]));
        btVector3 absRow2 = new btVector3(Math.abs(m[2]), Math.abs(m[6]), Math.abs(m[10]));

        double dot0 = absRow0.dot(halfExtentsWithMargin);
        double dot1 = absRow1.dot(halfExtentsWithMargin);
        double dot2 = absRow2.dot(halfExtentsWithMargin);

        btVector3 origin = t.m_origin;

        aabbMin.set(origin.x() - dot0, origin.y() - dot1, origin.z() - dot2);
        aabbMax.set(origin.x() + dot0, origin.y() + dot1, origin.z() + dot2);
    }
}