/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btHeightfieldTerrainShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Heightfield terrain: a 2D grid of heights over a rectangular XY extent.
 * Provides a quick way to express bumpy ground.
 */
public final class btHeightfieldTerrainShape extends btCollisionShape {

    private static final long serialVersionUID = 1L;

    private final int m_heightStickWidth;
    private final int m_heightStickLength;
    private final double[] m_heightfieldData;
    private final double m_minHeight;
    private final double m_maxHeight;
    private final double m_localAabbMax1; // max X / width dimension
    private final double m_localAabbMax2; // max Y / length dimension

    public btHeightfieldTerrainShape(int heightStickWidth, int heightStickLength,
                                     double[] heightfieldData,
                                     double minHeight, double maxHeight) {
        m_heightStickWidth = heightStickWidth;
        m_heightStickLength = heightStickLength;
        m_heightfieldData = heightfieldData;
        m_minHeight = minHeight;
        m_maxHeight = maxHeight;
        m_localAabbMax1 = -1e30;
        m_localAabbMax2 = -1e30;
        setName("HEIGHTFIELD");
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.HEIGHTFIELD_TERRAIN; }

    public double getHeight(int x, int y) {
        if (x < 0 || y < 0 || x >= m_heightStickWidth || y >= m_heightStickLength) {
            return 0.0;
        }
        double t = m_heightfieldData[y * m_heightStickWidth + x];
        return m_minHeight + t * (m_maxHeight - m_minHeight);
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        aabbMin.set(-1e30, -1e30, m_minHeight);
        aabbMax.set( 1e30,  1e30, m_maxHeight);
        btTransformUtil.transformAabb(
            new btVector3(
                0.5 * Math.abs(aabbMax.x() - aabbMin.x()),
                0.5 * Math.abs(aabbMax.y() - aabbMin.y()),
                0.5 * Math.abs(aabbMax.z() - aabbMin.z())),
            getMargin(), t, aabbMin, aabbMax);
    }

    @Override
    public double boundingSphereRadius() {
        return Math.sqrt(
            (double) m_heightStickWidth * m_heightStickWidth
          + (double) m_heightStickLength * m_heightStickLength
          + (m_maxHeight - m_minHeight) * (m_maxHeight - m_minHeight));
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Static terrain — no inertia contribution for dynamics.
        inertia.set(0, 0, 0);
        return inertia;
    }

    @Override
    public double getAngularMotionDisc() { return 0.0; }

    public int getHeightStickWidth() { return m_heightStickWidth; }
    public int getHeightStickLength() { return m_heightStickLength; }
    public double getMinHeight() { return m_minHeight; }
    public double getMaxHeight() { return m_maxHeight; }

    @Override
    public String toString() {
        return "Heightfield(width=" + m_heightStickWidth
             + ", length=" + m_heightStickLength + ")";
    }
}