/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexHullShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Implicit convex hull defined by a point cloud. The support function
 * simply iterates over points to find the most extreme one in the given
 * direction (same algorithm as Bullet3).
 */
public class btConvexHullShape extends btConvexInternalShape {

    private static final long serialVersionUID = 1L;

    private final List<btVector3> m_unscaledPoints = new ArrayList<>();
    private final btVector3 m_localAabbMin = new btVector3();
    private final btVector3 m_localAabbMax = new btVector3();

    public btConvexHullShape() {
        super();
        setName("Convex");
    }

    public btConvexHullShape(btVector3[] points) {
        super();
        for (btVector3 p : points) m_unscaledPoints.add(p.copy());
        recalcLocalAabb();
        setName("Convex");
    }

    public void addPoint(btVector3 point) {
        m_unscaledPoints.add(point.copy());
        recalcLocalAabb();
    }

    public int getNumPoints() { return m_unscaledPoints.size(); }

    public List<btVector3> getUnscaledPoints() { return m_unscaledPoints; }

    public btVector3 getScaledPoint(int i) {
        return m_unscaledPoints.get(i).copy().mul(m_localScaling);
    }

    private void recalcLocalAabb() {
        if (m_unscaledPoints.isEmpty()) {
            m_localAabbMin.setValue(0, 0, 0);
            m_localAabbMax.setValue(0, 0, 0);
            return;
        }
        btVector3 p0 = m_unscaledPoints.get(0);
        double minX = p0.x(), minY = p0.y(), minZ = p0.z();
        double maxX = minX, maxY = minY, maxZ = minZ;
        for (int i = 1; i < m_unscaledPoints.size(); i++) {
            btVector3 p = m_unscaledPoints.get(i);
            double x = p.x(), y = p.y(), z = p.z();
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
        }
        m_localAabbMin.setValue(minX, minY, minZ);
        m_localAabbMax.setValue(maxX, maxY, maxZ);
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.CONVEX_HULL; }

    @Override
    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 vec) {
        if (m_unscaledPoints.isEmpty()) return btVector3.ZERO;
        btVector3 scaled = vec.copy().mul(m_localScaling);
        btVector3[] arr = m_unscaledPoints.toArray(new btVector3[0]);
        double[] dotOut = new double[1];
        int idx = scaled.maxDot(arr, arr.length, dotOut);
        return m_unscaledPoints.get(idx).copy().mul(m_localScaling);
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 sup = localGetSupportingVertexWithoutMargin(vec);
        if (getMargin() != 0.0) {
            btVector3 v = new btVector3(vec);
            if (v.length2() < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) {
                v.setValue(-1, -1, -1);
            }
            v.normalize();
            sup = sup.add(v.mul(getMargin()));
        }
        return sup;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 half = new btVector3(
            0.5 * (m_localAabbMax.x() - m_localAabbMin.x()),
            0.5 * (m_localAabbMax.y() - m_localAabbMin.y()),
            0.5 * (m_localAabbMax.z() - m_localAabbMin.z()));
        btTransformUtil.transformAabb(half, getMargin(), t, aabbMin, aabbMax);
    }

    @Override
    public double boundingSphereRadius() {
        double cx = 0.5 * (m_localAabbMin.x() + m_localAabbMax.x());
        double cy = 0.5 * (m_localAabbMin.y() + m_localAabbMax.y());
        double cz = 0.5 * (m_localAabbMin.z() + m_localAabbMax.z());
        double dx = 0.5 * (m_localAabbMax.x() - m_localAabbMin.x());
        double dy = 0.5 * (m_localAabbMax.y() - m_localAabbMin.y());
        double dz = 0.5 * (m_localAabbMax.z() - m_localAabbMin.z());
        return Math.sqrt(cx * cx + cy * cy + cz * cz + dx * dx + dy * dy + dz * dz);
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        btVector3 half = new btVector3(
            0.5 * (m_localAabbMax.x() - m_localAabbMin.x()),
            0.5 * (m_localAabbMax.y() - m_localAabbMin.y()),
            0.5 * (m_localAabbMax.z() - m_localAabbMin.z()));
        double lx = 2.0 * half.x();
        double ly = 2.0 * half.y();
        double lz = 2.0 * half.z();
        double k = mass / 12.0;
        inertia.set(k * (ly * ly + lz * lz),
                   k * (lx * lx + lz * lz),
                   k * (lx * lx + ly * ly));
        return inertia;
    }

    @Override
    public void setLocalScaling(btVector3 scaling) {
        super.setLocalScaling(scaling);
        recalcLocalAabb();
    }

    public int getNumVertices() { return m_unscaledPoints.size(); }
    public int getNumEdges()   { return m_unscaledPoints.size(); }
    public int getNumPlanes()  { return 0; }

    @Override
    public String toString() {
        return "ConvexHull(numPoints=" + m_unscaledPoints.size() + ")";
    }
}