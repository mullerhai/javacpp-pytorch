/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btTriangleMeshShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btTriangleMeshShape}. The Java port
 * does not include the BVH acceleration; it simply iterates triangles
 * when the AABB test passes. Sufficient for static-environment use.
 */
public class btTriangleMeshShape extends btCollisionShape {

    private static final long serialVersionUID = 1L;

    protected final btTriangleMesh m_meshInterface;
    protected final btVector3 m_localAabbMin = new btVector3();
    protected final btVector3 m_localAabbMax = new btVector3();
    protected final btVector3 m_localScaling = new btVector3(1.0, 1.0, 1.0);

    public btTriangleMeshShape(btTriangleMesh meshInterface) {
        super();
        m_meshInterface = meshInterface;
        recalcLocalAabb();
        setName("TRIANGLEMESH");
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.TRIANGLE_MESH; }

    public btTriangleMesh getMeshInterface() { return m_meshInterface; }

    public void recalcLocalAabb() {
        m_localAabbMin.setValue(m_meshInterface.getLocalAabbMin());
        m_localAabbMax.setValue(m_meshInterface.getLocalAabbMax());
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        if (m_meshInterface.getNumVertices() == 0) return new btVector3();
        btVector3[] arr = m_meshInterface.getVertices().toArray(new btVector3[0]);
        double[] dotOut = new double[1];
        int idx = vec.maxDot(arr, arr.length, dotOut);
        return arr[idx];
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
        return Math.sqrt(cx * cx + cy * cy + cz * cz);
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        inertia.set(0, 0, 0);
        return inertia;
    }

    @Override
    public double getAngularMotionDisc() { return 0.0; }

    @Override
    public void setLocalScaling(btVector3 scaling) { m_localScaling.setValue(scaling); }

    public btVector3 getLocalScaling() { return m_localScaling; }

    /**
     * Iterate every triangle and call back when its AABB intersects
     * {@code [aabbMin, aabbMax]}.
     */
    public void processAllTriangles(TriangleCallback callback,
                                    btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 v0 = new btVector3(), v1 = new btVector3(), v2 = new btVector3();
        int n = m_meshInterface.getNumTriangles();
        for (int i = 0; i < n; i++) {
            m_meshInterface.getTriangle(i, v0, v1, v2);
            if (triangleInAabb(v0, v1, v2, aabbMin, aabbMax)) {
                callback.processTriangle(v0, v1, v2, i);
            }
        }
    }

    private static boolean triangleInAabb(btVector3 v0, btVector3 v1, btVector3 v2,
                                          btVector3 aabbMin, btVector3 aabbMax) {
        double minX = Math.min(v0.x(), Math.min(v1.x(), v2.x()));
        double maxX = Math.max(v0.x(), Math.max(v1.x(), v2.x()));
        double minY = Math.min(v0.y(), Math.min(v1.y(), v2.y()));
        double maxY = Math.max(v0.y(), Math.max(v1.y(), v2.y()));
        double minZ = Math.min(v0.z(), Math.min(v1.z(), v2.z()));
        double maxZ = Math.max(v0.z(), Math.max(v1.z(), v2.z()));
        return !(maxX < aabbMin.x() || minX > aabbMax.x()
              || maxY < aabbMin.y() || minY > aabbMax.y()
              || maxZ < aabbMin.z() || minZ > aabbMax.z());
    }

    /** Functional interface for triangle iteration callbacks. */
    @FunctionalInterface
    public interface TriangleCallback {
        void processTriangle(btVector3 v0, btVector3 v1, btVector3 v2, int partId);
    }

    @Override
    public String toString() {
        return "TriangleMesh(numTri=" + m_meshInterface.getNumTriangles() + ")";
    }
}