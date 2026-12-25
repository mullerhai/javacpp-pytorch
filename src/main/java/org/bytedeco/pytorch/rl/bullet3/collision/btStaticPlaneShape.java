/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btStaticPlaneShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Infinite static plane defined by a normal n and constant c (the plane
 * equation is {@code n.x + c = 0}).
 */
public final class btStaticPlaneShape extends btCollisionShape {

    private static final long serialVersionUID = 1L;

    private final btVector3 m_localAabbMin = new btVector3(btScalar.SIMD_LARGE_FLOAT * -1.0,
                                                          btScalar.SIMD_LARGE_FLOAT * -1.0,
                                                          btScalar.SIMD_LARGE_FLOAT * -1.0);
    private final btVector3 m_localAabbMax = new btVector3(btScalar.SIMD_LARGE_FLOAT,
                                                          btScalar.SIMD_LARGE_FLOAT,
                                                          btScalar.SIMD_LARGE_FLOAT);
    private final btVector3 m_planeNormal = new btVector3();
    private double m_planeConstant;
    private final btVector3 m_localScaling = new btVector3(1.0, 1.0, 1.0);

    public btStaticPlaneShape(btVector3 planeNormal, double planeConstant) {
        m_planeNormal.setValue(planeNormal);
        m_planeConstant = planeConstant;
        setName("STATICPLANE");
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.STATIC_PLANE; }

    public btVector3 getPlaneNormal() { return m_planeNormal; }
    public double getPlaneConstant() { return m_planeConstant; }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 center = t.m_origin;
        btVector3 halfExtents = new btVector3(
            m_planeNormal.x() == 0 ? 1e30 : 0,
            m_planeNormal.y() == 0 ? 1e30 : 0,
            m_planeNormal.z() == 0 ? 1e30 : 0);
        btTransformUtil.transformAabb(halfExtents, getMargin(), t, aabbMin, aabbMax);
        aabbMin.setX(center.x() - 1e30); aabbMax.setX(center.x() + 1e30);
        aabbMin.setY(center.y() - 1e30); aabbMax.setY(center.y() + 1e30);
        aabbMin.setZ(center.z() - 1e30); aabbMax.setZ(center.z() + 1e30);
    }

    @Override
    public double boundingSphereRadius() {
        return btScalar.SIMD_LARGE_FLOAT;
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Static plane: infinite mass in the normal direction, zero otherwise.
        inertia.set(0, 0, 0);
        return inertia;
    }

    @Override
    public double getAngularMotionDisc() {
        return 0.0;
    }

    @Override
    public void setLocalScaling(btVector3 scaling) {
        m_localScaling.setValue(scaling);
    }

    public btVector3 getLocalScaling() {
        return m_localScaling;
    }

    @Override
    public String toString() {
        return "StaticPlane(normal=" + m_planeNormal + ", c=" + m_planeConstant + ")";
    }
}