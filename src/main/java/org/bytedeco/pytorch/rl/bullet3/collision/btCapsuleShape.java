/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCapsuleShape},
 * {@code btCapsuleShapeX}, and {@code btCapsuleShapeZ}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Capsule around one of the principal axes (Y by default).
 * Total height = {@code height + 2 * radius}.
 */
public class btCapsuleShape extends btConvexInternalShape {

    private static final long serialVersionUID = 1L;

    /** 0 = X, 1 = Y, 2 = Z. */
    protected int m_upAxis = 1;

    protected btCapsuleShape() {
        super();
        super.setMargin(0.0);
    }

    public btCapsuleShape(double radius, double height) {
        super();
        m_upAxis = 1;
        super.setMargin(radius);
        m_implicitShapeDimensions.setValue(radius, 0.5 * height, radius);
        setName("CapsuleShape");
    }

    public btCapsuleShape(double radius, double height, int upAxis) {
        super();
        m_upAxis = upAxis;
        super.setMargin(radius);
        // implicitShapeDimensions[upAxis] = halfHeight, others = radius
        switch (upAxis) {
            case 0: m_implicitShapeDimensions.setValue(0.5 * height, radius, radius); break;
            case 1: m_implicitShapeDimensions.setValue(radius, 0.5 * height, radius); break;
            default: m_implicitShapeDimensions.setValue(radius, radius, 0.5 * height); break;
        }
        setName("CapsuleShape" + "XYZ".charAt(upAxis));
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.CAPSULE; }

    public int getUpAxis() { return m_upAxis; }

    public double getRadius() {
        int radiusAxis = (m_upAxis + 2) % 3;
        return m_implicitShapeDimensions.get(radiusAxis);
    }

    public double getHalfHeight() {
        return m_implicitShapeDimensions.get(m_upAxis);
    }

    @Override
    public void setMargin(double collisionMargin) {
        // Per Bullet3: capsule margin is always its radius.
        super.setMargin(collisionMargin);
    }

    @Override
    public void setLocalScaling(btVector3 scaling) {
        btVector3 unscaled = new btVector3(
            m_implicitShapeDimensions.x() / m_localScaling.x(),
            m_implicitShapeDimensions.y() / m_localScaling.y(),
            m_implicitShapeDimensions.z() / m_localScaling.z());
        super.setLocalScaling(scaling);
        m_implicitShapeDimensions.set(
            unscaled.x() * scaling.x(),
            unscaled.y() * scaling.y(),
            unscaled.z() * scaling.z());
        super.setMargin(getRadius());
    }

    @Override
    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 vec0) {
        btVector3 sup = btVector3.ZERO;
        btVector3 vec = new btVector3(vec0);
        if (vec.length2() < 1e-4) {
            vec.setValue(1, 0, 0);
        } else {
            vec.normalize();
        }
        btVector3 pos = new btVector3();
        pos.setValue(m_upAxis, getHalfHeight());
        double best = vec.dot(pos);
        sup.setValue(pos);
        pos.setValue(m_upAxis, -getHalfHeight());
        double d2 = vec.dot(pos);
        if (d2 > best) {
            sup.setValue(pos);
        }
        return sup;
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 sup = localGetSupportingVertexWithoutMargin(vec);
        // add the radius offset along the normalized direction
        btVector3 v = new btVector3(vec);
        if (v.length2() > 1e-12) v.normalize();
        return sup.add(v.mul(getRadius()));
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 halfExtents = new btVector3(getRadius(), getRadius(), getRadius());
        halfExtents.setValue(m_upAxis, getRadius() + getHalfHeight());
        btMatrix3x3 absB = t.m_basis.absolute();
        btVector3 center = t.m_origin;
        btVector3 extent = new btVector3(
            absB.m_el[0].x() * halfExtents.x() + absB.m_el[1].x() * halfExtents.y() + absB.m_el[2].x() * halfExtents.z(),
            absB.m_el[0].y() * halfExtents.x() + absB.m_el[1].y() * halfExtents.y() + absB.m_el[2].y() * halfExtents.z(),
            absB.m_el[0].z() * halfExtents.x() + absB.m_el[1].z() * halfExtents.y() + absB.m_el[2].z() * halfExtents.z());
        aabbMin.set(center.x() - extent.x(), center.y() - extent.y(), center.z() - extent.z());
        aabbMax.set(center.x() + extent.x(), center.y() + extent.y(), center.z() + extent.z());
    }

    @Override
    public double boundingSphereRadius() {
        return getRadius() + getHalfHeight();
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Bullet3's "bounding-box" approximation.
        double radius = getRadius();
        btVector3 half = new btVector3(radius, radius, radius);
        half.setValue(m_upAxis, radius + getHalfHeight());
        double lx = 2.0 * half.x();
        double ly = 2.0 * half.y();
        double lz = 2.0 * half.z();
        double k = mass / 12.0;
        inertia.set(k * (ly * ly + lz * lz),
                   k * (lx * lx + lz * lz),
                   k * (lx * lx + ly * ly));
        return inertia;
    }

    public btVector3 getAnisotropicRollingFrictionDirection() {
        btVector3 dir = btVector3.ZERO;
        dir.setValue(m_upAxis, 1.0);
        return dir;
    }

    @Override
    public String toString() {
        return "Capsule(radius=" + getRadius() + ", halfHeight=" + getHalfHeight()
             + ", axis=" + "XYZ".charAt(m_upAxis) + ")";
    }
}