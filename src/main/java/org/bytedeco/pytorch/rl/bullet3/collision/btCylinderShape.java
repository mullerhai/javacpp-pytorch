/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCylinderShape},
 * {@code btCylinderShapeX}, and {@code btCylinderShapeZ}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Cylinder primitive. {@link #m_upAxis} selects the cylinder axis (X=0,
 * Y=1, Z=2); the other two axes hold the radius.
 */
public class btCylinderShape extends btConvexInternalShape {

    private static final long serialVersionUID = 1L;

    /** 0 = X axis, 1 = Y axis, 2 = Z axis. */
    protected int m_upAxis = 1;

    public btCylinderShape(btVector3 halfExtents) {
        m_upAxis = 1;
        btVector3 margin = new btVector3(getMargin(), getMargin(), getMargin());
        btVector3 scaled = halfExtents.copy().mul(m_localScaling);
        m_implicitShapeDimensions.set(scaled.sub(margin));
        setSafeMargin(halfExtents);
        setName("CylinderY");
    }

    public btCylinderShape(double radius, double height) {
        this(new btVector3(radius, 0.5 * height, radius));
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.CYLINDER; }

    public int getUpAxis() { return m_upAxis; }

    public btVector3 getHalfExtentsWithMargin() {
        btVector3 he = getHalfExtentsWithoutMargin().copy();
        btVector3 margin = new btVector3(getMargin(), getMargin(), getMargin());
        return he.add(margin);
    }

    public btVector3 getHalfExtentsWithoutMargin() {
        return m_implicitShapeDimensions;
    }

    @Override
    public void setMargin(double collisionMargin) {
        btVector3 oldMargin = new btVector3(getMargin(), getMargin(), getMargin());
        btVector3 withOldMargin = m_implicitShapeDimensions.copy().add(oldMargin);
        super.setMargin(collisionMargin);
        btVector3 newMargin = new btVector3(getMargin(), getMargin(), getMargin());
        m_implicitShapeDimensions.set(withOldMargin.sub(newMargin));
    }

    @Override
    public void setLocalScaling(btVector3 scaling) {
        btVector3 oldMargin = new btVector3(getMargin(), getMargin(), getMargin());
        btVector3 withOldMargin = m_implicitShapeDimensions.copy().add(oldMargin);
        btVector3 unscaled = new btVector3(
            withOldMargin.x() / m_localScaling.x(),
            withOldMargin.y() / m_localScaling.y(),
            withOldMargin.z() / m_localScaling.z());
        super.setLocalScaling(scaling);
        btVector3 rescaled = new btVector3(
            unscaled.x() * m_localScaling.x(),
            unscaled.y() * m_localScaling.y(),
            unscaled.z() * m_localScaling.z());
        m_implicitShapeDimensions.set(rescaled.sub(oldMargin));
    }

    public void setSafeMargin(btVector3 halfExtents) {
        double minHalf = Math.min(halfExtents.x(),
                       Math.min(halfExtents.y(), halfExtents.z()));
        double safe = Math.min(getMargin(), minHalf * 0.5);
        super.setMargin(safe);
    }

    @Override
    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 vec) {
        return cylinderSupport(getHalfExtentsWithoutMargin(), vec, m_upAxis);
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 sup = localGetSupportingVertexWithoutMargin(vec);
        if (getMargin() != 0.0) {
            btVector3 v = new btVector3(vec);
            if (v.length2() < 1e-12) v.setValue(-1, -1, -1);
            v.normalize();
            sup = sup.add(v.mul(getMargin()));
        }
        return sup;
    }

    /** Maps (axis, XX, YY, ZZ) and computes the cylinder support point. */
    static btVector3 cylinderSupport(btVector3 halfExtents, btVector3 v, int upAxis) {
        // Cylinder support: radius taken from whichever non-up axis we map to XX,
        // height from the up axis mapped to YY.
        int xx, yy, zz;
        switch (upAxis) {
            case 0: xx = 1; yy = 0; zz = 2; break;
            case 2: xx = 0; yy = 2; zz = 1; break;
            default: xx = 0; yy = 1; zz = 2;
        }
        double radius = halfExtents.get(xx);
        double halfHeight = halfExtents.get(yy);
        double s = Math.sqrt(v.get(xx) * v.get(xx) + v.get(zz) * v.get(zz));
        btVector3 tmp = new btVector3();
        if (s != 0.0) {
            double d = radius / s;
            tmp.setValue(xx, v.get(xx) * d);
            tmp.setValue(yy, v.get(yy) < 0.0 ? -halfHeight : halfHeight);
            tmp.setValue(zz, v.get(zz) * d);
        } else {
            tmp.setValue(xx, radius);
            tmp.setValue(yy, v.get(yy) < 0.0 ? -halfHeight : halfHeight);
            tmp.setValue(zz, 0.0);
        }
        return tmp;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btTransformUtil.transformAabb(getHalfExtentsWithoutMargin(), getMargin(), t, aabbMin, aabbMax);
    }

    @Override
    public double boundingSphereRadius() {
        btVector3 he = getHalfExtentsWithMargin();
        double r = Math.max(he.x(), he.z());
        double h = he.y();
        return Math.sqrt(r * r + h * h);
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        int idxRadius, idxHeight;
        switch (m_upAxis) {
            case 0: idxRadius = 1; idxHeight = 0; break;
            case 2: idxRadius = 0; idxHeight = 2; break;
            default: idxRadius = 0; idxHeight = 1;
        }
        btVector3 he = getHalfExtentsWithMargin();
        double r2 = he.get(idxRadius) * he.get(idxRadius);
        double h2 = 4.0 * he.get(idxHeight) * he.get(idxHeight);
        double t1 = (mass / 12.0) * h2 + (mass / 4.0) * r2;
        double t2 = (mass / 2.0) * r2;
        switch (m_upAxis) {
            case 0: inertia.set(t2, t1, t1); break;
            case 2: inertia.set(t1, t1, t2); break;
            default: inertia.set(t1, t2, t1);
        }
        return inertia;
    }

    public double getRadius() { return getHalfExtentsWithMargin().x(); }

    @Override
    public String toString() {
        return "Cylinder(halfExtents=" + getHalfExtentsWithoutMargin() + ")";
    }
}