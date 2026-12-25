/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btBoxShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Oriented box primitive around the origin in local shape coordinates.
 * Half-extents are stored in {@link #m_implicitShapeDimensions}.
 */
public final class btBoxShape extends btConvexInternalShape {

    private static final long serialVersionUID = 1L;

    public btBoxShape(btVector3 boxHalfExtents) {
        btVector3 margin = new btVector3(getMargin(), getMargin(), getMargin());
        btVector3 scaled = boxHalfExtents.copy().mul(m_localScaling);
        m_implicitShapeDimensions.set(scaled.sub(margin));
        setName("Box");
        setSafeMargin(boxHalfExtents);
    }

    public btBoxShape(double halfX, double halfY, double halfZ) {
        this(new btVector3(halfX, halfY, halfZ));
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.BOX; }

    public btVector3 getHalfExtentsWithMargin() {
        btVector3 halfExtents = getHalfExtentsWithoutMargin().copy();
        btVector3 margin = new btVector3(getMargin(), getMargin(), getMargin());
        return halfExtents.add(margin);
    }

    public btVector3 getHalfExtentsWithoutMargin() {
        return m_implicitShapeDimensions;
    }

    /** Sets margin while keeping user-visible half extents constant. */
    public void setMargin(double collisionMargin) {
        btVector3 oldMargin = new btVector3(getMargin(), getMargin(), getMargin());
        btVector3 withOldMargin = m_implicitShapeDimensions.copy().add(oldMargin);
        super.setMargin(collisionMargin);
        btVector3 newMargin = new btVector3(getMargin(), getMargin(), getMargin());
        m_implicitShapeDimensions.set(withOldMargin.sub(newMargin));
    }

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

    /** {@code btFsels(a,b,c) := a >= 0 ? b : c}. */
    private static double fsel(double a, double b, double c) {
        return a >= 0 ? b : c;
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 halfExtents = getHalfExtentsWithMargin();
        return new btVector3(
            fsel(vec.x(),  halfExtents.x(), -halfExtents.x()),
            fsel(vec.y(),  halfExtents.y(), -halfExtents.y()),
            fsel(vec.z(),  halfExtents.z(), -halfExtents.z()));
    }

    @Override
    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 vec) {
        btVector3 halfExtents = getHalfExtentsWithoutMargin();
        return new btVector3(
            fsel(vec.x(),  halfExtents.x(), -halfExtents.x()),
            fsel(vec.y(),  halfExtents.y(), -halfExtents.y()),
            fsel(vec.z(),  halfExtents.z(), -halfExtents.z()));
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btTransformUtil.transformAabb(
            getHalfExtentsWithoutMargin(), getMargin(), t, aabbMin, aabbMax);
    }

    @Override
    public double boundingSphereRadius() {
        btVector3 halfExtents = getHalfExtentsWithMargin();
        return halfExtents.length();
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        btVector3 halfExtents = getHalfExtentsWithMargin();
        double lx = 2.0 * halfExtents.x();
        double ly = 2.0 * halfExtents.y();
        double lz = 2.0 * halfExtents.z();
        double k = mass / 12.0;
        inertia.set(k * (ly * ly + lz * lz),
                   k * (lx * lx + lz * lz),
                   k * (lx * lx + ly * ly));
        return inertia;
    }

    /** Ensures the margin does not exceed half the smallest extent. */
    public void setSafeMargin(btVector3 halfExtents) {
        double minHalf = Math.min(halfExtents.x(),
                       Math.min(halfExtents.y(), halfExtents.z()));
        double safe = Math.min(getMargin(), minHalf * 0.5);
        super.setMargin(safe);
    }

    /** {@code getVertex} fills the i-th corner of the box (0..7). */
    public void getVertex(int i, btVector3 vtx) {
        btVector3 halfExtents = getHalfExtentsWithMargin();
        vtx.set(
            halfExtents.x() * (1 - (i & 1)) - halfExtents.x() * (i & 1),
            halfExtents.y() * (1 - ((i & 2) >> 1)) - halfExtents.y() * ((i & 2) >> 1),
            halfExtents.z() * (1 - ((i & 4) >> 2)) - halfExtents.z() * ((i & 4) >> 2));
    }

    /** 8 corners, 12 edges, 6 face planes. */
    public int getNumVertices() { return 8; }
    public int getNumEdges()   { return 12; }
    public int getNumPlanes()  { return 6; }

    @Override
    public String toString() {
        return "Box(halfExtents=" + getHalfExtentsWithoutMargin() + ")";
    }
}