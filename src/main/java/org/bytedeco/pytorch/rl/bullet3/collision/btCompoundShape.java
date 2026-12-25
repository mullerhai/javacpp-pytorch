/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCompoundShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Compound shape that combines multiple primitive shapes with their own
 * local transforms. The Java port supports the brute-force path
 * (no dynamic AABB tree) which suffices for collision dispatch and is
 * faithful to Bullet3's API surface.
 */
public final class btCompoundShape extends btCollisionShape {

    private static final long serialVersionUID = 1L;

    private final List<btCompoundShapeChild> m_children = new ArrayList<>();
    private final btVector3 m_localAabbMin = new btVector3();
    private final btVector3 m_localAabbMax = new btVector3();
    private int m_updateRevision;
    private final btVector3 m_localScaling = new btVector3(1.0, 1.0, 1.0);

    public btCompoundShape() {
        super(0.0);
        recalculateLocalAabb();
        setName("Compound");
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.COMPOUND; }

    public void addChildShape(btTransform localTransform, btCollisionShape shape) {
        m_children.add(new btCompoundShapeChild(localTransform, shape));
        m_updateRevision++;
        recalculateLocalAabb();
    }

    public int getNumChildShapes() { return m_children.size(); }

    public btCollisionShape getChildShape(int i) {
        return m_children.get(i).m_childShape;
    }

    public btTransform getChildTransform(int i) {
        return m_children.get(i).m_transform;
    }

    public List<btCompoundShapeChild> getChildList() { return m_children; }

    public void removeChildShape(btCollisionShape shape) {
        m_children.removeIf(c -> c.m_childShape == shape);
        m_updateRevision++;
        recalculateLocalAabb();
    }

    public void removeChildShapeByIndex(int i) {
        m_children.remove(i);
        m_updateRevision++;
        recalculateLocalAabb();
    }

    public void updateChildTransform(int i, btTransform newT) {
        m_children.get(i).m_transform.setValue(newT);
        m_updateRevision++;
        recalculateLocalAabb();
    }

    public void recalculateLocalAabb() {
        if (m_children.isEmpty()) {
            m_localAabbMin.setValue(0, 0, 0);
            m_localAabbMax.setValue(0, 0, 0);
            return;
        }
        btVector3 aabbMin = new btVector3();
        btVector3 aabbMax = new btVector3();
        boolean first = true;
        for (btCompoundShapeChild c : m_children) {
            c.m_childShape.getAabb(c.m_transform, aabbMin, aabbMax);
            if (first) {
                m_localAabbMin.setValue(aabbMin);
                m_localAabbMax.setValue(aabbMax);
                first = false;
            } else {
                if (aabbMin.x() < m_localAabbMin.x()) m_localAabbMin.setX(aabbMin.x());
                if (aabbMin.y() < m_localAabbMin.y()) m_localAabbMin.setY(aabbMin.y());
                if (aabbMin.z() < m_localAabbMin.z()) m_localAabbMin.setZ(aabbMin.z());
                if (aabbMax.x() > m_localAabbMax.x()) m_localAabbMax.setX(aabbMax.x());
                if (aabbMax.y() > m_localAabbMax.y()) m_localAabbMax.setY(aabbMax.y());
                if (aabbMax.z() > m_localAabbMax.z()) m_localAabbMax.setZ(aabbMax.z());
            }
        }
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 localMin = new btVector3();
        btVector3 localMax = new btVector3();
        boolean first = true;
        btVector3 childMin = new btVector3();
        btVector3 childMax = new btVector3();
        for (btCompoundShapeChild c : m_children) {
            btTransform world = new btTransform(t).mul(c.m_transform);
            c.m_childShape.getAabb(world, childMin, childMax);
            if (first) {
                localMin.setValue(childMin);
                localMax.setValue(childMax);
                first = false;
            } else {
                if (childMin.x() < localMin.x()) localMin.setX(childMin.x());
                if (childMin.y() < localMin.y()) localMin.setY(childMin.y());
                if (childMin.z() < localMin.z()) localMin.setZ(childMin.z());
                if (childMax.x() > localMax.x()) localMax.setX(childMax.x());
                if (childMax.y() > localMax.y()) localMax.setY(childMax.y());
                if (childMax.z() > localMax.z()) localMax.setZ(childMax.z());
            }
        }
        aabbMin.setValue(localMin);
        aabbMax.setValue(localMax);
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
        m_localScaling.setValue(scaling);
    }

    public btVector3 getLocalScaling() { return m_localScaling; }

    public int getUpdateRevision() { return m_updateRevision; }

    @Override
    public double getAngularMotionDisc() {
        return boundingSphereRadius();
    }

    @Override
    public String toString() {
        return "Compound(numChildren=" + m_children.size() + ")";
    }
}