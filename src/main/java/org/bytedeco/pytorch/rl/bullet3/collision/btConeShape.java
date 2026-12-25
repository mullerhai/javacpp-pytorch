/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConeShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Cone primitive. The base axis is {@code m_coneIndices[1]}; the two
 * radial axes are {@code m_coneIndices[0]} and {@code m_coneIndices[2]}.
 */
public class btConeShape extends btConvexInternalShape {

    private static final long serialVersionUID = 1L;

    private double m_sinAngle;
    private double m_radius;
    private double m_height;
    private final int[] m_coneIndices = new int[3];

    public btConeShape(double radius, double height) {
        m_radius = radius;
        m_height = height;
        setConeUpIndex(1);
        m_sinAngle = m_radius / Math.sqrt(m_radius * m_radius + m_height * m_height);
        setName("Cone");
    }

    public btConeShape(double radius, double height, int upIndex) {
        m_radius = radius;
        m_height = height;
        setConeUpIndex(upIndex);
        m_sinAngle = m_radius / Math.sqrt(m_radius * m_radius + m_height * m_height);
        setName("Cone" + "XYZ".charAt(upIndex));
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.CONE; }

    public double getRadius() { return m_radius; }
    public double getHeight() { return m_height; }
    public void setRadius(double r) { m_radius = r; m_sinAngle = r / Math.sqrt(r * r + m_height * m_height); }
    public void setHeight(double h) { m_height = h; m_sinAngle = m_radius / Math.sqrt(m_radius * m_radius + h * h); }

    public int getConeUpIndex() { return m_coneIndices[1]; }

    public void setConeUpIndex(int upIndex) {
        switch (upIndex) {
            case 0: m_coneIndices[0] = 1; m_coneIndices[1] = 0; m_coneIndices[2] = 2; break;
            case 1: m_coneIndices[0] = 0; m_coneIndices[1] = 1; m_coneIndices[2] = 2; break;
            case 2: m_coneIndices[0] = 0; m_coneIndices[1] = 2; m_coneIndices[2] = 1; break;
            default: throw new IllegalArgumentException("upIndex out of range");
        }
        m_implicitShapeDimensions.setValue(m_coneIndices[0], m_radius);
        m_implicitShapeDimensions.setValue(m_coneIndices[1], m_height);
        m_implicitShapeDimensions.setValue(m_coneIndices[2], m_radius);
    }

    private btVector3 coneLocalSupport(btVector3 v) {
        double halfHeight = 0.5 * m_height;
        if (v.get(m_coneIndices[1]) > v.length() * m_sinAngle) {
            btVector3 tmp = new btVector3();
            tmp.setValue(m_coneIndices[0], 0);
            tmp.setValue(m_coneIndices[1], halfHeight);
            tmp.setValue(m_coneIndices[2], 0);
            return tmp;
        } else {
            double s = Math.sqrt(v.get(m_coneIndices[0]) * v.get(m_coneIndices[0])
                               + v.get(m_coneIndices[2]) * v.get(m_coneIndices[2]));
            btVector3 tmp = new btVector3();
            if (s > btScalar.SIMD_EPSILON) {
                double d = m_radius / s;
                tmp.setValue(m_coneIndices[0], v.get(m_coneIndices[0]) * d);
                tmp.setValue(m_coneIndices[1], -halfHeight);
                tmp.setValue(m_coneIndices[2], v.get(m_coneIndices[2]) * d);
            } else {
                tmp.setValue(m_coneIndices[0], 0);
                tmp.setValue(m_coneIndices[1], -halfHeight);
                tmp.setValue(m_coneIndices[2], 0);
            }
            return tmp;
        }
    }

    @Override
    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 vec) {
        return coneLocalSupport(vec);
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 sup = coneLocalSupport(vec);
        if (getMargin() != 0.0) {
            btVector3 v = new btVector3(vec);
            if (v.length2() < btScalar.SIMD_EPSILON * btScalar.SIMD_EPSILON) v.setValue(-1, -1, -1);
            v.normalize();
            sup = sup.add(v.mul(getMargin()));
        }
        return sup;
    }

    @Override
    public void setLocalScaling(btVector3 scaling) {
        int axis = m_coneIndices[1];
        int r1 = m_coneIndices[0];
        int r2 = m_coneIndices[2];
        m_height *= scaling.get(axis) / m_localScaling.get(axis);
        m_radius *= (scaling.get(r1) / m_localScaling.get(r1) + scaling.get(r2) / m_localScaling.get(r2)) / 2;
        m_sinAngle = m_radius / Math.sqrt(m_radius * m_radius + m_height * m_height);
        super.setLocalScaling(scaling);
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        // Use the bounding box enclosing the cone.
        double r = m_radius;
        double h = m_height;
        btVector3 he = new btVector3(r, h * 0.5, r);
        // Map the up axis to the right component.
        btVector3 mapped = new btVector3();
        mapped.setValue(m_coneIndices[0], r);
        mapped.setValue(m_coneIndices[1], h * 0.5);
        mapped.setValue(m_coneIndices[2], r);
        btTransformUtil.transformAabb(mapped, getMargin(), t, aabbMin, aabbMax);
    }

    @Override
    public double boundingSphereRadius() {
        return Math.sqrt(m_radius * m_radius + 0.25 * m_height * m_height);
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Bullet3 uses bounding-box approximation for cones.
        btVector3 aabbMin = new btVector3(), aabbMax = new btVector3();
        btTransform id = new btTransform();
        id.setIdentity();
        getAabb(id, aabbMin, aabbMax);
        btVector3 half = new btVector3(
            (aabbMax.x() - aabbMin.x()) * 0.5,
            (aabbMax.y() - aabbMin.y()) * 0.5,
            (aabbMax.z() - aabbMin.z()) * 0.5);
        double margin = getMargin();
        double lx = 2.0 * (half.x() + margin);
        double ly = 2.0 * (half.y() + margin);
        double lz = 2.0 * (half.z() + margin);
        double k = mass / 12.0;
        inertia.set(k * (ly * ly + lz * lz),
                   k * (lx * lx + lz * lz),
                   k * (lx * lx + ly * ly));
        return inertia;
    }

    @Override
    public String toString() {
        return "Cone(radius=" + m_radius + ", height=" + m_height + ")";
    }
}