/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSphereShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Implicit sphere centered at local origin with given radius.
 *
 * <h2>★ Defect fixed here ★ (V2)</h2>
 *
 * <p>The previous implementation used the <b>radius itself</b> as the
 * collision margin and then added the margin to the radius again in
 * {@code localGetSupportingVertex}:</p>
 *
 * <pre>{@code
 *   super.setMargin(radius);              // margin = radius
 *   getMargin()          -> radius       // 0.5
 *   localGetSupportingVertex:
 *       sup.mul(getRadius() + getMargin())   // 0.5 + 0.5 = 1.0  ← twice too big
 * }</pre>
 *
 * <p>Every sphere therefore behaved like a sphere of <b>double</b> its
 * radius.  Two spheres of radius {@code 0.5} whose centres are {@code 0.8}
 * apart were reported as penetrating by {@code 2.0} instead of {@code 0.2},
 * and the GJK/EPA narrow phase produced a garbage contact normal (the
 * penetration depth was so large that the support-point direction was
 * meaningless).  The sequential-impulse solver then applied enormous
 * impulses and the bodies were launched across the world.</p>
 *
 * <p>Bullet3's actual convention is that the sphere's <em>radius already
 * includes</em> the collision margin ({@code btSphereShape::getMargin()}
 * returns {@code 0}, i.e. the default {@code COLLISION_MARGIN} is folded
 * into the radius by {@code btSphereShape::setRadius}).  This port now
 * follows that convention:</p>
 *
 * <ul>
 *   <li>{@code getMargin()} returns {@code 0} — the radius is the full
 *       extent of the shape;</li>
 *   <li>{@code localGetSupportingVertex()} returns a point at exactly
 *       {@code radius};</li>
 *   <li>the AABB uses the radius (not the margin) as the half extent.</li>
 * </ul>
 */
public final class btSphereShape extends btConvexInternalShape {

    private static final long serialVersionUID = 1L;

    public btSphereShape(double radius) {
        m_localScaling.setValue(1.0, 1.0, 1.0);
        m_implicitShapeDimensions.setZero();
        m_implicitShapeDimensions.setX(radius);
        // ★ V2: the radius already includes the collision margin, so the
        // margin itself is zero (Bullet3: `btSphereShape::getMargin()`).
        super.setMargin(0.0);
        setName("Sphere");
    }

    @Override
    public ShapeType getShapeType() { return ShapeType.SPHERE; }

    public double getRadius() {
        return m_implicitShapeDimensions.x() * m_localScaling.x();
    }

    public void setUnscaledRadius(double radius) {
        m_implicitShapeDimensions.setX(radius);
    }

    @Override
    public double getMargin() {
        // ★ V2: the radius includes the margin, so the margin is zero.
        // Returning the radius here doubled the shape's extent.
        return 0.0;
    }

    @Override
    public void setMargin(double margin) {
        // The margin is folded into the radius; setting it is a no-op so that
        // the shape's extent stays consistent.
    }

    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 sup = new btVector3(vec);
        sup.normalize();
        // ★ V2: the support point lies exactly on the sphere surface.
        sup.mul(getRadius());
        return sup;
    }

    @Override
    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 vec) {
        btVector3 sup = new btVector3(vec);
        sup.normalize();
        sup.mul(getRadius());
        return sup;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        // ★ V2: the half extent is the radius, not the margin.
        btVector3 r = new btVector3(getRadius(), getRadius(), getRadius());
        aabbMin.set(t.m_origin.x() - r.x(), t.m_origin.y() - r.y(), t.m_origin.z() - r.z());
        aabbMax.set(t.m_origin.x() + r.x(), t.m_origin.y() + r.y(), t.m_origin.z() + r.z());
    }

    @Override
    public double boundingSphereRadius() {
        return getRadius();
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        double r = getRadius();
        double v = 0.4 * mass * r * r;
        inertia.set(v, v, v);
        return inertia;
    }

    @Override
    public String toString() {
        return "Sphere(radius=" + getRadius() + ")";
    }
}
