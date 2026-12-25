/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's collision shape hierarchy.
 * Reference: bullet3-master/src/BulletCollision/CollisionShapes/.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import java.io.Serializable;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;

/**
 * Abstract base class of every collision shape. Mirrors
 * {@code btCollisionShape} in Bullet3.
 */
public abstract class btCollisionShape implements Serializable {

    private static final long serialVersionUID = 1L;

    protected double m_margin;
    protected String m_name;
    protected ShapeType m_shapeType = ShapeType.UNKNOWN;
    protected btVector3 m_localScaling = new btVector3(1, 1, 1);
    
    // Local AABB - public for easy access
    public btVector3 m_localAabbMin = new btVector3();
    public btVector3 m_localAabbMax = new btVector3();
    public double m_collisionMargin = 0.04;

    protected btCollisionShape() {
        this(0.04);
    }

    protected btCollisionShape(double margin) {
        m_margin = margin;
        m_name = "shape";
    }

    protected btCollisionShape(int shapeType) {
        this(0.04);
        m_shapeType = ShapeType.UNKNOWN; // Default, can be updated
    }

    public abstract ShapeType getShapeType();

    /** Local AABB in the shape's local frame. */
    public abstract void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax);

    /** Local bounding sphere radius (centered at the shape's origin). */
    public abstract double boundingSphereRadius();

    /** Local inertia tensor for unit mass, scaled by mass at the call site. */
    public abstract btVector3 calculateLocalInertia(double mass, btVector3 inertia);

    /** Largest component of the diagonal of the local support function. */
    public abstract double getAngularMotionDisc();

    /**
     * Local-frame support vertex along the given direction. Many primitives
     * (sphere, box, convex hull, etc.) need this for GJK. Concave shapes
     * fall back to the deepest vertex by default; subclasses may override.
     */
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        return btVector3.ZERO;
    }

    /**
     * Variant used by GJK: computes the local support vertex and writes
     * the result into the {@code out} vector, returning it for chaining.
     * The default implementation just delegates to
     * {@link #localGetSupportingVertex}; subclasses may override for
     * efficiency.
     */
    public btVector3 localGetSupportingVertexLocal(btVector3 vec, btVector3 out) {
        out.setValue(localGetSupportingVertex(vec));
        return out;
    }

    /** Local scaling - default to no-op for shapes that ignore scaling. */
    public void setLocalScaling(btVector3 scaling) {
        // No-op by default; primitives override to scale geometry.
    }

    /** Local scaling - default to identity. */
    public btVector3 getLocalScaling() { return new btVector3(1.0, 1.0, 1.0); }

    /** Equivalent of C++ {@code getMargin}: contact-margin width. */
    public double getMargin() { return m_margin; }

    public void setMargin(double margin) { m_margin = margin; }

    /** Recalculate local AABB. Default implementation does nothing. */
    public void recalculateLocalAabb() {
        // Override in subclasses to compute AABB from shape geometry
    }

    /**
     * Check if this is a convex shape.
     * Default implementation returns false.
     * @return true if convex
     */
    public boolean isConvex() {
        return false;
    }

    public String getName() { return m_name; }
    public void setName(String name) { m_name = name; }

    /** Default name-to-string using shape type. */
    @Override
    public String toString() {
        return getShapeType() + "(" + getClass().getSimpleName() + ")";
    }
}