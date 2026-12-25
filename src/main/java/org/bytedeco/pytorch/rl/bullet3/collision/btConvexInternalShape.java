/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexInternalShape}.
 * It holds the local scaling vector and the {@code m_implicitShapeDimensions}
 * that several convex primitives (box, cylinder, cone, capsule) use
 * to express their geometry compactly.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Base for all convex primitive shapes. Mirrors Bullet3's
 * {@code btConvexInternalShape} which derives from
 * {@code btConvexShape} which derives from {@code btCollisionShape}.
 */
public abstract class btConvexInternalShape extends btCollisionShape {

    private static final long serialVersionUID = 1L;

    /** Local scaling applied to the implicit shape dimensions. */
    protected final btVector3 m_localScaling = new btVector3(1.0, 1.0, 1.0);

    /** Used by primitives that store geometry compactly (box / cyl / cone). */
    protected final btVector3 m_implicitShapeDimensions = new btVector3();

    protected btConvexInternalShape() {
        super();
    }

    protected btConvexInternalShape(double margin) {
        super(margin);
    }

    public btVector3 getLocalScaling() { return m_localScaling; }

    public void setLocalScaling(btVector3 s) {
        m_localScaling.set(s);
    }

    public btVector3 getImplicitShapeDimensions() {
        return m_implicitShapeDimensions;
    }

    /**
     * Local support vertex along the given local direction.
     * Concrete primitive must override this.
     */
    public abstract btVector3 localGetSupportingVertex(btVector3 dir);

    public btVector3 localGetSupportingVertexWithoutMargin(btVector3 dir) {
        return localGetSupportingVertex(dir);
    }

    @Override
    public double getAngularMotionDisc() {
        // Default: bounding sphere radius / sqrt(3) as in Bullet3
        return boundingSphereRadius() / btConvexHullMath.SQRT3;
    }
}

/** Internal math helpers shared across convex primitives. */
final class btConvexHullMath {
    static final double SQRT3 = Math.sqrt(3.0);
    private btConvexHullMath() {}
}