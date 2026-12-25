/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvex2dShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;

/**
 * Pure-Java port of Bullet3's {@code btConvex2dShape}.
 */
public class btConvex2dShape extends btConvexShape {
    
    private final btConvexShape m_childConvexShape;
    
    public btConvex2dShape(btConvexShape convexChildShape) {
        super(ShapeType.CONVEX_2D_SHAPE_PROXYTYPE);
        m_childConvexShape = convexChildShape;
    }
    
    /**
     * Get the child convex shape.
     */
    public btConvexShape getChildShape() {
        return m_childConvexShape;
    }
    
    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        return m_childConvexShape.localGetSupportingVertex(vec);
    }
    
    @Override
    public void recalculateLocalAabb() {
        m_childConvexShape.recalculateLocalAabb();
        m_localAabbMin.set(m_childConvexShape.m_localAabbMin);
        m_localAabbMax.set(m_childConvexShape.m_localAabbMax);
    }
    
    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        return m_childConvexShape.calculateLocalInertia(mass, inertia);
    }
    
    @Override
    public double boundingSphereRadius() {
        return m_childConvexShape.boundingSphereRadius();
    }

    @Override
    public double getAngularMotionDisc() {
        return m_childConvexShape.boundingSphereRadius();
    }

    @Override
    public ShapeType getShapeType() {
        return ShapeType.CONVEX_2D_SHAPE;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        m_childConvexShape.getAabb(t, aabbMin, aabbMax);
    }
}
