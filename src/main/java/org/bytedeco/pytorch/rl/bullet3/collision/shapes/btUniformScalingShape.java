/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btUniformScalingShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btUniformScalingShape}.
 * 
 * Wrapper shape that uniformly scales a child convex shape.
 */
public class btUniformScalingShape extends btConvexShape {
    
    @Override
    public ShapeType getShapeType() {
        return ShapeType.UNIFORM_SCALING_SHAPE;
    }
    
    private final btConvexShape m_childConvexShape;
    private double m_uniformScalingFactor = 1.0;
    
    public btUniformScalingShape(btConvexShape childConvexShape, double uniformScalingFactor) {
        super(ShapeType.UNIFORM_SCALING_SHAPE);
        m_childConvexShape = childConvexShape;
        m_uniformScalingFactor = uniformScalingFactor;
        recalculateLocalAabb();
    }
    
    /**
     * Get the child shape.
     */
    public btConvexShape getChildShape() {
        return m_childConvexShape;
    }
    
    /**
     * Get scaling factor.
     */
    public double getUniformScalingFactor() {
        return m_uniformScalingFactor;
    }
    
    /**
     * Set scaling factor.
     */
    public void setUniformScalingFactor(double scaling) {
        m_uniformScalingFactor = scaling;
        recalculateLocalAabb();
    }
    
    @Override
    public void recalculateLocalAabb() {
        m_childConvexShape.recalculateLocalAabb();
        
        m_localAabbMin.set(
            m_childConvexShape.m_localAabbMin.x() * m_uniformScalingFactor,
            m_childConvexShape.m_localAabbMin.y() * m_uniformScalingFactor,
            m_childConvexShape.m_localAabbMin.z() * m_uniformScalingFactor
        );
        m_localAabbMax.set(
            m_childConvexShape.m_localAabbMax.x() * m_uniformScalingFactor,
            m_childConvexShape.m_localAabbMax.y() * m_uniformScalingFactor,
            m_childConvexShape.m_localAabbMax.z() * m_uniformScalingFactor
        );
    }
    
    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 scaledVec = new btVector3(
            vec.x() / m_uniformScalingFactor,
            vec.y() / m_uniformScalingFactor,
            vec.z() / m_uniformScalingFactor
        );
        btVector3 result = m_childConvexShape.localGetSupportingVertex(scaledVec);
        result.mul(m_uniformScalingFactor);
        return result;
    }
    
    @Override
    public void batchedUnitVectorGetSupportingVertexWithoutMargin(btVector3[] vectors, btVector3[] supportVerticesOut, int numVectors) {
        // Scale vectors
        for (int i = 0; i < numVectors; i++) {
            btVector3 scaledVec = new btVector3(
                vectors[i].x() / m_uniformScalingFactor,
                vectors[i].y() / m_uniformScalingFactor,
                vectors[i].z() / m_uniformScalingFactor
            );
            supportVerticesOut[i] = m_childConvexShape.localGetSupportingVertex(scaledVec);
            supportVerticesOut[i].mul(m_uniformScalingFactor);
        }
    }
    
    @Override
    public double boundingSphereRadius() {
        return m_childConvexShape.boundingSphereRadius() * m_uniformScalingFactor;
    }
    
    @Override
    public double getAngularMotionDisc() {
        return m_childConvexShape.getAngularMotionDisc() * m_uniformScalingFactor;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        // Get unscaled AABB and scale it
        btVector3 childMin = new btVector3();
        btVector3 childMax = new btVector3();
        m_childConvexShape.getAabb(t, childMin, childMax);

        // The scaling is applied uniformly
        double scale = m_uniformScalingFactor;
        btVector3 center = new btVector3(
            (childMin.x() + childMax.x()) * 0.5 * scale,
            (childMin.y() + childMax.y()) * 0.5 * scale,
            (childMin.z() + childMax.z()) * 0.5 * scale
        );
        btVector3 extent = new btVector3(
            (childMax.x() - childMin.x()) * 0.5 * scale,
            (childMax.y() - childMin.y()) * 0.5 * scale,
            (childMax.z() - childMin.z()) * 0.5 * scale
        );

        aabbMin.setValue(center.x() - extent.x(), center.y() - extent.y(), center.z() - extent.z());
        aabbMax.setValue(center.x() + extent.x(), center.y() + extent.y(), center.z() + extent.z());
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Scale inertia by (scaling^5) for volume
        double scaledMass = mass * Math.pow(m_uniformScalingFactor, 5);
        return m_childConvexShape.calculateLocalInertia(scaledMass, inertia);
    }
    
    @Override
    public String toString() {
        return "UniformScalingShape(scaling=" + m_uniformScalingFactor + ")";
    }
}
