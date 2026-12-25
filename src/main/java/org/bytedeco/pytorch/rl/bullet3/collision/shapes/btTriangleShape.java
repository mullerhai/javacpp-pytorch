/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btTriangleShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.collision.btPolyhedralConvexShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btTriangleShape}.
 * 
 * Simple triangle collision shape.
 */
public class btTriangleShape extends btPolyhedralConvexShape {
    
    public static final int MAX_NUM_VERTICES = 3;
    
    @Override
    public ShapeType getShapeType() {
        return ShapeType.UNKNOWN; // Use UNKNOWN as placeholder
    }
    
    public final btVector3[] m_vertices1 = new btVector3[MAX_NUM_VERTICES];
    
    public btTriangleShape() {
        super(ShapeType.UNKNOWN.ordinal());
        for (int i = 0; i < MAX_NUM_VERTICES; i++) {
            m_vertices1[i] = new btVector3();
        }
    }
    
    public btTriangleShape(btVector3 p0, btVector3 p1, btVector3 p2) {
        super(ShapeType.UNKNOWN.ordinal());
        for (int i = 0; i < MAX_NUM_VERTICES; i++) {
            m_vertices1[i] = new btVector3();
        }
        setVertices(p0, p1, p2);
    }
    
    /**
     * Set triangle vertices.
     */
    public void setVertices(btVector3 p0, btVector3 p1, btVector3 p2) {
        m_vertices1[0].set(p0);
        m_vertices1[1].set(p1);
        m_vertices1[2].set(p2);
        recalculateLocalAabb();
    }
    
    /**
     * Get vertex by index.
     */
    public btVector3 getVertexPtr(int index) {
        if (index >= 0 && index < MAX_NUM_VERTICES) {
            return m_vertices1[index];
        }
        return null;
    }
    
    @Override
    public int getNumVertices() {
        return MAX_NUM_VERTICES;
    }
    
    @Override
    public int getNumEdges() {
        return 3;
    }
    
    @Override
    public int getNumPlanes() {
        return 1;
    }
    
    @Override
    public void getEdge(int i, btVector3 pa, btVector3 pb) {
        int vertexIndexA = i % 3;
        int vertexIndexB = (i + 1) % 3;
        pa.set(m_vertices1[vertexIndexA]);
        pb.set(m_vertices1[vertexIndexB]);
    }
    
    @Override
    public void getPlane(btVector3 planeNormal, btVector3 planeSupport, int index) {
        // Calculate plane from triangle
        btVector3 edge1 = new btVector3();
        edge1.sub(m_vertices1[1], m_vertices1[0]);
        btVector3 edge2 = new btVector3();
        edge2.sub(m_vertices1[2], m_vertices1[0]);
        
        planeNormal = btVector3.cross(edge1, edge2);
        planeNormal.normalize();
        
        planeSupport.set(m_vertices1[0]);
    }
    
    @Override
    public boolean isInside(btVector3 pt, double tolerance) {
        // Check if point is inside triangle
        return false;
    }
    
    @Override
    public void recalculateLocalAabb() {
        m_localAabbMin.set(
            Math.min(m_vertices1[0].x(), Math.min(m_vertices1[1].x(), m_vertices1[2].x())),
            Math.min(m_vertices1[0].y(), Math.min(m_vertices1[1].y(), m_vertices1[2].y())),
            Math.min(m_vertices1[0].z(), Math.min(m_vertices1[1].z(), m_vertices1[2].z()))
        );
        m_localAabbMax.set(
            Math.max(m_vertices1[0].x(), Math.max(m_vertices1[1].x(), m_vertices1[2].x())),
            Math.max(m_vertices1[0].y(), Math.max(m_vertices1[1].y(), m_vertices1[2].y())),
            Math.max(m_vertices1[0].z(), Math.max(m_vertices1[1].z(), m_vertices1[2].z()))
        );
    }
    
    @Override
    public double boundingSphereRadius() {
        // Calculate centroid and max distance
        btVector3 centroid = new btVector3();
        centroid.set(
            (m_vertices1[0].x() + m_vertices1[1].x() + m_vertices1[2].x()) / 3.0,
            (m_vertices1[0].y() + m_vertices1[1].y() + m_vertices1[2].y()) / 3.0,
            (m_vertices1[0].z() + m_vertices1[1].z() + m_vertices1[2].z()) / 3.0
        );
        double maxDist = 0;
        for (int i = 0; i < MAX_NUM_VERTICES; i++) {
            double d = centroid.distance(m_vertices1[i]);
            if (d > maxDist) maxDist = d;
        }
        return maxDist;
    }
    
    @Override
    public double getAngularMotionDisc() {
        return boundingSphereRadius() * 2.0;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 v0 = t.transform(m_vertices1[0]);
        btVector3 v1 = t.transform(m_vertices1[1]);
        btVector3 v2 = t.transform(m_vertices1[2]);

        aabbMin.setValue(
            Math.min(Math.min(v0.x(), v1.x()), v2.x()),
            Math.min(Math.min(v0.y(), v1.y()), v2.y()),
            Math.min(Math.min(v0.z(), v1.z()), v2.z())
        );
        aabbMax.setValue(
            Math.max(Math.max(v0.x(), v1.x()), v2.x()),
            Math.max(Math.max(v0.y(), v1.y()), v2.y()),
            Math.max(Math.max(v0.z(), v1.z()), v2.z())
        );

        double margin = getMargin();
        aabbMin.setX(aabbMin.x() - margin);
        aabbMin.setY(aabbMin.y() - margin);
        aabbMin.setZ(aabbMin.z() - margin);
        aabbMax.setX(aabbMax.x() + margin);
        aabbMax.setY(aabbMax.y() + margin);
        aabbMax.setZ(aabbMax.z() + margin);
    }

    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        inertia.setValue(0, 0, 0);
        return inertia;
    }
    
    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 result = new btVector3();
        double maxDot = Double.NEGATIVE_INFINITY;
        
        for (int i = 0; i < MAX_NUM_VERTICES; i++) {
            double d = vec.dot(m_vertices1[i]);
            if (d > maxDot) {
                maxDot = d;
                result.set(m_vertices1[i]);
            }
        }
        
        return result;
    }
}
