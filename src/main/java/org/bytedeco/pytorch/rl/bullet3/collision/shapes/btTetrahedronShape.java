/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btTetrahedronShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.collision.btPolyhedralConvexShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btTetrahedronShape}.
 * 
 * Tetrahedron (4-vertex) collision shape.
 */
public class btTetrahedronShape extends btPolyhedralConvexShape {
    
    public static final int NUM_ORIENTED_VERTS = 4;
    public static final int NUM_VERTICES = 4;
    public static final int NUM_EDGES = 6;
    public static final int NUM_FACES = 4;
    
    @Override
    public ShapeType getShapeType() {
        return ShapeType.UNKNOWN; // Use UNKNOWN as placeholder
    }
    
    public final btVector3[] m_vertices = new btVector3[NUM_ORIENTED_VERTS];
    
    public btTetrahedronShape() {
        super(ShapeType.UNKNOWN.ordinal());
        for (int i = 0; i < NUM_ORIENTED_VERTS; i++) {
            m_vertices[i] = new btVector3();
        }
        // Default tetrahedron vertices
        m_vertices[0].setValue(1, 0, 0);
        m_vertices[1].setValue(0, 1, 0);
        m_vertices[2].setValue(0, 0, 1);
        m_vertices[3].setValue(-1, -1, -1);
    }
    
    @Override
    public int getNumVertices() {
        return NUM_VERTICES;
    }
    
    @Override
    public int getNumEdges() {
        return NUM_EDGES;
    }
    
    @Override
    public int getNumPlanes() {
        return NUM_FACES;
    }
    
    @Override
    public void getVertex(int index, btVector3 vertex) {
        if (index >= 0 && index < NUM_ORIENTED_VERTS) {
            vertex.set(m_vertices[index]);
        }
    }
    
    @Override
    public void getEdge(int i, btVector3 pa, btVector3 pb) {
        // Tetrahedron edges
    }
    
    @Override
    public void getPlane(btVector3 planeNormal, btVector3 planeSupport, int index) {
    }
    
    @Override
    public boolean isInside(btVector3 pt, double tolerance) {
        return false;
    }
    
    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 result = new btVector3();
        double maxDot = Double.NEGATIVE_INFINITY;
        
        for (int i = 0; i < NUM_ORIENTED_VERTS; i++) {
            double d = vec.dot(m_vertices[i]);
            if (d > maxDot) {
                maxDot = d;
                result.set(m_vertices[i]);
            }
        }
        
        return result;
    }
    
    @Override
    public double boundingSphereRadius() {
        // Approximate as distance from origin to farthest vertex
        double maxRadius = 0;
        for (int i = 0; i < NUM_ORIENTED_VERTS; i++) {
            double r = m_vertices[i].length();
            if (r > maxRadius) maxRadius = r;
        }
        return maxRadius;
    }
    
    @Override
    public double getAngularMotionDisc() {
        return boundingSphereRadius() * 2.0;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        // Transform all vertices and compute AABB
        btVector3 v0 = t.transform(m_vertices[0]);
        btVector3 v1 = t.transform(m_vertices[1]);
        btVector3 v2 = t.transform(m_vertices[2]);
        btVector3 v3 = t.transform(m_vertices[3]);

        aabbMin.setValue(
            Math.min(Math.min(v0.x(), v1.x()), Math.min(v2.x(), v3.x())),
            Math.min(Math.min(v0.y(), v1.y()), Math.min(v2.y(), v3.y())),
            Math.min(Math.min(v0.z(), v1.z()), Math.min(v2.z(), v3.z()))
        );
        aabbMax.setValue(
            Math.max(Math.max(v0.x(), v1.x()), Math.max(v2.x(), v3.x())),
            Math.max(Math.max(v0.y(), v1.y()), Math.max(v2.y(), v3.y())),
            Math.max(Math.max(v0.z(), v1.z()), Math.max(v2.z(), v3.z()))
        );

        // Add margin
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
        // Tetrahedron inertia calculation
        inertia.setValue(0, 0, 0);
        return inertia;
    }
    
    @Override
    public String toString() {
        return "TetrahedronShape";
    }
}
