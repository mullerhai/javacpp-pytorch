/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btMultiSphereShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexShape;

/**
 * Pure-Java port of Bullet3's {@code btMultiSphereShape}.
 * 
 * Collision shape representing multiple spheres - useful for soft bodies and approximate collision.
 */
public class btMultiSphereShape extends btConvexShape {
    
    public static class SphereInfo {
        public final btVector3 m_pos = new btVector3();
        public double m_radius = 0.0;
        
        public SphereInfo() {
        }
        
        public SphereInfo(btVector3 pos, double radius) {
            m_pos.set(pos);
            m_radius = radius;
        }
    }
    
    @Override
    public ShapeType getShapeType() {
        return ShapeType.MULTI_SPHERE;
    }
    
    private final List<SphereInfo> m_spheres = new ArrayList<>();
    
    public btMultiSphereShape() {
        super(ShapeType.MULTI_SPHERE);
    }
    
    /**
     * Create a multi-sphere shape from positions and radii.
     */
    public btMultiSphereShape(List<btVector3> positions, double[] radii) {
        super(ShapeType.MULTI_SPHERE);
        
        int numSpheres = Math.min(positions.size(), radii.length);
        for (int i = 0; i < numSpheres; i++) {
            m_spheres.add(new SphereInfo(positions.get(i), radii[i]));
        }
        
        recalculateLocalAabb();
    }
    
    /**
     * Create a multi-sphere shape from sphere infos.
     */
    public btMultiSphereShape(SphereInfo[] spheres) {
        super(ShapeType.MULTI_SPHERE);
        
        for (SphereInfo info : spheres) {
            m_spheres.add(info);
        }
        
        recalculateLocalAabb();
    }
    
    /**
     * Get number of spheres.
     */
    public int getNumSpheres() {
        return m_spheres.size();
    }

    /**
     * Get sphere info by index.
     */
    public SphereInfo getSphereInfo(int index) {
        if (index >= 0 && index < m_spheres.size()) {
            return m_spheres.get(index);
        }
        return null;
    }

    @Override
    public void recalculateLocalAabb() {
        // Calculate AABB from all spheres
        m_localAabbMin.setValue(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE);
        m_localAabbMax.setValue(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE);
        
        for (SphereInfo sphere : m_spheres) {
            m_localAabbMin.set(
                Math.min(m_localAabbMin.x(), sphere.m_pos.x() - sphere.m_radius),
                Math.min(m_localAabbMin.y(), sphere.m_pos.y() - sphere.m_radius),
                Math.min(m_localAabbMin.z(), sphere.m_pos.z() - sphere.m_radius)
            );
            m_localAabbMax.set(
                Math.max(m_localAabbMax.x(), sphere.m_pos.x() + sphere.m_radius),
                Math.max(m_localAabbMax.y(), sphere.m_pos.y() + sphere.m_radius),
                Math.max(m_localAabbMax.z(), sphere.m_pos.z() + sphere.m_radius)
            );
        }
    }
    
    @Override
    public btVector3 localGetSupportingVertex(btVector3 vec) {
        btVector3 supVertex = new btVector3();
        double maxDot = -Double.MAX_VALUE;
        
        for (SphereInfo sphere : m_spheres) {
            // Support function: position + radius * direction
            btVector3 support = new btVector3(
                sphere.m_pos.x() + sphere.m_radius * vec.x(),
                sphere.m_pos.y() + sphere.m_radius * vec.y(),
                sphere.m_pos.z() + sphere.m_radius * vec.z()
            );
            
            double dot = support.dot(vec);
            if (dot > maxDot) {
                maxDot = dot;
                supVertex.set(support);
            }
        }
        
        return supVertex;
    }
    
    @Override
    public void batchedUnitVectorGetSupportingVertexWithoutMargin(btVector3[] vectors, btVector3[] supportVerticesOut, int numVectors) {
        for (int i = 0; i < numVectors; i++) {
            supportVerticesOut[i] = localGetSupportingVertex(vectors[i]);
        }
    }
    
    @Override
    public double boundingSphereRadius() {
        // Distance from origin to farthest sphere center + radius
        double maxRadius = 0;
        for (SphereInfo sphere : m_spheres) {
            double r = sphere.m_pos.length() + sphere.m_radius;
            if (r > maxRadius) maxRadius = r;
        }
        return maxRadius;
    }

    @Override
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        // Use local AABB transformed by t
        btVector3 halfExtent = new btVector3(
            (m_localAabbMax.x() - m_localAabbMin.x()) * 0.5,
            (m_localAabbMax.y() - m_localAabbMin.y()) * 0.5,
            (m_localAabbMax.z() - m_localAabbMin.z()) * 0.5
        );
        btVector3 center = new btVector3(
            (m_localAabbMax.x() + m_localAabbMin.x()) * 0.5,
            (m_localAabbMax.y() + m_localAabbMin.y()) * 0.5,
            (m_localAabbMax.z() + m_localAabbMin.z()) * 0.5
        );

        // Transform center to world
        btVector3 worldCenter = t.transform(center);

        // Get absolute transformed extent
        double margin = getMargin();
        aabbMin.setValue(
            worldCenter.x() - halfExtent.x() - margin,
            worldCenter.y() - halfExtent.y() - margin,
            worldCenter.z() - halfExtent.z() - margin
        );
        aabbMax.setValue(
            worldCenter.x() + halfExtent.x() + margin,
            worldCenter.y() + halfExtent.y() + margin,
            worldCenter.z() + halfExtent.z() + margin
        );
    }

    @Override
    public double getAngularMotionDisc() {
        return boundingSphereRadius() * 2.0;
    }
    
    @Override
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Approximate as single sphere
        double radius = 0;
        for (SphereInfo sphere : m_spheres) {
            radius = Math.max(radius, sphere.m_radius);
        }
        
        double elem = 0.4 * mass * radius * radius;
        inertia.setValue(elem, elem, elem);
        return inertia;
    }
    
    @Override
    public String toString() {
        return "MultiSphereShape(numSpheres=" + m_spheres.size() + ")";
    }
}
