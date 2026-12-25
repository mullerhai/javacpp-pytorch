/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSphereTriangleCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btSphereTriangleCollisionAlgorithm}.
 * 
 * Handles collision detection between a sphere and a triangle.
 */
public class btSphereTriangleCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_ownManifold = false;
    private boolean m_isSwapped = false;
    private btPersistentManifold m_manifoldPtr = null;
    
    /**
     * Create algorithm.
     */
    public btSphereTriangleCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with swap flag.
     */
    public btSphereTriangleCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
                                              btCollisionObjectWrapper body0Wrap,
                                              btCollisionObjectWrapper body1Wrap,
                                              boolean isSwapped) {
        super(ci);
        m_isSwapped = isSwapped;
    }
    
    @Override
    public void processCollision(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        
        if (m_manifoldPtr == null) {
            return;
        }
        
        resultOut.setPersistentManifold(m_manifoldPtr);
        
        // Get sphere and triangle based on swap
        btCollisionObjectWrapper sphereWrap = m_isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper triWrap = m_isSwapped ? body0Wrap : body1Wrap;
        
        btSphereShape sphere = (btSphereShape) sphereWrap.getCollisionShape();
        double radius = sphere.getRadius();
        btVector3 sphereCenter = sphereWrap.getWorldTransform().m_origin;
        
        // Get triangle vertices in world space
        btVector3 v0 = triWrap.getWorldTransform().transform(new btVector3());
        btVector3 v1 = triWrap.getWorldTransform().transform(new btVector3(1, 0, 0));
        btVector3 v2 = triWrap.getWorldTransform().transform(new btVector3(0, 1, 0));
        
        // For now, use simplified sphere-box collision for triangle
        // In a full implementation, we would use the actual triangle vertices
        btVector3 closestPoint = closestPointOnTriangle(v0, v1, v2, sphereCenter);
        btVector3 diff = sphereCenter.op_sub(closestPoint);
        double dist = diff.length();
        
        double combinedRadius = radius + 0.01; // Small margin for triangle
        if (dist < combinedRadius) {
            double penetration = dist - combinedRadius;
            btVector3 normal = new btVector3();
            if (dist > 1e-6) {
                normal.set(diff.x() / dist, diff.y() / dist, diff.z() / dist);
            } else {
                // Sphere center is on triangle, use triangle normal
                btVector3 edge1 = v1.op_sub(v0);
                btVector3 edge2 = v2.op_sub(v0);
                normal = btVector3.cross(edge1, edge2);
                normal.normalize();
            }
            
            resultOut.addContactPoint(normal, closestPoint, penetration);
        }
        
        if (m_ownManifold) {
            resultOut.refreshContactPoints();
        }
    }
    
    @Override
    public double calculateTimeOfImpact(
            btCollisionObject body0,
            btCollisionObject body1,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        return 1.0;
    }
    
    /**
     * Find closest point on triangle to a given point.
     */
    private btVector3 closestPointOnTriangle(btVector3 v0, btVector3 v1, btVector3 v2, btVector3 p) {
        btVector3 edge0 = v1.op_sub(v0);
        btVector3 edge1 = v2.op_sub(v0);
        btVector3 v0v0 = v0.op_sub(v0);
        btVector3 v0p = p.op_sub(v0);
        
        double a = edge0.dot(edge0);
        double b = edge0.dot(edge1);
        double c = edge1.dot(edge1);
        double d = edge0.dot(v0p);
        double e = edge1.dot(v0p);
        
        double det = a * c - b * b;
        double s = b * e - c * d;
        double t = b * d - a * e;
        
        if (s + t < det) {
            if (s < 0) {
                if (t < 0) {
                    // Region 4: outside edge v0-v1, closest to v1
                    return closestPointOnSegment(v0, v1, p);
                } else {
                    // Region 3: on edge v0-v2
                    return closestPointOnSegment(v0, v2, p);
                }
            } else if (t < 0) {
                // Region 5: on edge v1-v2
                return closestPointOnSegment(v1, v2, p);
            } else {
                // Region 0: inside face
                double invDet = 1.0 / det;
                s *= invDet;
                t *= invDet;
                return v0.op_add(edge0.op_mul(s)).op_add(edge1.op_mul(t));
            }
        } else {
            if (s < 0) {
                // Region 2: closest to edge v0-v2
                return closestPointOnSegment(v0, v2, p);
            } else if (t < 0) {
                // Region 6: closest to edge v1-v2
                return closestPointOnSegment(v1, v2, p);
            } else {
                // Region 1: closest to vertex v2
                return v2;
            }
        }
    }
    
    /**
     * Find closest point on line segment.
     */
    private btVector3 closestPointOnSegment(btVector3 a, btVector3 b, btVector3 p) {
        btVector3 ab = b.op_sub(a);
        double t = p.op_sub(a).dot(ab) / ab.dot(ab);
        t = Math.max(0, Math.min(1, t));
        return a.op_add(ab.op_mul(t));
    }
    
    /**
     * Set the manifold.
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
        m_ownManifold = (manifold != null);
    }
}
