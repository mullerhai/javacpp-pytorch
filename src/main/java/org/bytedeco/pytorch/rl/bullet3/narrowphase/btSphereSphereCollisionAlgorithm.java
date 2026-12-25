/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSphereSphereCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionDispatcher;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btSphereSphereCollisionAlgorithm}.
 * 
 * Handles collision detection between two sphere shapes.
 */
public class btSphereSphereCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_ownManifold = false;
    private btPersistentManifold m_manifoldPtr = null;
    
    /**
     * Create algorithm with existing manifold.
     */
    public btSphereSphereCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with optional new manifold.
     */
    public btSphereSphereCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
                                            btCollisionObjectWrapper body0Wrap,
                                            btCollisionObjectWrapper body1Wrap) {
        super(ci);
        
        // Try to get existing manifold from dispatcher
        if (m_dispatcher != null && m_dispatcher instanceof btCollisionDispatcher) {
            btCollisionDispatcher dispatcher = (btCollisionDispatcher) m_dispatcher;
            // Get manifold from dispatcher if bodies need collision
            Object body0 = body0Wrap.getCollisionObject();
            Object body1 = body1Wrap.getCollisionObject();
            if (body0 != null && body1 != null && dispatcher.needsCollision(
                    (btCollisionObject) body0,
                    (btCollisionObject) body1)) {
                // Dispatcher will provide manifold
            }
        }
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
        
        // Get sphere shapes
        btSphereShape sphere0 = (btSphereShape) body0Wrap.getCollisionShape();
        btSphereShape sphere1 = (btSphereShape) body1Wrap.getCollisionShape();
        
        // Get sphere centers in world space
        btVector3 center0 = body0Wrap.getWorldTransform().m_origin;
        btVector3 center1 = body1Wrap.getWorldTransform().m_origin;
        
        // Calculate distance between centers
        btVector3 diff = center0.op_sub(center1);
        double dist = diff.length();
        
        double radius0 = sphere0.getRadius();
        double radius1 = sphere1.getRadius();
        double combinedRadius = radius0 + radius1;
        
        // If distance is greater than combined radius, no collision
        double threshold = resultOut.m_closestPointDistanceThreshold;
        if (dist > combinedRadius + threshold) {
            return;
        }
        
        // Calculate penetration depth (negative means penetration)
        double penetration = dist - combinedRadius;
        
        // Calculate contact normal on surface of B (from center1 to center0)
        btVector3 normal = new btVector3();
        if (dist > 1e-6) {
            // Normal points from center1 to center0
            normal.set(diff.x() / dist, diff.y() / dist, diff.z() / dist);
        } else {
            // Spheres are at same position, use default normal
            normal.set(1, 0, 0);
        }
        
        // Contact point on B (sphere1 surface)
        btVector3 pos1 = new btVector3(
            center1.x() + normal.x() * radius1,
            center1.y() + normal.y() * radius1,
            center1.z() + normal.z() * radius1
        );
        
        // Report contact - normal points from B to A
        resultOut.addContactPoint(
            normal,           // Normal pointing from B to A
            pos1,             // Contact point on B
            penetration       // Negative if penetrating
        );
        
        // Refresh contact points for persistence
        resultOut.refreshContactPoints();
    }
    
    @Override
    public double calculateTimeOfImpact(
            btCollisionObject body0,
            btCollisionObject body1,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        // Not yet implemented for continuous collision detection
        return 1.0;
    }
    
    /**
     * Set the manifold for this algorithm.
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
        m_ownManifold = (manifold != null);
    }
    
    /**
     * Get the manifold used by this algorithm.
     */
    public btPersistentManifold getManifold() {
        return m_manifoldPtr;
    }
}
