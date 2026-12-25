/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexConvexAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btConvexShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btConvexConvexAlgorithm}.
 * 
 * Handles collision detection between two convex shapes using GJK-EPA.
 */
public class btConvexConvexAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_ownManifold = false;
    private btPersistentManifold m_manifoldPtr = null;
    
    /**
     * Create algorithm.
     */
    public btConvexConvexAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with bodies.
     */
    public btConvexConvexAlgorithm(btCollisionAlgorithmConstructionInfo ci,
                                   btCollisionObjectWrapper body0Wrap,
                                   btCollisionObjectWrapper body1Wrap,
                                   btPersistentManifold sharedManifold) {
        super(ci);
        m_manifoldPtr = sharedManifold;
        if (sharedManifold == null && ci.m_dispatcher1 != null) {
            m_ownManifold = true;
        }
    }
    
    @Override
    public void processCollision(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        
        // Get shapes
        btConvexShape convexA = (btConvexShape) body0Wrap.getCollisionShape();
        btConvexShape convexB = (btConvexShape) body1Wrap.getCollisionShape();
        
        // Set up manifold
        if (m_manifoldPtr == null) {
            m_manifoldPtr = new btPersistentManifold();
            m_ownManifold = true;
        }
        resultOut.setPersistentManifold(m_manifoldPtr);
        
        // Set up GJK input
        btGjkEpa2.Input input = new btGjkEpa2.Input();
        
        // Get transforms
        btVector3 originA = body0Wrap.getWorldTransform().m_origin;
        btVector3 originB = body1Wrap.getWorldTransform().m_origin;
        
        // Create support functions for the shapes
        final btConvexShape shapeA = convexA;
        final btConvexShape shapeB = convexB;
        
        input.m_shapeA = (direction, out) -> {
            out.set(shapeA.localGetSupportingVertex(direction));
            return out;
        };
        
        input.m_shapeB = (direction, out) -> {
            out.set(shapeB.localGetSupportingVertex(direction));
            return out;
        };
        
        input.m_transformA_origin.set(originA);
        input.m_transformB_origin.set(originB);
        input.m_radiusA = convexA.getMargin();
        input.m_radiusB = convexB.getMargin();
        
        // Run GJK-EPA
        btGjkEpa2 gjkEpa = new btGjkEpa2();
        btGjkEpa2.Output result = gjkEpa.run(input);
        
        // Process result
        if (result.status == btGjkEpa2.Output.Status.PENETRATING || 
            result.status == btGjkEpa2.Output.Status.CONTACT) {
            
            // Get contact normal (points from B to A)
            btVector3 normal = result.normal;
            
            // Calculate contact point
            btVector3 contactPoint = result.pointOnB;
            
            // Penetration depth is negative for penetrating contacts
            double depth = result.depth;
            
            // Report contact
            if (depth < 0) {
                resultOut.addContactPoint(normal, contactPoint, -depth);
            }
        }
        
        // Refresh contact points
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
        // Not yet implemented for continuous collision detection
        return 1.0;
    }
    
    /**
     * Get all contact manifolds.
     */
    public void getAllContactManifolds(btManifoldArray manifoldArray) {
        if (m_manifoldPtr != null) {
            manifoldArray.add(m_manifoldPtr);
        }
    }
    
    /**
     * Set the manifold.
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
    }
    
    /**
     * Get the manifold.
     */
    public btPersistentManifold getManifold() {
        return m_manifoldPtr;
    }
}
