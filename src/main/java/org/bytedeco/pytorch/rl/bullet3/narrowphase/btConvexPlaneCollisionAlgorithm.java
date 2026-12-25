/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexPlaneCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btConvexShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btStaticPlaneShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btConvexPlaneCollisionAlgorithm}.
 * 
 * Handles collision detection between a convex shape and an infinite plane.
 */
public class btConvexPlaneCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_ownManifold = false;
    private boolean m_isSwapped = false;
    private btPersistentManifold m_manifoldPtr = null;
    
    /**
     * Create algorithm.
     */
    public btConvexPlaneCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with swap flag.
     */
    public btConvexPlaneCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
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
        
        // Determine which body is convex and which is plane
        btCollisionObjectWrapper convexWrap = m_isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper planeWrap = m_isSwapped ? body0Wrap : body1Wrap;
        
        btConvexShape convex = (btConvexShape) convexWrap.getCollisionShape();
        btStaticPlaneShape plane = (btStaticPlaneShape) planeWrap.getCollisionShape();
        
        // Get plane normal and plane constant
        btVector3 planeNormal = plane.getPlaneNormal();
        double planeConstant = plane.getPlaneConstant();
        
        // Transform to world space
        btVector3 worldPlaneNormal = planeWrap.getWorldTransform().getBasis().transform(planeNormal);
        
        // Get convex shape center in world space
        btVector3 convexCenter = convexWrap.getWorldTransform().m_origin;
        
        // Get supporting vertex in opposite direction of plane normal
        btVector3 localSupporting = convex.localGetSupportingVertex(planeNormal.op_mul(-1));
        btVector3 worldSupporting = convexWrap.getWorldTransform().transform(localSupporting);
        
        // Calculate distance from supporting vertex to plane
        double dist = worldPlaneNormal.dot(worldSupporting) + planeConstant;
        
        // Get margin
        double margin = convex.getMargin();
        double penetration = -(dist - margin);
        
        if (penetration > 0) {
            // Calculate contact point on convex shape surface
            btVector3 contactPoint = worldSupporting.op_add(worldPlaneNormal.op_mul(margin));
            
            // Contact normal points from plane to convex
            resultOut.addContactPoint(worldPlaneNormal, contactPoint, penetration);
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
     * Set the manifold.
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
        m_ownManifold = (manifold != null);
    }
}
