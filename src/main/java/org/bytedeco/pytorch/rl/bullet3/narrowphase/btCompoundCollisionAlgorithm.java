/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCompoundCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCompoundShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionDispatcher;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btCompoundCollisionAlgorithm}.
 * 
 * Handles collision detection between compound shapes and other shapes.
 */
public class btCompoundCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_isSwapped = false;
    
    /**
     * Create algorithm.
     */
    public btCompoundCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with swap flag.
     */
    public btCompoundCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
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
        
        // Determine which body is compound
        btCollisionObjectWrapper compoundWrap = m_isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper otherWrap = m_isSwapped ? body0Wrap : body1Wrap;
        
        btCompoundShape compoundShape = (btCompoundShape) compoundWrap.getCollisionShape();
        if (compoundShape == null) return;
        
        // Get compound transform
        btTransform compoundTrans = compoundWrap.getWorldTransform();
        btCollisionShape otherShape = otherWrap.getCollisionShape();
        
        // Iterate through all children of the compound shape
        int numChildren = compoundShape.getNumChildShapes();
        
        for (int i = 0; i < numChildren; i++) {
            btCollisionShape childShape = compoundShape.getChildShape(i);
            btTransform childTrans = compoundShape.getChildTransform(i);
            
            // Create wrapper for child
            btTransform compoundChildTrans = btTransform.mult(compoundTrans, childTrans);
            btCollisionObjectWrapper childWrap = new btCollisionObjectWrapper(
                compoundWrap, childShape, compoundWrap.getCollisionObject(),
                compoundChildTrans, i, 0);
            
            // Check if this child overlaps with the other shape using AABB
            btVector3 aabbMin = new btVector3();
            btVector3 aabbMax = new btVector3();
            childShape.getAabb(compoundChildTrans, aabbMin, aabbMax);
            
            btVector3 otherAabbMin = new btVector3();
            btVector3 otherAabbMax = new btVector3();
            otherShape.getAabb(otherWrap.getWorldTransform(), otherAabbMin, otherAabbMax);
            
            // Check AABB overlap
            if (!aabbsOverlap(aabbMin, aabbMax, otherAabbMin, otherAabbMax)) {
                continue;
            }
            
            // Find collision algorithm for this child-other pair
            if (dispatchInfo.m_dispatcher != null) {
                btCollisionAlgorithm algo = null;
                if (dispatchInfo.m_dispatcher instanceof btCollisionDispatcher) {
                    btCollisionDispatcher dispatcher =
                        (btCollisionDispatcher) dispatchInfo.m_dispatcher;
                    algo = dispatcher.findAlgorithm(
                        childWrap, otherWrap, null, 0);
                }
                
                if (algo != null) {
                    // Save original wrappers
                    btCollisionObjectWrapper savedWrap = null;
                    boolean body0IsCompound = false;
                    
                    if (resultOut.getBody0Internal() == compoundWrap.getCollisionObject()) {
                        savedWrap = resultOut.getBody0Wrap();
                        resultOut.setBody0Wrap(childWrap);
                        body0IsCompound = true;
                    } else {
                        savedWrap = resultOut.getBody1Wrap();
                        resultOut.setBody1Wrap(childWrap);
                    }
                    
                    // Set shape identifiers
                    if (body0IsCompound) {
                        resultOut.setShapeIdentifiersA(i, 0);
                    } else {
                        resultOut.setShapeIdentifiersB(i, 0);
                    }
                    
                    // Process collision
                    algo.processCollision(childWrap, otherWrap, dispatchInfo, resultOut);
                    
                    // Restore wrappers
                    if (body0IsCompound) {
                        resultOut.setBody0Wrap(savedWrap);
                    } else {
                        resultOut.setBody1Wrap(savedWrap);
                    }
                }
            }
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
     * Check if two AABBs overlap.
     */
    private boolean aabbsOverlap(btVector3 min1, btVector3 max1, 
                                  btVector3 min2, btVector3 max2) {
        return min1.x() <= max2.x() && max1.x() >= min2.x() &&
               min1.y() <= max2.y() && max1.y() >= min2.y() &&
               min1.z() <= max2.z() && max1.z() >= min2.z();
    }
}
