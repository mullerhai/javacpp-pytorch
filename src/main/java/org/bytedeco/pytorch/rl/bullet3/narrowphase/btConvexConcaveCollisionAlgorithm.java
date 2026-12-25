/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btConvexConcaveCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btAabbUtil2;
import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btConcaveShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btTriangleCallback;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionDispatcher;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.collision.shapes.btTriangleShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btConvexConcaveCollisionAlgorithm}.
 * 
 * Handles collision detection between convex shapes and concave triangle meshes.
 */
public class btConvexConcaveCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_isSwapped = false;
    private btConvexTriangleCallback m_convexTriangleCallback = null;
    
    /**
     * Create algorithm.
     */
    public btConvexConcaveCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with bodies.
     */
    public btConvexConcaveCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
                                              btCollisionObjectWrapper body0Wrap,
                                              btCollisionObjectWrapper body1Wrap,
                                              boolean isSwapped) {
        super(ci);
        m_isSwapped = isSwapped;
        
        btCollisionObjectWrapper convexWrap = isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper triWrap = isSwapped ? body0Wrap : body1Wrap;
        
        // Create the triangle callback
        Object dispatcher = null;
        if (ci.m_dispatcher1 != null) {
            m_convexTriangleCallback = new btConvexTriangleCallback(
                ci.m_dispatcher1, convexWrap, triWrap, isSwapped);
        }
    }
    
    @Override
    public void processCollision(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        
        btCollisionObjectWrapper convexWrap = m_isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper triWrap = m_isSwapped ? body0Wrap : body1Wrap;
        
        btCollisionShape triShape = triWrap.getCollisionShape();
        
        // Check if the triangle mesh is concave
        if (triShape instanceof btConcaveShape) {
            btConcaveShape concaveShape = (btConcaveShape) triShape;
            
            if (convexWrap.getCollisionShape().isConvex()) {
                // Set up the callback
                if (m_convexTriangleCallback != null) {
                    double collisionMarginTriangle = concaveShape.getMargin();
                    m_convexTriangleCallback.setTimeStepAndCounters(
                        collisionMarginTriangle, dispatchInfo, convexWrap, triWrap, resultOut);
                    
                    // Process all triangles in the concave shape
                    concaveShape.processAllTriangles(
                        m_convexTriangleCallback,
                        m_convexTriangleCallback.getAabbMin(),
                        m_convexTriangleCallback.getAabbMax());
                    
                    // Refresh contact points
                    resultOut.refreshContactPoints();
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
        // Quick approximation using raycast
        btCollisionObject convexBody = m_isSwapped ? body1 : body0;
        btCollisionObject triBody = m_isSwapped ? body0 : body1;
        
        // Only perform CCD above a certain threshold
        btVector3 from = convexBody.getWorldTransform().m_origin;
        btVector3 to = convexBody.getInterpolationWorldTransform().m_origin;
        double squareMot = from.op_sub(to).length2();
        
        if (squareMot < convexBody.getCcdSquareMotionThreshold()) {
            return 1.0;
        }
        
        // Simplified continuous collision detection
        return 1.0;
    }
    
    /**
     * Clear cached data.
     */
    public void clearCache() {
        if (m_convexTriangleCallback != null) {
            m_convexTriangleCallback.clearCache();
        }
    }
    
    /**
     * Get all contact manifolds.
     */
    public void getAllContactManifolds(btManifoldArray manifoldArray) {
        if (m_convexTriangleCallback != null && m_convexTriangleCallback.m_manifoldPtr != null) {
            manifoldArray.add(m_convexTriangleCallback.m_manifoldPtr);
        }
    }
    
    /**
     * Inner class for processing convex-triangle collisions.
     */
    public static class btConvexTriangleCallback implements btTriangleCallback {
        
        public Object m_dispatcher = null;
        public btCollisionObjectWrapper m_convexBodyWrap = null;
        public btCollisionObjectWrapper m_triBodyWrap = null;
        public btCollisionDispatcherInfo m_dispatchInfoPtr = null;
        public btManifoldResult m_resultOut = null;
        public double m_collisionMarginTriangle = 0.04;
        
        public btPersistentManifold m_manifoldPtr = null;
        public btVector3 m_aabbMin = new btVector3();
        public btVector3 m_aabbMax = new btVector3();
        
        public btConvexTriangleCallback(Object dispatcher,
                                        btCollisionObjectWrapper convexWrap,
                                        btCollisionObjectWrapper triWrap,
                                        boolean isSwapped) {
            m_dispatcher = dispatcher;
            m_convexBodyWrap = isSwapped ? triWrap : convexWrap;
            m_triBodyWrap = isSwapped ? convexWrap : triWrap;
            
            // Get manifold from dispatcher
            if (dispatcher instanceof btCollisionDispatcher) {
                btCollisionDispatcher disp =
                    (btCollisionDispatcher) dispatcher;
                m_manifoldPtr = disp.getNewManifold(
                    m_convexBodyWrap.getCollisionObject(),
                    m_triBodyWrap.getCollisionObject());
            }
        }
        
        /**
         * Set time step and initialize counters.
         */
        public void setTimeStepAndCounters(double collisionMarginTriangle,
                                           btCollisionDispatcherInfo dispatchInfo,
                                           btCollisionObjectWrapper convexWrap,
                                           btCollisionObjectWrapper triWrap,
                                           btManifoldResult resultOut) {
            m_convexBodyWrap = convexWrap;
            m_triBodyWrap = triWrap;
            m_dispatchInfoPtr = dispatchInfo;
            m_collisionMarginTriangle = collisionMarginTriangle;
            m_resultOut = resultOut;
            
            // Recalculate AABBs - transform the convex body origin to triangle space
            btTransform invTri = m_triBodyWrap.getWorldTransform().getInverse();
            btVector3 convexOrigin = m_convexBodyWrap.getWorldTransform().m_origin;
            btVector3 convexInTriangleSpaceOrigin = invTri.transform(convexOrigin);
            btTransform convexInTriangleSpace = new btTransform(m_convexBodyWrap.getWorldTransform());
            convexInTriangleSpace.m_origin.set(convexInTriangleSpaceOrigin);
            btCollisionShape convexShape = m_convexBodyWrap.getCollisionShape();
            convexShape.getAabb(convexInTriangleSpace, m_aabbMin, m_aabbMax);
            
            double extraMargin = m_collisionMarginTriangle + resultOut.m_closestPointDistanceThreshold;
            
            // Expand AABB by margin
            m_aabbMin.set(
                m_aabbMin.x() - extraMargin,
                m_aabbMin.y() - extraMargin,
                m_aabbMin.z() - extraMargin
            );
            m_aabbMax.set(
                m_aabbMax.x() + extraMargin,
                m_aabbMax.y() + extraMargin,
                m_aabbMax.z() + extraMargin
            );
        }
        
        @Override
        public void processTriangle(btVector3[] triangle, int partId, int triangleIndex) {
            // Test triangle against AABB first
            if (!btAabbUtil2.testTriangleAgainstAabb2(triangle, m_aabbMin, m_aabbMax)) {
                return;
            }
            
            if (m_convexBodyWrap == null || m_triBodyWrap == null) {
                return;
            }
            
            btCollisionShape convexShape = m_convexBodyWrap.getCollisionShape();
            if (convexShape == null || !convexShape.isConvex()) {
                return;
            }
            
            // Create temporary triangle shape
            btTriangleShape triShape = new btTriangleShape(triangle[0], triangle[1], triangle[2]);
            triShape.setMargin(m_collisionMarginTriangle);
            
            // Create wrapper for triangle
            btCollisionObjectWrapper triObWrap = new btCollisionObjectWrapper(
                m_triBodyWrap, triShape, m_triBodyWrap.getCollisionObject(),
                m_triBodyWrap.getWorldTransform(), partId, triangleIndex);
            
            // Find collision algorithm
            if (m_dispatcher != null && m_dispatcher instanceof btCollisionDispatcher) {
                btCollisionDispatcher disp =
                    (btCollisionDispatcher) m_dispatcher;
                
                btCollisionAlgorithmConstructionInfo ci = new btCollisionAlgorithmConstructionInfo();
                ci.m_dispatcher1 = m_dispatcher;
                
                // Save original body wrappers
                btCollisionObjectWrapper savedWrap = null;
                boolean body0IsTri = false;
                
                if (m_resultOut.getBody0Internal() == m_triBodyWrap.getCollisionObject()) {
                    savedWrap = m_resultOut.getBody0Wrap();
                    m_resultOut.setBody0Wrap(triObWrap);
                    body0IsTri = true;
                } else {
                    savedWrap = m_resultOut.getBody1Wrap();
                    m_resultOut.setBody1Wrap(triObWrap);
                }
                
                // Set shape identifiers
                if (body0IsTri) {
                    m_resultOut.setShapeIdentifiersA(partId, triangleIndex);
                } else {
                    m_resultOut.setShapeIdentifiersB(partId, triangleIndex);
                }
                
                // Find and process collision algorithm
                btCollisionAlgorithm algo = disp.findAlgorithm(m_convexBodyWrap, triObWrap, m_manifoldPtr, 0);
                if (algo != null) {
                    algo.processCollision(m_convexBodyWrap, triObWrap, m_dispatchInfoPtr, m_resultOut);
                }
                
                // Restore original wrappers
                if (body0IsTri) {
                    m_resultOut.setBody0Wrap(savedWrap);
                } else {
                    m_resultOut.setBody1Wrap(savedWrap);
                }
            }
        }
        
        /**
         * Clear cached data.
         */
        public void clearCache() {
            if (m_manifoldPtr != null && m_dispatcher != null) {
                if (m_dispatcher instanceof btCollisionDispatcher) {
                    btCollisionDispatcher disp =
                        (btCollisionDispatcher) m_dispatcher;
                    disp.clearManifold(m_manifoldPtr);
                }
            }
        }
        
        /**
         * Clear all wrapper data.
         */
        public void clearWrapperData() {
            // Clear any temporary wrapper data
        }
        
        /**
         * Get AABB minimum.
         */
        public btVector3 getAabbMin() {
            return m_aabbMin;
        }
        
        /**
         * Get AABB maximum.
         */
        public btVector3 getAabbMax() {
            return m_aabbMax;
        }
    }
}
