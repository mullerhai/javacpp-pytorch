/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSphereBoxCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionDispatcher;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btSphereBoxCollisionAlgorithm}.
 * 
 * Handles collision detection between a sphere and a box.
 */
public class btSphereBoxCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_ownManifold = false;
    private boolean m_isSwapped = false;
    private btPersistentManifold m_manifoldPtr = null;
    
    /**
     * Create algorithm.
     */
    public btSphereBoxCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with swap flag.
     */
    public btSphereBoxCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
                                         btCollisionObjectWrapper body0Wrap,
                                         btCollisionObjectWrapper body1Wrap,
                                         boolean isSwapped) {
        super(ci);
        m_isSwapped = isSwapped;
        
        // Determine which body is sphere and which is box
        btCollisionObjectWrapper sphereWrap = m_isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper boxWrap = m_isSwapped ? body0Wrap : body1Wrap;
        
        // Check if collision is needed
        if (m_dispatcher != null && m_dispatcher instanceof btCollisionDispatcher) {
            btCollisionDispatcher dispatcher = (btCollisionDispatcher) m_dispatcher;
            if (dispatcher.needsCollision(
                    sphereWrap.getCollisionObject(),
                    boxWrap.getCollisionObject())) {
                // Collision is needed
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
        
        // Determine sphere and box based on swap
        btCollisionObjectWrapper sphereWrap = m_isSwapped ? body1Wrap : body0Wrap;
        btCollisionObjectWrapper boxWrap = m_isSwapped ? body0Wrap : body1Wrap;
        
        resultOut.setPersistentManifold(m_manifoldPtr);
        
        // Get shapes
        btSphereShape sphere = (btSphereShape) sphereWrap.getCollisionShape();
        btBoxShape box = (btBoxShape) boxWrap.getCollisionShape();
        
        // Get sphere center in world space
        btVector3 sphereCenter = sphereWrap.getWorldTransform().m_origin;
        double radius = sphere.getRadius();
        
        // Get box transform
        btTransform boxTransform = boxWrap.getWorldTransform();
        
        // Calculate closest point on box to sphere center
        btVector3 pOnBox = new btVector3();
        btVector3 normal = new btVector3();
        double penetrationDepth = 0;
        
        if (getSphereDistance(boxWrap, pOnBox, normal, penetrationDepth, sphereCenter, radius)) {
            // Report contact
            resultOut.addContactPoint(normal, pOnBox, penetrationDepth);
        }
        
        // Refresh contact points
        if (m_ownManifold && m_manifoldPtr.getNumContacts() > 0) {
            resultOut.refreshContactPoints();
        }
    }
    
    @Override
    public double calculateTimeOfImpact(
            btCollisionObject body0,
            btCollisionObject body1,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut) {
        // Not yet implemented
        return 1.0;
    }
    
    /**
     * Calculate distance from sphere to box and find contact information.
     * 
     * @param boxObjWrap Box collision object wrapper
     * @param pointOnBox Output: closest point on box surface
     * @param normal Output: contact normal (from box to sphere)
     * @param penetrationDepth Output: penetration depth
     * @param sphereCenter Sphere center position
     * @param fRadius Sphere radius
     * @return true if collision detected
     */
    private boolean getSphereDistance(
            btCollisionObjectWrapper boxObjWrap,
            btVector3 pointOnBox,
            btVector3 normal,
            double penetrationDepth,
            btVector3 sphereCenter,
            double fRadius) {
        
        btBoxShape boxShape = (btBoxShape) boxObjWrap.getCollisionShape();
        btVector3 boxHalfExtent = boxShape.getHalfExtentsWithoutMargin();
        double boxMargin = boxShape.getMargin();
        
        // Transform sphere center to box's local space
        btTransform boxTransform = boxObjWrap.getWorldTransform();
        btVector3 sphereRelPos = boxTransform.invXform(sphereCenter);
        
        // Determine closest point on box to sphere center
        btVector3 closestPoint = new btVector3(
            clamp(sphereRelPos.x(), -boxHalfExtent.x(), boxHalfExtent.x()),
            clamp(sphereRelPos.y(), -boxHalfExtent.y(), boxHalfExtent.y()),
            clamp(sphereRelPos.z(), -boxHalfExtent.z(), boxHalfExtent.z())
        );
        
        // Calculate distance vector from closest point to sphere center
        btVector3 diff = sphereRelPos.op_sub(closestPoint);
        double dist2 = diff.dot(diff);
        
        // Combined distance for collision detection (sphere radius + box margin)
        double intersectionDist = fRadius + boxMargin;
        double contactDist = intersectionDist + 0.01; // Small threshold
        
        // If sphere is too far from box, no collision
        if (dist2 > contactDist * contactDist) {
            return false;
        }
        
        double distance;
        
        // Special case: sphere center is inside box
        if (dist2 < 1e-6) {
            // Find penetration depth and closest face
            distance = -getSpherePenetration(boxHalfExtent, sphereRelPos, closestPoint, normal);
        } else {
            // Normal case: compute penetration details
            distance = Math.sqrt(dist2);
            if (distance > 1e-6) {
                normal.set(diff.x() / distance, diff.y() / distance, diff.z() / distance);
            } else {
                normal.set(1, 0, 0);
            }
        }
        
        // Point on box surface (in local space)
        btVector3 localPointOnBox = closestPoint.op_add(normal.op_mul(boxMargin));
        
        // Transform point and normal to world space
        pointOnBox.set(boxTransform.transform(localPointOnBox));
        btVector3 worldNormal = boxTransform.getBasis().transform(normal);
        normal.set(worldNormal);
        
        // Penetration depth
        penetrationDepth = distance - intersectionDist;
        
        return true;
    }
    
    /**
     * Get penetration depth when sphere center is inside box.
     */
    private double getSpherePenetration(
            btVector3 boxHalfExtent,
            btVector3 sphereRelPos,
            btVector3 closestPoint,
            btVector3 normal) {
        
        // Check each face and find the closest
        double minDist = Double.MAX_VALUE;
        
        // Face X+
        double faceDist = boxHalfExtent.x() - sphereRelPos.x();
        if (faceDist < minDist) {
            minDist = faceDist;
            closestPoint.set(boxHalfExtent.x(), clamp(sphereRelPos.y(), -boxHalfExtent.y(), boxHalfExtent.y()), 
                           clamp(sphereRelPos.z(), -boxHalfExtent.z(), boxHalfExtent.z()));
            normal.set(1, 0, 0);
        }
        
        // Face X-
        faceDist = boxHalfExtent.x() + sphereRelPos.x();
        if (faceDist < minDist) {
            minDist = faceDist;
            closestPoint.set(-boxHalfExtent.x(), clamp(sphereRelPos.y(), -boxHalfExtent.y(), boxHalfExtent.y()), 
                           clamp(sphereRelPos.z(), -boxHalfExtent.z(), boxHalfExtent.z()));
            normal.set(-1, 0, 0);
        }
        
        // Face Y+
        faceDist = boxHalfExtent.y() - sphereRelPos.y();
        if (faceDist < minDist) {
            minDist = faceDist;
            closestPoint.set(clamp(sphereRelPos.x(), -boxHalfExtent.x(), boxHalfExtent.x()), 
                           boxHalfExtent.y(), clamp(sphereRelPos.z(), -boxHalfExtent.z(), boxHalfExtent.z()));
            normal.set(0, 1, 0);
        }
        
        // Face Y-
        faceDist = boxHalfExtent.y() + sphereRelPos.y();
        if (faceDist < minDist) {
            minDist = faceDist;
            closestPoint.set(clamp(sphereRelPos.x(), -boxHalfExtent.x(), boxHalfExtent.x()), 
                           -boxHalfExtent.y(), clamp(sphereRelPos.z(), -boxHalfExtent.z(), boxHalfExtent.z()));
            normal.set(0, -1, 0);
        }
        
        // Face Z+
        faceDist = boxHalfExtent.z() - sphereRelPos.z();
        if (faceDist < minDist) {
            minDist = faceDist;
            closestPoint.set(clamp(sphereRelPos.x(), -boxHalfExtent.x(), boxHalfExtent.x()), 
                           clamp(sphereRelPos.y(), -boxHalfExtent.y(), boxHalfExtent.y()), boxHalfExtent.z());
            normal.set(0, 0, 1);
        }
        
        // Face Z-
        faceDist = boxHalfExtent.z() + sphereRelPos.z();
        if (faceDist < minDist) {
            minDist = faceDist;
            closestPoint.set(clamp(sphereRelPos.x(), -boxHalfExtent.x(), boxHalfExtent.x()), 
                           clamp(sphereRelPos.y(), -boxHalfExtent.y(), boxHalfExtent.y()), -boxHalfExtent.z());
            normal.set(0, 0, -1);
        }
        
        return minDist;
    }
    
    /**
     * Clamp value between min and max.
     */
    private static double clamp(double value, double minVal, double maxVal) {
        return Math.max(minVal, Math.min(maxVal, value));
    }
    
    /**
     * Set the manifold for this algorithm.
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
        m_ownManifold = (manifold != null);
    }
    
    /**
     * Get whether this algorithm owns its manifold.
     */
    public boolean isSwapped() {
        return m_isSwapped;
    }
}
