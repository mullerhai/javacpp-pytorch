/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btBoxBoxCollisionAlgorithm}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Pure-Java port of Bullet3's {@code btBoxBoxCollisionAlgorithm}.
 * 
 * Handles collision detection between two box shapes using the
 * Separating Axis Theorem (SAT).
 */
public class btBoxBoxCollisionAlgorithm extends btCollisionAlgorithm {
    
    private boolean m_ownManifold = false;
    private btPersistentManifold m_manifoldPtr = null;
    
    /**
     * Create algorithm.
     */
    public btBoxBoxCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci) {
        super(ci);
    }
    
    /**
     * Create algorithm with bodies.
     */
    public btBoxBoxCollisionAlgorithm(btCollisionAlgorithmConstructionInfo ci,
                                       btCollisionObjectWrapper body0Wrap,
                                       btCollisionObjectWrapper body1Wrap) {
        super(ci);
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
        
        // Get box shapes
        btBoxShape box0 = (btBoxShape) body0Wrap.getCollisionShape();
        btBoxShape box1 = (btBoxShape) body1Wrap.getCollisionShape();
        
        // Get transforms
        btTransform trans0 = body0Wrap.getWorldTransform();
        btTransform trans1 = body1Wrap.getWorldTransform();
        
        resultOut.setPersistentManifold(m_manifoldPtr);
        
        // Perform SAT collision detection
        btBoxBoxCollisionDetector detector = new btBoxBoxCollisionDetector();
        detector.getClosestPoints(box0, box1, trans0, trans1, resultOut);
        
        // Refresh contact points if we own the manifold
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
     * Set the manifold for this algorithm.
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
        m_ownManifold = (manifold != null);
    }
    
    /**
     * Get the manifold.
     */
    public btPersistentManifold getManifold() {
        return m_manifoldPtr;
    }
    
    /**
     * Inner class implementing SAT-based box-box collision detection.
     */
    private static class btBoxBoxCollisionDetector {
        
        // Box vertices indices
        private static final int NUM_CASES = 15; // 3 axes from box0 + 3 from box1 + 9 combinations
        
        /**
         * Find closest points between two boxes.
         */
        public void getClosestPoints(
                btBoxShape box0,
                btBoxShape box1,
                btTransform trans0,
                btTransform trans1,
                btManifoldResult resultOut) {
            
            // Get half extents with margin
            btVector3 boxHalfExtents0 = box0.getHalfExtentsWithMargin();
            btVector3 boxHalfExtents1 = box1.getHalfExtentsWithMargin();
            
            // Get rotations
            btMatrix3x3 mat0 = trans0.getBasis();
            btMatrix3x3 mat1 = trans1.getBasis();
            
            // Vector from center0 to center1 in world space
            btVector3 toCenter = trans1.m_origin.op_sub(trans0.m_origin);
            
            // Transform to box0's local space
            btVector3 toCenter0 = mat0.transpose().transform(toCenter);
            
            // Transform to box1's local space  
            btVector3 toCenter1 = mat1.transpose().transform(toCenter);
            
            // Rotation from box0 to box1
            btMatrix3x3 mat0T = mat0.transpose();
            btMatrix3x3 r = new btMatrix3x3();
            r.setValue(mat0T);
            r.mul(mat1);
            
            // Absolute rotation matrix
            double[][] absR = new double[3][3];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    absR[i][j] = Math.abs(r.getElement(i, j));
                }
            }
            
            // Box half extents
            double[] a = {boxHalfExtents0.x(), boxHalfExtents0.y(), boxHalfExtents0.z()};
            double[] b = {boxHalfExtents1.x(), boxHalfExtents1.y(), boxHalfExtents1.z()};
            
            // Relative position in box0's local space
            double[] pos0 = {toCenter0.x(), toCenter0.y(), toCenter0.z()};
            
            // Find penetration using SAT
            double[] extent = {0, 0, 0};
            double[] dir = {0, 0, 0};
            double penetration = findPenetration(a, b, pos0, r, absR, extent, dir);
            
            if (penetration > 0) {
                // Transform normal back to world space
                btVector3 normalWorld = mat0.transform(new btVector3(dir[0], dir[1], dir[2]));
                
                // Calculate contact point
                btVector3 contactPoint = calculateContactPoint(box0, box1, trans0, trans1, extent, normalWorld);
                
                // Report contact
                resultOut.addContactPoint(normalWorld, contactPoint, -penetration);
            }
        }
        
        /**
         * Find penetration depth and normal using Separating Axis Theorem.
         * 
         * @return penetration depth (negative means no collision)
         */
        private double findPenetration(
                double[] a, double[] b,
                double[] pos,
                btMatrix3x3 r,
                double[][] absR,
                double[] extent,
                double[] normal) {
            
            double penetration = Double.MAX_VALUE;
            double separation = 0;
            
            // Check box0's axes
            for (int i = 0; i < 3; i++) {
                separation = Math.abs(pos[i]) - a[i] - 
                    (b[0] * absR[i][0] + b[1] * absR[i][1] + b[2] * absR[i][2]);
                
                if (separation > 0) {
                    return separation; // Separating axis found
                }
                
                if (separation > -penetration) {
                    penetration = -separation;
                    normal[0] = normal[1] = normal[2] = 0;
                    normal[i] = (pos[i] > 0) ? 1 : -1;
                    extent[0] = extent[1] = extent[2] = 0;
                    extent[i] = 1;
                }
            }
            
            // Check box1's axes
            for (int j = 0; j < 3; j++) {
                separation = Math.abs(r.getElement(0, j) * pos[0] + 
                                    r.getElement(1, j) * pos[1] + 
                                    r.getElement(2, j) * pos[2]) -
                    (b[j]) - (a[0] * absR[0][j] + a[1] * absR[1][j] + a[2] * absR[2][j]);
                
                if (separation > 0) {
                    return separation;
                }
                
                if (separation > -penetration) {
                    penetration = -separation;
                    normal[0] = normal[1] = normal[2] = 0;
                    normal[j] = (r.getElement(0, j) * pos[0] + r.getElement(1, j) * pos[1] + r.getElement(2, j) * pos[2] > 0) ? 1 : -1;
                    extent[0] = extent[1] = extent[2] = 0;
                    extent[3 + j] = 1;
                }
            }
            
            // Check cross axes (9 combinations)
            double ra, rb;
            
            // Cross products of box0 axes with box1 axes
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    ra = a[i];
                    rb = b[0] * absR[(i + 1) % 3][j] + b[1] * absR[(i + 2) % 3][j] + b[2] * absR[i][j];
                    
                    separation = Math.abs(pos[(i + 1) % 3] * r.getElement(2, j) - pos[(i + 2) % 3] * r.getElement(1, j)) - ra - rb;
                    
                    if (separation > 0) {
                        return separation;
                    }
                    
                    if (separation > -penetration) {
                        penetration = -separation;
                        normal[0] = normal[1] = normal[2] = 0;
                        // Cross product of axes
                        int i1 = (i + 1) % 3;
                        int i2 = (i + 2) % 3;
                        normal[i1] = (pos[i1] * r.getElement(2, j) - pos[i2] * r.getElement(1, j)) > 0 ? 1 : -1;
                        normal[i2] = -(pos[i1] * r.getElement(2, j) - pos[i2] * r.getElement(1, j)) > 0 ? 1 : -1;
                        normal[i] = 0;
                        extent[0] = extent[1] = extent[2] = 0;
                        extent[6 + i * 3 + j] = 1;
                    }
                }
            }
            
            return -penetration;
        }
        
        /**
         * Calculate contact point between two boxes.
         */
        private btVector3 calculateContactPoint(
                btBoxShape box0,
                btBoxShape box1,
                btTransform trans0,
                btTransform trans1,
                double[] extent,
                btVector3 normalWorld) {
            
            // Get box centers
            btVector3 center0 = trans0.m_origin;
            btVector3 center1 = trans1.m_origin;
            
            // Contact point is on the surface of one of the boxes
            // Shift from center by half extent in direction of normal
            btVector3 halfExtents0 = box0.getHalfExtentsWithoutMargin();
            btVector3 halfExtents1 = box1.getHalfExtentsWithoutMargin();
            
            // Calculate offset based on which box the contact is on
            btVector3 offset = new btVector3();
            
            // Transform normal to local space of box0
            btVector3 normal0 = trans0.getBasis().transpose().transform(normalWorld);
            
            // Determine which face of box0
            double shift = 0;
            if (Math.abs(normal0.x()) > Math.abs(normal0.y()) && Math.abs(normal0.x()) > Math.abs(normal0.z())) {
                shift = halfExtents0.x() * Math.signum(normal0.x());
                offset.set(shift, 0, 0);
            } else if (Math.abs(normal0.y()) > Math.abs(normal0.z())) {
                shift = halfExtents0.y() * Math.signum(normal0.y());
                offset.set(0, shift, 0);
            } else {
                shift = halfExtents0.z() * Math.signum(normal0.z());
                offset.set(0, 0, shift);
            }
            
            // Transform offset to world space
            btVector3 contactPoint = center0.op_add(trans0.getBasis().transform(offset));
            
            // Project onto the other box's surface
            btVector3 toContact = contactPoint.op_sub(center1);
            btVector3 normal1 = trans1.getBasis().transpose().transform(normalWorld);
            
            double proj = toContact.dot(normalWorld);
            if (proj > 0) {
                // Contact point is outside box1, project onto surface
                if (Math.abs(normal1.x()) > Math.abs(normal1.y()) && Math.abs(normal1.x()) > Math.abs(normal1.z())) {
                    double d = halfExtents1.x() * Math.signum(normal1.x());
                    contactPoint = contactPoint.op_sub(normalWorld.op_mul(proj - d * Math.signum(normalWorld.x())));
                } else if (Math.abs(normal1.y()) > Math.abs(normal1.z())) {
                    double d = halfExtents1.y() * Math.signum(normal1.y());
                    contactPoint = contactPoint.op_sub(normalWorld.op_mul(proj - d * Math.signum(normalWorld.y())));
                } else {
                    double d = halfExtents1.z() * Math.signum(normal1.z());
                    contactPoint = contactPoint.op_sub(normalWorld.op_mul(proj - d * Math.signum(normalWorld.z())));
                }
            }
            
            return contactPoint;
        }
    }
}
