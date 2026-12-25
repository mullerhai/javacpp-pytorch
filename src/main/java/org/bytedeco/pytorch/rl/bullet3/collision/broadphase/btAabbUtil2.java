/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.bytedeco.pytorch.rl.bullet3.collision.broadphase;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;

/**
 * AABB (Axis-Aligned Bounding Box) utility functions for collision detection.
 *
 * <p>This class provides comprehensive AABB utilities used throughout the
 * collision detection pipeline. It contains pure-Java implementations of
 * functions from Bullet3's btAabbUtil2 module, extended with additional
 * collision-specific functionality.</p>
 *
 * <p>These utilities handle common AABB operations including:</p>
 * <ul>
 *   <li>Intersection tests between AABBs and various primitives</li>
 *   <li>AABB transformation and expansion</li>
 *   <li>Ray-AABB intersection tests</li>
 *   <li>Separating Axis Theorem (SAT) tests</li>
 *   <li>Volume and surface area calculations</li>
 * </ul>
 *
 * <p>Reference: bullet3-master/src/BulletCollision/BroadphaseCollision/
 * and bullet3-master/src/BulletCollision/CollisionShapes/btConvexShape.h</p>
 *
 * @see btBroadphaseProxy
 * @see btVector3
 */
public final class btAabbUtil2 {

    /**
     * Small margin added to AABBs to prevent edge cases.
     */
    public static final double MARGIN = 0.04;

    /**
     * Epsilon value for floating-point comparisons.
     */
    public static final double EPSILON = 1e-6;

    /**
     * Prohibited constructor.
     */
    private btAabbUtil2() {
        throw new UnsupportedOperationException("Utility class cannot be instantiated");
    }

    // ========== AABB Transformation ==========

    /**
     * Applies a transformation to an AABB and stores the result.
     *
     * <p>Transforms an axis-aligned bounding box by a transformation matrix.
     * The resulting AABB is axis-aligned in world space and contains the
     * transformed box.</p>
     *
     * @param tx the transformation to apply
     * @param aabbMin the input minimum corner (modified in place)
     * @param aabbMax the input maximum corner (modified in place)
     * @return the transformed AABB (same objects as aabbMin/aabbMax)
     */
    public static btVector3[] transformAabb(btTransform tx, 
                                             btVector3 aabbMin, 
                                             btVector3 aabbMax) {
        transformAabb(tx, aabbMin, aabbMax, aabbMin, aabbMax);
        return new btVector3[] {aabbMin, aabbMax};
    }

    /**
     * Applies a transformation to an AABB, storing the result separately.
     *
     * <p>Transforms an axis-aligned bounding box by a transformation matrix
     * and stores the result in the provided output vectors.</p>
     *
     * @param tx the transformation to apply
     * @param aabbMinIn the input minimum corner
     * @param aabbMaxIn the input maximum corner
     * @param aabbMinOut the output minimum corner
     * @param aabbMaxOut the output maximum corner
     */
    public static void transformAabb(btTransform tx,
                                      btVector3 aabbMinIn,
                                      btVector3 aabbMaxIn,
                                      btVector3 aabbMinOut,
                                      btVector3 aabbMaxOut) {
        // Get the center of the AABB
        double centerX = (aabbMinIn.x() + aabbMaxIn.x()) * 0.5;
        double centerY = (aabbMinIn.y() + aabbMaxIn.y()) * 0.5;
        double centerZ = (aabbMinIn.z() + aabbMaxIn.z()) * 0.5;

        // Get the extent (half-size) of the AABB
        double extentX = (aabbMaxIn.x() - aabbMinIn.x()) * 0.5;
        double extentY = (aabbMaxIn.y() - aabbMinIn.y()) * 0.5;
        double extentZ = (aabbMaxIn.z() - aabbMinIn.z()) * 0.5;

        // Get the basis matrix directly
        btMatrix3x3 basis = tx.m_basis;
        btVector3 origin = tx.m_origin;

        // Transform the center
        double newCenterX = basis.m_el[0].x() * centerX + basis.m_el[1].x() * centerY + basis.m_el[2].x() * centerZ + origin.x();
        double newCenterY = basis.m_el[0].y() * centerX + basis.m_el[1].y() * centerY + basis.m_el[2].y() * centerZ + origin.y();
        double newCenterZ = basis.m_el[0].z() * centerX + basis.m_el[1].z() * centerY + basis.m_el[2].z() * centerZ + origin.z();

        // Calculate the new extent using the absolute values of the basis vectors
        double newExtentX = Math.abs(basis.m_el[0].x()) * extentX + Math.abs(basis.m_el[1].x()) * extentY + Math.abs(basis.m_el[2].x()) * extentZ;
        double newExtentY = Math.abs(basis.m_el[0].y()) * extentX + Math.abs(basis.m_el[1].y()) * extentY + Math.abs(basis.m_el[2].y()) * extentZ;
        double newExtentZ = Math.abs(basis.m_el[0].z()) * extentX + Math.abs(basis.m_el[1].z()) * extentY + Math.abs(basis.m_el[2].z()) * extentZ;

        // Compute the new AABB
        aabbMinOut.setValue(newCenterX - newExtentX, newCenterY - newExtentY, newCenterZ - newExtentZ);
        aabbMaxOut.setValue(newCenterX + newExtentX, newCenterY + newExtentY, newCenterZ + newExtentZ);
    }

    /**
     * Applies an inverse transformation to an AABB.
     *
     * <p>Transforms an AABB by the inverse of the given transformation.
     * This is useful for transforming world-space queries into local space.</p>
     *
     * @param tx the transformation whose inverse to apply
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @param aabbMinOut the output minimum corner
     * @param aabbMaxOut the output maximum corner
     */
    public static void inverseTransformAabb(btTransform tx,
                                             btVector3 aabbMin,
                                             btVector3 aabbMax,
                                             btVector3 aabbMinOut,
                                             btVector3 aabbMaxOut) {
        // Get the center and extent
        double centerX = (aabbMin.x() + aabbMax.x()) * 0.5;
        double centerY = (aabbMin.y() + aabbMax.y()) * 0.5;
        double centerZ = (aabbMin.z() + aabbMax.z()) * 0.5;

        double extentX = (aabbMax.x() - aabbMin.x()) * 0.5;
        double extentY = (aabbMax.y() - aabbMin.y()) * 0.5;
        double extentZ = (aabbMax.z() - aabbMin.z()) * 0.5;

        // Transform center by inverse
        btTransform invTx = tx.getInverse();
        btMatrix3x3 invBasis = invTx.m_basis;
        btVector3 invOrigin = invTx.m_origin;

        double newCenterX = invBasis.m_el[0].x() * centerX + invBasis.m_el[1].x() * centerY + invBasis.m_el[2].x() * centerZ + invOrigin.x();
        double newCenterY = invBasis.m_el[0].y() * centerX + invBasis.m_el[1].y() * centerY + invBasis.m_el[2].y() * centerZ + invOrigin.y();
        double newCenterZ = invBasis.m_el[0].z() * centerX + invBasis.m_el[1].z() * centerY + invBasis.m_el[2].z() * centerZ + invOrigin.z();

        // Calculate the new extent using absolute basis values
        double newExtentX = Math.abs(invBasis.m_el[0].x()) * extentX + Math.abs(invBasis.m_el[0].y()) * extentY + Math.abs(invBasis.m_el[0].z()) * extentZ;
        double newExtentY = Math.abs(invBasis.m_el[1].x()) * extentX + Math.abs(invBasis.m_el[1].y()) * extentY + Math.abs(invBasis.m_el[1].z()) * extentZ;
        double newExtentZ = Math.abs(invBasis.m_el[2].x()) * extentX + Math.abs(invBasis.m_el[2].y()) * extentY + Math.abs(invBasis.m_el[2].z()) * extentZ;

        aabbMinOut.setValue(newCenterX - newExtentX, newCenterY - newExtentY, newCenterZ - newExtentZ);
        aabbMaxOut.setValue(newCenterX + newExtentX, newCenterY + newExtentY, newCenterZ + newExtentZ);
    }

    // ========== AABB Intersection Tests ==========

    /**
     * Tests if two AABBs overlap.
     *
     * @param aabbMin1 the first AABB minimum corner
     * @param aabbMax1 the first AABB maximum corner
     * @param aabbMin2 the second AABB minimum corner
     * @param aabbMax2 the second AABB maximum corner
     * @return true if the AABBs overlap
     */
    public static boolean aabbOverlap(btVector3 aabbMin1, btVector3 aabbMax1,
                                       btVector3 aabbMin2, btVector3 aabbMax2) {
        return aabbMin1.x() <= aabbMax2.x() && aabbMax1.x() >= aabbMin2.x() &&
               aabbMin1.y() <= aabbMax2.y() && aabbMax1.y() >= aabbMin2.y() &&
               aabbMin1.z() <= aabbMax2.z() && aabbMax1.z() >= aabbMin2.z();
    }

    /**
     * Tests if two AABBs overlap (proxy version).
     *
     * @param p1 the first proxy
     * @param p2 the second proxy
     * @return true if the AABBs overlap
     */
    public static boolean aabbOverlap(btBroadphaseProxy p1, btBroadphaseProxy p2) {
        return aabbOverlap(p1.m_aabbMin, p1.m_aabbMax, p2.m_aabbMin, p2.m_aabbMax);
    }

    /**
     * Tests if the first AABB fully contains the second AABB.
     *
     * @param aabbMin1 the container AABB minimum corner
     * @param aabbMax1 the container AABB maximum corner
     * @param aabbMin2 the contained AABB minimum corner
     * @param aabbMax2 the contained AABB maximum corner
     * @return true if the first AABB contains the second
     */
    public static boolean aabbContains(btVector3 aabbMin1, btVector3 aabbMax1,
                                       btVector3 aabbMin2, btVector3 aabbMax2) {
        return aabbMin1.x() <= aabbMin2.x() && aabbMax1.x() >= aabbMax2.x() &&
               aabbMin1.y() <= aabbMin2.y() && aabbMax1.y() >= aabbMax2.y() &&
               aabbMin1.z() <= aabbMin2.z() && aabbMax1.z() >= aabbMax2.z();
    }

    /**
     * Tests if the AABB contains a point.
     *
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @param point the point to test
     * @return true if the AABB contains the point
     */
    public static boolean aabbContains(btVector3 aabbMin, btVector3 aabbMax, btVector3 point) {
        return point.x() >= aabbMin.x() && point.x() <= aabbMax.x() &&
               point.y() >= aabbMin.y() && point.y() <= aabbMax.y() &&
               point.z() >= aabbMin.z() && point.z() <= aabbMax.z();
    }

    // ========== Ray-AABB Intersection ==========

    /**
     * Tests if a ray intersects an AABB.
     *
     * <p>Uses the slab method for ray-AABB intersection testing.</p>
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @return true if the ray intersects the AABB
     */
    public static boolean rayAabb(btVector3 rayFrom, btVector3 rayTo,
                                   btVector3 aabbMin, btVector3 aabbMax) {
        double tmin = 0.0;
        double tmax = Double.MAX_VALUE;

        for (int i = 0; i < 3; i++) {
            if (Math.abs(rayTo.get(i) - rayFrom.get(i)) < EPSILON) {
                if (rayFrom.get(i) < aabbMin.get(i) || rayFrom.get(i) > aabbMax.get(i)) {
                    return false;
                }
            } else {
                double invD = 1.0 / (rayTo.get(i) - rayFrom.get(i));
                double t1 = (aabbMin.get(i) - rayFrom.get(i)) * invD;
                double t2 = (aabbMax.get(i) - rayFrom.get(i)) * invD;

                if (t1 > t2) {
                    double temp = t1;
                    t1 = t2;
                    t2 = temp;
                }

                tmin = Math.max(tmin, t1);
                tmax = Math.min(tmax, t2);

                if (tmin > tmax) {
                    return false;
                }
            }
        }

        return true;
    }

    /**
     * Tests if a ray intersects an AABB and returns the hit fraction.
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @param hitFraction the hit fraction output (may be null)
     * @return true if the ray intersects the AABB
     */
    public static boolean rayAabb(btVector3 rayFrom, btVector3 rayTo,
                                   btVector3 aabbMin, btVector3 aabbMax,
                                   double[] hitFraction) {
        double tmin = 0.0;
        double tmax = Double.MAX_VALUE;

        for (int i = 0; i < 3; i++) {
            if (Math.abs(rayTo.get(i) - rayFrom.get(i)) < EPSILON) {
                if (rayFrom.get(i) < aabbMin.get(i) || rayFrom.get(i) > aabbMax.get(i)) {
                    return false;
                }
            } else {
                double invD = 1.0 / (rayTo.get(i) - rayFrom.get(i));
                double t1 = (aabbMin.get(i) - rayFrom.get(i)) * invD;
                double t2 = (aabbMax.get(i) - rayFrom.get(i)) * invD;

                if (t1 > t2) {
                    double temp = t1;
                    t1 = t2;
                    t2 = temp;
                }

                tmin = Math.max(tmin, t1);
                tmax = Math.min(tmax, t2);

                if (tmin > tmax) {
                    return false;
                }
            }
        }

        if (hitFraction != null) {
            hitFraction[0] = tmin;
        }
        return true;
    }

    /**
     * Tests if a ray intersects an AABB and returns detailed hit information.
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @param hitNormal the hit normal output (may be null)
     * @param hitFraction the hit fraction output (may be null)
     * @return true if the ray intersects the AABB
     */
    public static boolean rayAabb(btVector3 rayFrom, btVector3 rayTo,
                                   btVector3 aabbMin, btVector3 aabbMax,
                                   btVector3 hitNormal, double[] hitFraction) {
        double tmin = 0.0;
        double tmax = Double.MAX_VALUE;
        int hitAxis = -1;

        for (int i = 0; i < 3; i++) {
            if (Math.abs(rayTo.get(i) - rayFrom.get(i)) < EPSILON) {
                if (rayFrom.get(i) < aabbMin.get(i) || rayFrom.get(i) > aabbMax.get(i)) {
                    return false;
                }
            } else {
                double invD = 1.0 / (rayTo.get(i) - rayFrom.get(i));
                double t1 = (aabbMin.get(i) - rayFrom.get(i)) * invD;
                double t2 = (aabbMax.get(i) - rayFrom.get(i)) * invD;

                if (t1 > t2) {
                    double temp = t1;
                    t1 = t2;
                    t2 = temp;
                }

                if (t1 > tmin) {
                    hitAxis = i;
                    tmin = t1;
                }
                tmax = Math.min(tmax, t2);

                if (tmin > tmax) {
                    return false;
                }
            }
        }

        if (hitNormal != null && hitAxis >= 0) {
            if (rayTo.get(hitAxis) > rayFrom.get(hitAxis)) {
                hitNormal.setValue(hitAxis == 0 ? -1 : 0, hitAxis == 1 ? -1 : 0, hitAxis == 2 ? -1 : 0);
            } else {
                hitNormal.setValue(hitAxis == 0 ? 1 : 0, hitAxis == 1 ? 1 : 0, hitAxis == 2 ? 1 : 0);
            }
        }

        if (hitFraction != null) {
            hitFraction[0] = tmin;
        }
        return true;
    }

    // ========== Triangle-AABB Intersection ==========

    /**
     * Tests if a triangle intersects an AABB.
     *
     * <p>Uses the Separating Axis Theorem (SAT) for accurate
     * triangle-AABB intersection testing.</p>
     *
     * @param vertices the three vertices of the triangle
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @return true if the triangle intersects the AABB
     */
    public static boolean testTriangleAgainstAabb(btVector3[] vertices,
                                                   btVector3 aabbMin,
                                                   btVector3 aabbMax) {
        // Check if any vertex is inside AABB
        for (int i = 0; i < 3; i++) {
            btVector3 v = vertices[i];
            if (v.x() >= aabbMin.x() && v.x() <= aabbMax.x() &&
                v.y() >= aabbMin.y() && v.y() <= aabbMax.y() &&
                v.z() >= aabbMin.z() && v.z() <= aabbMax.z()) {
                return true;
            }
        }

        // Compute triangle edges
        btVector3 edge0 = btVector3.sub(vertices[1], vertices[0]);
        btVector3 edge1 = btVector3.sub(vertices[2], vertices[1]);
        btVector3 edge2 = btVector3.sub(vertices[0], vertices[2]);

        // Compute triangle normal
        btVector3 normal = btVector3.cross(edge0, edge1);

        // Test 1: Triangle normal (AABB face normals)
        double d = normal.dot(vertices[0]);
        if (!overlapOnAxis(normal, d, aabbMin, aabbMax)) {
            return false;
        }

        // Test 2-4: AABB face normals
        btVector3[] aabbNormals = {
            new btVector3(1, 0, 0),
            new btVector3(0, 1, 0),
            new btVector3(0, 0, 1)
        };

        for (btVector3 aabbNormal : aabbNormals) {
            if (!overlapOnAxis(aabbNormal, 0, aabbMin, aabbMax)) {
                return false;
            }
        }

        // Test 5-10: Cross products of edges with AABB normals
        btVector3[] edges = {edge0, edge1, edge2};
        for (btVector3 edge : edges) {
            for (btVector3 aabbNormal : aabbNormals) {
                btVector3 axis = btVector3.cross(edge, aabbNormal);
                if (axis.length2() > EPSILON * EPSILON) {
                    double d2 = axis.dot(vertices[0]);
                    if (!overlapOnAxis(axis, d2, aabbMin, aabbMax)) {
                        return false;
                    }
                }
            }
        }

        return true;
    }

    /**
     * Helper function to test overlap on a given axis.
     */
    private static boolean overlapOnAxis(btVector3 axis, double d,
                                          btVector3 aabbMin, btVector3 aabbMax) {
        // Project AABB onto axis
        double aabbMinProj = axis.dot(aabbMin);
        double aabbMaxProj = axis.dot(aabbMax);

        if (axis.x() < 0) {
            double temp = aabbMinProj;
            aabbMinProj = aabbMaxProj;
            aabbMaxProj = temp;
        }
        if (axis.y() < 0) {
            double temp = aabbMinProj;
            aabbMinProj = aabbMaxProj;
            aabbMaxProj = temp;
        }
        if (axis.z() < 0) {
            double temp = aabbMinProj;
            aabbMinProj = aabbMaxProj;
            aabbMaxProj = temp;
        }

        return !(aabbMaxProj < d || aabbMinProj > d);
    }

    // ========== AABB Expansion ==========

    /**
     * Expands an AABB by a given margin.
     *
     * @param aabbMin the minimum corner (modified in place)
     * @param aabbMax the maximum corner (modified in place)
     * @param margin the margin to add on each side
     */
    public static void expandAabb(btVector3 aabbMin, btVector3 aabbMax, double margin) {
        aabbMin.add(-margin, -margin, -margin);
        aabbMax.add(margin, margin, margin);
    }

    /**
     * Expands an AABB by a given margin, storing the result.
     *
     * @param aabbMinIn the input minimum corner
     * @param aabbMaxIn the input maximum corner
     * @param margin the margin to add on each side
     * @param aabbMinOut the output minimum corner
     * @param aabbMaxOut the output maximum corner
     */
    public static void expandAabb(btVector3 aabbMinIn, btVector3 aabbMaxIn,
                                  double margin,
                                  btVector3 aabbMinOut, btVector3 aabbMaxOut) {
        aabbMinOut.set(aabbMinIn.x() - margin, aabbMinIn.y() - margin, aabbMinIn.z() - margin);
        aabbMaxOut.set(aabbMaxIn.x() + margin, aabbMaxIn.y() + margin, aabbMaxIn.z() + margin);
    }

    /**
     * Expands an AABB by different margins on each side.
     *
     * @param aabbMin the minimum corner (modified in place)
     * @param aabbMax the maximum corner (modified in place)
     * @param marginMin the margin to subtract from minimum
     * @param marginMax the margin to add to maximum
     */
    public static void expandAabb(btVector3 aabbMin, btVector3 aabbMax,
                                   btVector3 marginMin, btVector3 marginMax) {
        aabbMin.sub(marginMin);
        aabbMax.add(marginMax);
    }

    // ========== AABB Merging ==========

    /**
     * Merges two AABBs, storing the result.
     *
     * @param aabbMin1 the first minimum corner
     * @param aabbMax1 the first maximum corner
     * @param aabbMin2 the second minimum corner
     * @param aabbMax2 the second maximum corner
     * @param aabbMinOut the output minimum corner
     * @param aabbMaxOut the output maximum corner
     */
    public static void mergeAabb(btVector3 aabbMin1, btVector3 aabbMax1,
                                  btVector3 aabbMin2, btVector3 aabbMax2,
                                  btVector3 aabbMinOut, btVector3 aabbMaxOut) {
        aabbMinOut.setValue(
            Math.min(aabbMin1.x(), aabbMin2.x()),
            Math.min(aabbMin1.y(), aabbMin2.y()),
            Math.min(aabbMin1.z(), aabbMin2.z())
        );
        aabbMaxOut.setValue(
            Math.max(aabbMax1.x(), aabbMax2.x()),
            Math.max(aabbMax1.y(), aabbMax2.y()),
            Math.max(aabbMax1.z(), aabbMax2.z())
        );
    }

    // ========== Volume Calculations ==========

    /**
     * Calculates the volume of an AABB.
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @return the volume
     */
    public static double aabbVolume(btVector3 aabbMin, btVector3 aabbMax) {
        double dx = aabbMax.x() - aabbMin.x();
        double dy = aabbMax.y() - aabbMin.y();
        double dz = aabbMax.z() - aabbMin.z();
        return dx * dy * dz;
    }

    /**
     * Calculates the surface area of an AABB.
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @return the surface area
     */
    public static double aabbSurfaceArea(btVector3 aabbMin, btVector3 aabbMax) {
        double dx = aabbMax.x() - aabbMin.x();
        double dy = aabbMax.y() - aabbMin.y();
        double dz = aabbMax.z() - aabbMin.z();
        return 2.0 * (dx * dy + dy * dz + dz * dx);
    }

    /**
     * Calculates the perimeter of an AABB.
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @return the perimeter
     */
    public static double aabbPerimeter(btVector3 aabbMin, btVector3 aabbMax) {
        double dx = aabbMax.x() - aabbMin.x();
        double dy = aabbMax.y() - aabbMin.y();
        double dz = aabbMax.z() - aabbMin.z();
        return 4.0 * (dx + dy + dz);
    }

    // ========== Distance Calculations ==========

    /**
     * Calculates the squared distance from a point to an AABB.
     *
     * @param point the point
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @return the squared distance
     */
    public static double pointDistanceSquared(btVector3 point,
                                               btVector3 aabbMin,
                                               btVector3 aabbMax) {
        double dx = Math.max(aabbMin.x() - point.x(), Math.max(0.0, point.x() - aabbMax.x()));
        double dy = Math.max(aabbMin.y() - point.y(), Math.max(0.0, point.y() - aabbMax.y()));
        double dz = Math.max(aabbMin.z() - point.z(), Math.max(0.0, point.z() - aabbMax.z()));
        return dx * dx + dy * dy + dz * dz;
    }

    /**
     * Calculates the closest point on an AABB to a given point.
     *
     * @param point the point
     * @param aabbMin the AABB minimum corner
     * @param aabbMax the AABB maximum corner
     * @param closest the vector to store the result
     * @return the closest point
     */
    public static btVector3 closestPoint(btVector3 point,
                                          btVector3 aabbMin,
                                          btVector3 aabbMax,
                                          btVector3 closest) {
        closest.setValue(
            Math.max(aabbMin.x(), Math.min(point.x(), aabbMax.x())),
            Math.max(aabbMin.y(), Math.min(point.y(), aabbMax.y())),
            Math.max(aabbMin.z(), Math.min(point.z(), aabbMax.z()))
        );
        return closest;
    }

    // ========== Utility Methods ==========

    /**
     * Applies margin to an AABB.
     *
     * <p>Adds the collision margin to the AABB. This is typically
     * used to expand collision shapes slightly to improve stability.</p>
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @param margin the margin to add
     */
    public static void aabbApplyMargin(btVector3 aabbMin, btVector3 aabbMax, double margin) {
        expandAabb(aabbMin, aabbMax, margin);
    }

    /**
     * Calculates the center of an AABB.
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @param center the vector to store the result
     * @return the center
     */
    public static btVector3 aabbCenter(btVector3 aabbMin, btVector3 aabbMax, btVector3 center) {
        center.setValue(
            (aabbMin.x() + aabbMax.x()) * 0.5,
            (aabbMin.y() + aabbMax.y()) * 0.5,
            (aabbMin.z() + aabbMax.z()) * 0.5
        );
        return center;
    }

    /**
     * Calculates the extent (half-size) of an AABB.
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @param extent the vector to store the result
     * @return the extent
     */
    public static btVector3 aabbExtent(btVector3 aabbMin, btVector3 aabbMax, btVector3 extent) {
        extent.setValue(
            (aabbMax.x() - aabbMin.x()) * 0.5,
            (aabbMax.y() - aabbMin.y()) * 0.5,
            (aabbMax.z() - aabbMin.z()) * 0.5
        );
        return extent;
    }

    /**
     * Applies an incremental AABB update with clamping.
     *
     * <p>Updates an AABB by incorporating a new point, clamping to
     * prevent excessive growth. This is useful for temporal coherence
     * in broadphase updates.</p>
     *
     * @param aabbMin the minimum corner (modified in place)
     * @param aabbMax the maximum corner (modified in place)
     * @param point the new point to incorporate
     * @param maxGrowth the maximum amount the AABB can grow per update
     */
    public static void incrementalAabbUpdate(btVector3 aabbMin, btVector3 aabbMax,
                                             btVector3 point, double maxGrowth) {
        // Calculate the target AABB
        double targetMinX = Math.min(aabbMin.x(), point.x());
        double targetMinY = Math.min(aabbMin.y(), point.y());
        double targetMinZ = Math.min(aabbMin.z(), point.z());
        double targetMaxX = Math.max(aabbMax.x(), point.x());
        double targetMaxY = Math.max(aabbMax.y(), point.y());
        double targetMaxZ = Math.max(aabbMax.z(), point.z());

        // Calculate growth
        double growthX = Math.max(0, targetMaxX - aabbMax.x()) + Math.max(0, aabbMin.x() - targetMinX);
        double growthY = Math.max(0, targetMaxY - aabbMax.y()) + Math.max(0, aabbMin.y() - targetMinY);
        double growthZ = Math.max(0, targetMaxZ - aabbMax.z()) + Math.max(0, aabbMin.z() - targetMinZ);

        // Clamp growth
        double clampX = Math.min(growthX, maxGrowth);
        double clampY = Math.min(growthY, maxGrowth);
        double clampZ = Math.min(growthZ, maxGrowth);

        // Update AABB with clamped growth
        if (aabbMin.x() > targetMinX) {
            aabbMin.setX(aabbMin.x() - clampX * 0.5);
        }
        if (aabbMin.y() > targetMinY) {
            aabbMin.setY(aabbMin.y() - clampY * 0.5);
        }
        if (aabbMin.z() > targetMinZ) {
            aabbMin.setZ(aabbMin.z() - clampZ * 0.5);
        }
        if (aabbMax.x() < targetMaxX) {
            aabbMax.setX(aabbMax.x() + clampX * 0.5);
        }
        if (aabbMax.y() < targetMaxY) {
            aabbMax.setY(aabbMax.y() + clampY * 0.5);
        }
        if (aabbMax.z() < targetMaxZ) {
            aabbMax.setZ(aabbMax.z() + clampZ * 0.5);
        }
    }

    /**
     * Checks if an AABB is valid.
     *
     * <p>Validates that the AABB has valid (non-NaN, non-Infinite)
     * coordinates and that min <= max for each axis.</p>
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     * @return true if the AABB is valid
     */
    public static boolean isValid(btVector3 aabbMin, btVector3 aabbMax) {
        if (Double.isNaN(aabbMin.x()) || Double.isNaN(aabbMin.y()) || Double.isNaN(aabbMin.z()) ||
            Double.isNaN(aabbMax.x()) || Double.isNaN(aabbMax.y()) || Double.isNaN(aabbMax.z())) {
            return false;
        }
        if (Double.isInfinite(aabbMin.x()) || Double.isInfinite(aabbMin.y()) || Double.isInfinite(aabbMin.z()) ||
            Double.isInfinite(aabbMax.x()) || Double.isInfinite(aabbMax.y()) || Double.isInfinite(aabbMax.z())) {
            return false;
        }
        return aabbMin.x() <= aabbMax.x() &&
               aabbMin.y() <= aabbMax.y() &&
               aabbMin.z() <= aabbMax.z();
    }
}
