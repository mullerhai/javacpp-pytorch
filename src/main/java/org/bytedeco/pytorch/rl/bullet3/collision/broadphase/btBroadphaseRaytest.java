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

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Ray test utilities for broadphase collision detection.
 *
 * <p>This class provides comprehensive ray testing functionality for
 * the collision detection pipeline. It includes various ray test
 * implementations and supporting data structures for efficient
 * ray-collision queries.</p>
 *
 * <p>Features:</p>
 * <ul>
 *   <li>Ray-AABB intersection tests</li>
 *   <li>Convex sweep tests (sphere, capsule, box)</li>
 *   <li>Segment and ray queries against proxies</li>
 *   <li>Closest hit and all hits modes</li>
 *   <li>Filter callbacks for ray results</li>
 * </ul>
 *
 * <p>Reference: bullet3-master/src/BulletCollision/BroadphaseCollision/
 * and bullet3/src/BulletCollision/CollisionDispatch/btCollisionWorld.cpp</p>
 *
 * @see btBroadphaseProxy
 * @see btAabbUtil2
 */
public final class btBroadphaseRaytest {

    /**
     * Small epsilon value for floating-point comparisons.
     */
    public static final double EPSILON = 1e-6;

    /**
     * Prohibited constructor.
     */
    private btBroadphaseRaytest() {
        throw new UnsupportedOperationException("Utility class cannot be instantiated");
    }

    // ========== Ray Result ==========

    /**
     * Result of a ray test query.
     */
    public static class RayResult implements Serializable {
        private static final long serialVersionUID = 1L;

        public btBroadphaseProxy proxy;
        public double hitFraction;
        public btVector3 hitNormal;
        public btVector3 hitPoint;
        public int hitTriangleIndex;
        public boolean hasHit;

        public RayResult() {
            this.hitNormal = new btVector3();
            this.hitPoint = new btVector3();
            this.hitFraction = 1.0;
            this.hasHit = false;
        }

        public RayResult(RayResult other) {
            this.proxy = other.proxy;
            this.hitFraction = other.hitFraction;
            this.hitNormal.set(other.hitNormal);
            this.hitPoint.set(other.hitPoint);
            this.hitTriangleIndex = other.hitTriangleIndex;
            this.hasHit = other.hasHit;
        }

        /**
         * Sets the result from a hit.
         */
        public void setHit(btBroadphaseProxy proxy, double fraction,
                           btVector3 normal, btVector3 from, btVector3 to) {
            this.proxy = proxy;
            this.hitFraction = fraction;
            this.hitNormal.set(normal);
            this.hitPoint.setValue(
                from.x() + (to.x() - from.x()) * fraction,
                from.y() + (to.y() - from.y()) * fraction,
                from.z() + (to.z() - from.z()) * fraction
            );
            this.hasHit = true;
        }

        /**
         * Resets the result to no hit.
         */
        public void reset() {
            this.proxy = null;
            this.hitFraction = 1.0;
            this.hitNormal.setValue(0, 0, 0);
            this.hitPoint.setValue(0, 0, 0);
            this.hitTriangleIndex = -1;
            this.hasHit = false;
        }

        /**
         * Copies the result from another.
         */
        public void copyFrom(RayResult other) {
            this.proxy = other.proxy;
            this.hitFraction = other.hitFraction;
            this.hitNormal.set(other.hitNormal);
            this.hitPoint.set(other.hitPoint);
            this.hitTriangleIndex = other.hitTriangleIndex;
            this.hasHit = other.hasHit;
        }

        /**
         * Updates if the other result is closer.
         */
        public void updateIfCloser(RayResult other) {
            if (other.hasHit && other.hitFraction < this.hitFraction) {
                copyFrom(other);
            }
        }
    }

    // ========== Ray Callback ==========

    /**
     * Callback interface for ray test results.
     */
    public interface RayCallback extends Serializable {
        /**
         * Called for each hit during ray test.
         *
         * @param proxy the proxy that was hit
         * @param result the ray result (to be filled)
         * @param rayFrom the ray starting point
         * @param rayTo the ray ending point
         * @return true to continue ray test, false to stop
         */
        boolean processHit(btBroadphaseProxy proxy, RayResult result,
                           btVector3 rayFrom, btVector3 rayTo);
    }

    /**
     * Default ray callback that finds closest hit.
     */
    public static class ClosestRayCallback implements RayCallback {
        private static final long serialVersionUID = 1L;

        public RayResult result;
        public btVector3 rayFrom;
        public btVector3 rayTo;
        public double rayLength;
        public int flags;

        /**
         * Flags for ray callbacks.
         */
        public static final int NONE = 0;
        public static final int FILTER_BACKFACES = 1;
        public static final int FILTER_FRONT_FACES = 2;
        public static final int ANY_HIT = 4;

        public ClosestRayCallback(btVector3 rayFrom, btVector3 rayTo) {
            this.result = new RayResult();
            this.rayFrom = rayFrom;
            this.rayTo = rayTo;
            this.rayLength = rayFrom.distance(rayTo);
            this.flags = NONE;
        }

        @Override
        public boolean processHit(btBroadphaseProxy proxy, RayResult result,
                                  btVector3 rayFrom, btVector3 rayTo) {
            if (!result.hasHit || result.hitFraction < this.result.hitFraction) {
                this.result.copyFrom(result);

                if ((flags & ANY_HIT) != 0) {
                    return false;
                }
            }
            return true;
        }

        /**
         * Checks if a hit was found.
         */
        public boolean hasHit() {
            return result.hasHit && result.hitFraction < 1.0;
        }

        /**
         * Gets the hit fraction (0-1).
         */
        public double getHitFraction() {
            return result.hitFraction;
        }

        /**
         * Gets the hit proxy.
         */
        public btBroadphaseProxy getHitProxy() {
            return result.proxy;
        }
    }

    /**
     * All hits ray callback.
     */
    public static class AllHitsRayCallback implements RayCallback {
        private static final long serialVersionUID = 1L;

        public List<RayResult> results;
        public btVector3 rayFrom;
        public btVector3 rayTo;
        public double rayLength;
        public int flags;

        public AllHitsRayCallback(btVector3 rayFrom, btVector3 rayTo) {
            this.results = new ArrayList<>();
            this.rayFrom = rayFrom;
            this.rayTo = rayTo;
            this.rayLength = rayFrom.distance(rayTo);
            this.flags = ClosestRayCallback.NONE;
        }

        @Override
        public boolean processHit(btBroadphaseProxy proxy, RayResult result,
                                  btVector3 rayFrom, btVector3 rayTo) {
            results.add(new RayResult(result));
            return true;
        }

        /**
         * Gets the number of hits.
         */
        public int getNumHits() {
            return results.size();
        }

        /**
         * Gets the closest hit.
         */
        public RayResult getClosestHit() {
            if (results.isEmpty()) {
                return null;
            }
            RayResult closest = results.get(0);
            for (RayResult r : results) {
                if (r.hitFraction < closest.hitFraction) {
                    closest = r;
                }
            }
            return closest;
        }

        /**
         * Clears all results.
         */
        public void clear() {
            results.clear();
        }
    }

    // ========== Ray Tests ==========

    /**
     * Performs a ray test against a single proxy.
     *
     * <p>Tests if a ray intersects the proxy's AABB and fills in
     * the result if there's a hit.</p>
     *
     * @param proxy the proxy to test
     * @param rayFrom the ray starting point
     * @param rayTo the ray ending point
     * @param result the result to fill
     * @return true if the ray hit the proxy
     */
    public static boolean rayTest(btBroadphaseProxy proxy,
                                   btVector3 rayFrom,
                                   btVector3 rayTo,
                                   RayResult result) {
        double[] hitFraction = new double[1];
        if (btAabbUtil2.rayAabb(rayFrom, rayTo,
                                 proxy.m_aabbMin, proxy.m_aabbMax,
                                 result.hitNormal, hitFraction)) {
            result.setHit(proxy, hitFraction[0], result.hitNormal, rayFrom, rayTo);
            return true;
        }
        result.hasHit = false;
        return false;
    }

    /**
     * Performs a ray test against a list of proxies.
     *
     * @param proxies the proxies to test
     * @param rayFrom the ray starting point
     * @param rayTo the ray ending point
     * @param callback the callback to receive results
     */
    public static void rayTest(List<btBroadphaseProxy> proxies,
                               btVector3 rayFrom,
                               btVector3 rayTo,
                               RayCallback callback) {
        RayResult result = new RayResult();
        for (btBroadphaseProxy proxy : proxies) {
            result.reset();
            if (rayTest(proxy, rayFrom, rayTo, result)) {
                if (!callback.processHit(proxy, result, rayFrom, rayTo)) {
                    return;
                }
            }
        }
    }

    /**
     * Performs a ray test and returns the closest hit.
     *
     * @param proxies the proxies to test
     * @param rayFrom the ray starting point
     * @param rayTo the ray ending point
     * @return the closest hit result, or null if no hit
     */
    public static RayResult rayTestClosest(List<btBroadphaseProxy> proxies,
                                            btVector3 rayFrom,
                                            btVector3 rayTo) {
        ClosestRayCallback callback = new ClosestRayCallback(rayFrom, rayTo);
        rayTest(proxies, rayFrom, rayTo, callback);
        return callback.hasHit() ? callback.result : null;
    }

    /**
     * Performs a ray test and returns all hits.
     *
     * @param proxies the proxies to test
     * @param rayFrom the ray starting point
     * @param rayTo the ray ending point
     * @return the list of all hits
     */
    public static List<RayResult> rayTestAll(List<btBroadphaseProxy> proxies,
                                              btVector3 rayFrom,
                                              btVector3 rayTo) {
        AllHitsRayCallback callback = new AllHitsRayCallback(rayFrom, rayTo);
        rayTest(proxies, rayFrom, rayTo, callback);
        return callback.results;
    }

    // ========== Convex Sweep Tests ==========

    /**
     * Sphere sweep test callback.
     */
    public interface SphereSweepCallback extends Serializable {
        /**
         * Called for each hit during sphere sweep.
         *
         * @param proxy the proxy that was hit
         * @param hitPoint the point of closest approach
         * @param hitNormal the surface normal
         * @param hitFraction the sweep fraction where hit occurred
         * @return true to continue sweep, false to stop
         */
        boolean processHit(btBroadphaseProxy proxy, btVector3 hitPoint,
                           btVector3 hitNormal, double hitFraction);
    }

    /**
     * Performs a sphere sweep test against proxies.
     *
     * <p>Sweeps a sphere along a ray and tests for collisions.</p>
     *
     * @param radius the sphere radius
     * @param rayFrom the starting point
     * @param rayTo the ending point
     * @param proxies the proxies to test
     * @param callback the callback for hits
     */
    public static void sphereSweep(double radius,
                                    btVector3 rayFrom,
                                    btVector3 rayTo,
                                    List<btBroadphaseProxy> proxies,
                                    SphereSweepCallback callback) {
        btVector3 sphereFrom = rayFrom;
        btVector3 sphereTo = rayTo;

        for (btBroadphaseProxy proxy : proxies) {
            // Expand AABB by sphere radius
            btVector3 expandedMin = new btVector3(
                proxy.m_aabbMin.x() - radius,
                proxy.m_aabbMin.y() - radius,
                proxy.m_aabbMin.z() - radius
            );
            btVector3 expandedMax = new btVector3(
                proxy.m_aabbMax.x() + radius,
                proxy.m_aabbMax.y() + radius,
                proxy.m_aabbMax.z() + radius
            );

            RayResult result = new RayResult();
            if (btAabbUtil2.rayAabb(sphereFrom, sphereTo,
                                     expandedMin, expandedMax,
                                     result.hitNormal, new double[]{1.0})) {
                // Calculate closest point on sweep path to AABB center
                btVector3 center = new btVector3(
                    (proxy.m_aabbMin.x() + proxy.m_aabbMax.x()) * 0.5,
                    (proxy.m_aabbMin.y() + proxy.m_aabbMax.y()) * 0.5,
                    (proxy.m_aabbMin.z() + proxy.m_aabbMax.z()) * 0.5
                );
                btVector3 hitPoint = closestPointOnSegment(center, sphereFrom, sphereTo);

                double dist = hitPoint.distance(center);
                if (dist < radius) {
                    // Calculate hit normal
                    btVector3 hitNormal = new btVector3();
                    if (dist > EPSILON) {
                        hitNormal = btVector3.sub(hitPoint, center).safeNormalize();
                    } else {
                        // Center is on the ray path, use the ray direction
                        btVector3 rayDir = btVector3.sub(rayTo, rayFrom).safeNormalize();
                        hitNormal = btVector3.sub(center, rayDir.mul(radius)).safeNormalize();
                    }

                    double fraction = result.hitFraction;
                    if (!callback.processHit(proxy, hitPoint, hitNormal, fraction)) {
                        return;
                    }
                }
            }
        }
    }

    /**
     * Performs a box sweep test against proxies.
     *
     * <p>Sweeps a box along a ray and tests for collisions.</p>
     *
     * @param halfExtents the half-extents of the box
     * @param rayFrom the starting point
     * @param rayTo the ending point
     * @param proxies the proxies to test
     * @param callback the callback for hits
     */
    public static void boxSweep(btVector3 halfExtents,
                                 btVector3 rayFrom,
                                 btVector3 rayTo,
                                 List<btBroadphaseProxy> proxies,
                                 SphereSweepCallback callback) {
        for (btBroadphaseProxy proxy : proxies) {
            // Expand AABB by box half-extents
            btVector3 expandedMin = new btVector3(
                proxy.m_aabbMin.x() - halfExtents.x(),
                proxy.m_aabbMin.y() - halfExtents.y(),
                proxy.m_aabbMin.z() - halfExtents.z()
            );
            btVector3 expandedMax = new btVector3(
                proxy.m_aabbMax.x() + halfExtents.x(),
                proxy.m_aabbMax.y() + halfExtents.y(),
                proxy.m_aabbMax.z() + halfExtents.z()
            );

            RayResult result = new RayResult();
            if (btAabbUtil2.rayAabb(rayFrom, rayTo,
                                     expandedMin, expandedMax,
                                     result.hitNormal, new double[]{1.0})) {
                btVector3 center = new btVector3(
                    (proxy.m_aabbMin.x() + proxy.m_aabbMax.x()) * 0.5,
                    (proxy.m_aabbMin.y() + proxy.m_aabbMax.y()) * 0.5,
                    (proxy.m_aabbMin.z() + proxy.m_aabbMax.z()) * 0.5
                );
                btVector3 hitPoint = closestPointOnSegment(center, rayFrom, rayTo);

                if (!callback.processHit(proxy, hitPoint, result.hitNormal, result.hitFraction)) {
                    return;
                }
            }
        }
    }

    // ========== Utility Methods ==========

    /**
     * Finds the closest point on a line segment to a point.
     *
     * @param point the point
     * @param segStart the segment start point
     * @param segEnd the segment end point
     * @return the closest point on the segment
     */
    public static btVector3 closestPointOnSegment(btVector3 point,
                                                   btVector3 segStart,
                                                   btVector3 segEnd) {
        btVector3 segDir = btVector3.sub(segEnd, segStart);
        double segLengthSq = segDir.length2();

        if (segLengthSq < EPSILON * EPSILON) {
            return new btVector3(segStart);
        }

        double t = Math.max(0, Math.min(1,
            btVector3.sub(point, segStart).dot(segDir) / segLengthSq));

        return btVector3.add(segStart, btVector3.mul(segDir, t));
    }

    /**
     * Calculates the time of impact for two moving points.
     *
     * @param p1 the first point
     * @param v1 the velocity of the first point
     * @param radius1 the radius of the first point
     * @param p2 the second point
     * @param v2 the velocity of the second point
     * @param radius2 the radius of the second point
     * @param maxTime the maximum time to check
     * @return the time of impact, or -1 if no collision
     */
    public static double timeOfImpact(btVector3 p1, btVector3 v1, double radius1,
                                       btVector3 p2, btVector3 v2, double radius2,
                                       double maxTime) {
        // Relative velocity
        btVector3 relVel = btVector3.sub(v1, v2);

        // Relative position
        btVector3 relPos = btVector3.sub(p1, p2);

        // Combined radius
        double combinedRadius = radius1 + radius2;

        // Quadratic coefficients: t^2 * |v|^2 + 2t * (p . v) + |p|^2 - r^2 = 0
        double a = relVel.length2();
        double b = 2.0 * relPos.dot(relVel);
        double c = relPos.length2() - combinedRadius * combinedRadius;

        // Check for immediate collision
        if (c < 0) {
            return 0.0;
        }

        // Check for parallel ray
        if (a < EPSILON * EPSILON) {
            return -1.0;
        }

        double discriminant = b * b - 4.0 * a * c;

        if (discriminant < 0) {
            return -1.0;
        }

        double sqrtDisc = Math.sqrt(discriminant);
        double t1 = (-b - sqrtDisc) / (2.0 * a);
        double t2 = (-b + sqrtDisc) / (2.0 * a);

        if (t1 >= 0 && t1 <= maxTime) {
            return t1;
        }
        if (t2 >= 0 && t2 <= maxTime) {
            return t2;
        }

        return -1.0;
    }

    /**
     * Performs a batch ray test against all proxies.
     *
     * @param rays the array of rays (alternating from/to)
     * @param numRays the number of rays
     * @param proxies the proxies to test
     * @param results the results array (must be sized numRays)
     */
    public static void batchRayTest(btVector3[] rays,
                                     int numRays,
                                     List<btBroadphaseProxy> proxies,
                                     RayResult[] results) {
        for (int i = 0; i < numRays; i++) {
            btVector3 rayFrom = rays[i * 2];
            btVector3 rayTo = rays[i * 2 + 1];
            results[i] = rayTestClosest(proxies, rayFrom, rayTo);
        }
    }

    /**
     * Filters ray results based on proxy type.
     *
     * @param input the input results
     * @param output the output results
     * @param filterType the type to keep
     */
    public static void filterResults(List<RayResult> input,
                                     List<RayResult> output,
                                     byte filterType) {
        for (RayResult r : input) {
            if (r.hasHit && r.proxy instanceof btDbvtBroadphaseProxy) {
                btDbvtBroadphaseProxy proxy = (btDbvtBroadphaseProxy) r.proxy;
                if (proxy.getType() == filterType) {
                    output.add(r);
                }
            }
        }
    }

    /**
     * Sorts ray results by hit fraction (closest first).
     *
     * @param results the results to sort
     */
    public static void sortByFraction(List<RayResult> results) {
        results.sort((a, b) -> {
            if (!a.hasHit && !b.hasHit) return 0;
            if (!a.hasHit) return 1;
            if (!b.hasHit) return -1;
            return Double.compare(a.hitFraction, b.hitFraction);
        });
    }
}
