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
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Collision-specific broadphase interface for the collision package hierarchy.
 *
 * <p>This interface provides the contract for broadphase collision detection
 * within the collision pipeline. It adds collision-specific methods for 
 * AABB management, ray testing, and collision pair generation with 
 * enhanced features.</p>
 *
 * <p>Key features:</p>
 * <ul>
 *   <li>Enhanced ray testing with callback support</li>
 *   <li>AABB update notifications</li>
 *   <li>Deferred update support for batch updates</li>
 *   <li>Performance statistics</li>
 *   <li>World AABB queries</li>
 * </ul>
 *
 * <p>Reference: bullet3-master/src/BulletCollision/BroadphaseCollision/</p>
 *
 * @see btBroadphaseProxy
 * @see btBroadphasePair
 * @see btCollisionBroadphase
 */
public interface btBroadphaseInterface extends Serializable {

    /**
     * Serialization version identifier.
     */
    long serialVersionUID = 2L;

    // ========== Overlapping Pair Management ==========

    /**
     * Calculates the overlapping pairs between all proxies.
     *
     * <p>Queries the internal spatial data structure to find all pairs
     * of proxies whose AABBs overlap. Each pair is reported exactly once.</p>
     *
     * @param outPairs the list to which overlapping pairs will be added
     */
    void calculateOverlappingPairs(List<btBroadphasePair> outPairs);

    /**
     * Gets the number of overlapping pairs from the last calculation.
     *
     * @return the number of overlapping pairs
     */
    int getNumOverlappingPairs();

    // ========== Proxy Management ==========

    /**
     * Creates a new proxy in the broadphase.
     *
     * <p>Creates a proxy with the given AABB and collision filter information.
     * The proxy is added to the internal spatial data structure.</p>
     *
     * @param aabbMin the minimum corner of the AABB
     * @param aabbMax the maximum corner of the AABB
     * @param clientObject the client object (e.g., btCollisionObject)
     * @param collisionFilterGroup the collision filter group
     * @param collisionFilterMask the collision filter mask
     * @param broadphasePaircache the pair cache (may be null)
     * @param swapMultiplier multiplier for AABB extension
     * @return the created proxy, or null if creation failed
     */
    btBroadphaseProxy createProxy(btVector3 aabbMin, btVector3 aabbMax,
                                   Object clientObject,
                                   int collisionFilterGroup,
                                   int collisionFilterMask,
                                   Object broadphasePaircache,
                                   double swapMultiplier);

    /**
     * Destroys a proxy from the broadphase.
     *
     * @param proxy the proxy to destroy
     * @param dispatcher the collision dispatcher (may be null)
     */
    void destroyProxy(btBroadphaseProxy proxy, Object dispatcher);

    /**
     * Gets the AABB for a proxy.
     *
     * @param proxy the proxy
     * @param aabbMin the output minimum corner
     * @param aabbMax the output maximum corner
     */
    void getAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Sets the AABB for a proxy.
     *
     * <p>Updates the AABB for an existing proxy. The broadphase will
     * use this new AABB for overlap queries.</p>
     *
     * @param proxy the proxy
     * @param aabbMin the new minimum corner
     * @param aabbMax the new maximum corner
     */
    void setAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Sets the AABB with forced update.
     *
     * <p>Updates the AABB and immediately updates the internal data structure.
     * This is useful when AABB changes need to be reflected immediately.</p>
     *
     * @param proxy the proxy
     * @param aabbMin the new minimum corner
     * @param aabbMax the new maximum corner
     */
    void setAabbForceUpdate(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Queries all proxies that overlap the given AABB.
     *
     * @param aabbMin the query AABB minimum corner
     * @param aabbMax the query AABB maximum corner
     * @param result the list to which matching proxies will be added
     */
    void aabbTest(btVector3 aabbMin, btVector3 aabbMax, List<btBroadphaseProxy> result);

    /**
     * Gets all proxies.
     *
     * @return list of all proxies
     */
    List<btBroadphaseProxy> getAllProxies();

    // ========== Ray Testing ==========

    /**
     * Performs a ray test against all proxies.
     *
     * <p>Tests if a ray intersects any proxy in the broadphase.
     * Results are reported to the callback.</p>
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @param resultCallback the callback to receive results
     * @param swapNotifier notifier for swapped proxies (may be null)
     * @return true if any proxy was hit
     */
    boolean rayTest(btVector3 rayFrom, btVector3 rayTo,
                    RayResultCallback resultCallback,
                    Object swapNotifier);

    /**
     * Ray test callback interface.
     */
    interface RayResultCallback extends Serializable {
        /**
         * Called for each proxy hit by the ray.
         *
         * @param proxy the proxy that was hit
         * @param hitFraction the fraction along the ray where the hit occurred
         * @return true to continue ray testing, false to stop
         */
        boolean addHit(btBroadphaseProxy proxy, double hitFraction);
    }

    // ========== Optimization ==========

    /**
     * Optimizes the broadphase data structure.
     */
    void optimize();

    /**
     * Gets the hierarchy depth.
     *
     * @return the maximum depth of the internal hierarchy
     */
    int getHierarchyDepth();

    /**
     * Gets the number of proxies.
     *
     * @return the number of proxies
     */
    int getProxyCount();

    /**
     * Resets the broadphase.
     *
     * <p>Removes all proxies and resets the broadphase to its initial state.</p>
     */
    void reset();

    // ========== AABB Management ==========

    /**
     * Gets the world AABB.
     *
     * <p>Returns the bounding box that contains all proxies.
     * This is useful for camera setup and culling.</p>
     *
     * @param aabbMin the output minimum corner
     * @param aabbMax the output maximum corner
     */
    void getWorldAabb(btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Sets the world AABB.
     *
     * <p>Sets the bounds within which proxies can exist.
     * Proxies outside these bounds may be culled.</p>
     *
     * @param aabbMin the minimum corner
     * @param aabbMax the maximum corner
     */
    void setWorldAabb(btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Gets the performance statistics.
     *
     * @return the statistics object
     */
    btBroadphaseStats getStats();

    /**
     * Performance statistics holder.
     */
    class btBroadphaseStats implements Serializable {
        private static final long serialVersionUID = 1L;

        public int numProxies = 0;
        public int numOverlappingPairs = 0;
        public int numRayTests = 0;
        public int numAabbTests = 0;
        public int hierarchyDepth = 0;
        public long lastUpdateTimeNanos = 0;

        public btBroadphaseStats() {}

        public btBroadphaseStats(btBroadphaseStats other) {
            this.numProxies = other.numProxies;
            this.numOverlappingPairs = other.numOverlappingPairs;
            this.numRayTests = other.numRayTests;
            this.numAabbTests = other.numAabbTests;
            this.hierarchyDepth = other.hierarchyDepth;
            this.lastUpdateTimeNanos = other.lastUpdateTimeNanos;
        }

        @Override
        public String toString() {
            return "btBroadphaseStats{" +
                   "proxies=" + numProxies +
                   ", pairs=" + numOverlappingPairs +
                   ", rayTests=" + numRayTests +
                   ", aabbTests=" + numAabbTests +
                   ", depth=" + hierarchyDepth +
                   '}';
        }
    }

    /**
     * Checks if the broadphase is configured for 3D or 2D.
     *
     * @return true if 3D broadphase
     */
    default boolean is3D() {
        return true;
    }

    /**
     * Gets the quality of service for this broadphase.
     *
     * <p>Higher values indicate more accurate but slower broadphase.</p>
     *
     * @return the quality level (0-100)
     */
    default int getQuality() {
        return 50;
    }

    /**
     * Preforms a batch update of multiple AABBs.
     *
     * <p>This method is more efficient than calling setAabb multiple
     * times when many proxies need to be updated.</p>
     *
     * @param proxies the proxies to update
     * @param aabbsMin the minimum corners (one per proxy)
     * @param aabbsMax the maximum corners (one per proxy)
     */
    default void batchAabbUpdate(btBroadphaseProxy[] proxies,
                                  btVector3[] aabbsMin,
                                  btVector3[] aabbsMax) {
        for (int i = 0; i < proxies.length; i++) {
            setAabb(proxies[i], aabbsMin[i], aabbsMax[i]);
        }
    }

    /**
     * Casts a ray and finds the closest hit.
     *
     * <p>This is a convenience method that finds the closest intersection
     * along the ray.</p>
     *
     * @param rayFrom the starting point
     * @param rayTo the ending point
     * @return the closest proxy hit, or null if no hit
     */
    default btBroadphaseProxy rayTestClosest(btVector3 rayFrom, btVector3 rayTo) {
        final btBroadphaseProxy[] closest = {null};
        final double[] closestFraction = {Double.MAX_VALUE};

        rayTest(rayFrom, rayTo, (proxy, fraction) -> {
            if (fraction < closestFraction[0]) {
                closestFraction[0] = fraction;
                closest[0] = proxy;
            }
            return true;
        }, null);

        return closest[0];
    }

    /**
     * Checks if any proxy overlaps the given AABB.
     *
     * @param aabbMin the query AABB minimum corner
     * @param aabbMax the query AABB maximum corner
     * @return true if any proxy overlaps
     */
    default boolean hasOverlappingPairs(btVector3 aabbMin, btVector3 aabbMax) {
        List<btBroadphaseProxy> result = new java.util.ArrayList<>();
        aabbTest(aabbMin, aabbMax, result);
        return !result.isEmpty();
    }
}
