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

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseInterface;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Collision-specific broadphase interface that extends the base broadphase
 * interface with collision detection-specific functionality.
 *
 * <p>This interface provides the contract for broadphase collision detection
 * within the collision pipeline. It extends {@link btBroadphaseInterface} to
 * add collision-specific methods for AABB management, ray testing, and
 * collision pair generation.</p>
 *
 * <p>Broadphase collision detection is the first stage in Bullet's collision
 * detection pipeline. Its purpose is to quickly eliminate object pairs that
 * cannot possibly collide, reducing the workload for the more expensive
 * narrowphase collision detection.</p>
 *
 * <p>Reference: bullet3-master/src/BulletCollision/BroadphaseCollision/</p>
 *
 * @see btBroadphaseInterface
 * @see btBroadphaseProxy
 * @see btBroadphasePair
 * @see btDbvtBroadphaseProxy
 */
public interface btCollisionBroadphase extends btBroadphaseInterface, Serializable {

    /**
     * Serialization version identifier.
     */
    long serialVersionUID = 1L;

    /**
     * Calculates the overlapping pairs between all proxies in the broadphase.
     *
     * <p>This method queries the internal spatial data structure to find
     * all pairs of proxies whose AABBs overlap. The resulting pairs are
     * added to the provided output list. Each pair is reported exactly once.</p>
     *
     * <p>The default implementation performs an O(n^2) brute-force check,
     * but subclasses should override this to use more efficient spatial
     * data structures like DBVT or SAP.</p>
     *
     * @param outPairs the list to which overlapping pairs will be added
     */
    default void computeOverlappingPairs(List<btBroadphasePair> outPairs) {
        for (int i = 0; i < getProxyCount(); i++) {
            btBroadphaseProxy a = getAllProxies().get(i);
            for (int j = i + 1; j < getProxyCount(); j++) {
                btBroadphaseProxy b = getAllProxies().get(j);
                if (a.needsCollision(b) && a.isAabbOverlapping(b)) {
                    outPairs.add(new btBroadphasePair(a, b));
                }
            }
        }
    }

    /**
     * Optimizes the broadphase data structure.
     *
     * <p>After many proxy insertions, removals, or AABB updates, the
     * internal spatial data structure may become unbalanced. Calling
     * this method rebuilds or rebalances the structure for better
     * query performance.</p>
     *
     * <p>Implementations should be idempotent - calling this multiple
     * times in succession should have the same effect as calling it once.</p>
     */
    void optimize();

    /**
     * Gets the current number of proxies in the broadphase.
     *
     * @return the number of registered proxies
     */
    int getProxyCount();

    /**
     * Gets the AABB (Axis-Aligned Bounding Box) for a proxy.
     *
     * <p>Returns the cached AABB values for the given proxy. These values
     * may have been modified by the broadphase during updates or queries.</p>
     *
     * @param proxy the proxy whose AABB to retrieve
     * @param aabbMin the minimum corner of the AABB (output parameter)
     * @param aabbMax the maximum corner of the AABB (output parameter)
     */
    void getAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Sets the AABB for a proxy.
     *
     * <p>Updates the AABB for an existing proxy. The broadphase will
     * use this new AABB for overlap queries. If the proxy is not found,
     * this method does nothing.</p>
     *
     * <p>After calling this method, the broadphase may need to update
     * its internal spatial data structure. Some implementations defer
     * this update until the next call to calculateOverlappingPairs.</p>
     *
     * @param proxy the proxy whose AABB to update
     * @param aabbMin the new minimum corner of the AABB
     * @param aabbMax the new maximum corner of the AABB
     */
    void setAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax);

    /**
     * Sets the AABB for a proxy with deferred update.
     *
     * <p>Similar to setAabb, but allows the implementation to defer
     * the internal update until necessary. This can improve performance
     * when many AABBs are updated in succession.</p>
     *
     * @param proxy the proxy whose AABB to update
     * @param aabbMin the new minimum corner of the AABB
     * @param aabbMax the new maximum corner of the AABB
     * @param notifier optional callback to notify when the AABB is actually updated
     */
    default void setAabbForceUpdate(btBroadphaseProxy proxy, btVector3 aabbMin, 
                                     btVector3 aabbMax, AabbUpdateCallback notifier) {
        setAabb(proxy, aabbMin, aabbMax);
        if (notifier != null) {
            notifier.updateAabb(proxy, aabbMin, aabbMax);
        }
    }

    /**
     * Tests if a ray intersects any proxy in the broadphase.
     *
     * <p>Performs a ray cast against all proxies in the broadphase.
     * The results are reported to the callback for each hit.</p>
     *
     * <p>Implementations should use efficient spatial data structures
     * for ray testing to achieve logarithmic complexity.</p>
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @param callback the callback to receive ray test results (may be null)
     */
    void rayTest(btVector3 rayFrom, btVector3 rayTo, RaytestCallback callback);

    /**
     * AABB query callback interface for ray testing.
     *
     * <p>Implementations of this interface receive notifications for
     * each proxy that intersects the queried ray.</p>
     */
    interface RaytestCallback extends Serializable {
        /**
         * Called for each proxy hit by the ray.
         *
         * @param proxy the proxy that was hit
         * @param hitNormal the surface normal at the hit point (output)
         * @return true to continue ray testing, false to stop
         */
        boolean processHit(btBroadphaseProxy proxy, btVector3 hitNormal);
    }

    /**
     * Callback interface for AABB update notifications.
     */
    interface AabbUpdateCallback extends Serializable {
        /**
         * Called when an AABB is actually updated.
         *
         * @param proxy the proxy whose AABB was updated
         * @param aabbMin the new minimum corner
         * @param aabbMax the new maximum corner
         */
        void updateAabb(btBroadphaseProxy proxy, btVector3 aabbMin, btVector3 aabbMax);
    }

    /**
     * Gets the bounding hierarchy depth.
     *
     * <p>Returns the maximum depth of the internal bounding volume
     * hierarchy. This can be used for debugging and performance
     * analysis.</p>
     *
     * @return the hierarchy depth, or 0 if not applicable
     */
    int getHierarchyDepth();

    /**
     * Gets the number of collisions detected in the last query.
     *
     * <p>Returns the count of overlapping pairs found during the
     * most recent call to calculateOverlappingPairs. This can
     * be used for performance analysis.</p>
     *
     * @return the number of overlapping pairs found
     */
    int getNumOverlappingPairs();

    /**
     * Gets the number of ray tests performed.
     *
     * <p>Returns the count of ray tests performed since the
     * broadphase was created. This can be used for performance
     * analysis and debugging.</p>
     *
     * @return the total number of ray tests
     */
    int getRayTestCount();

    /**
     * Resets the statistics counters.
     *
     * <p>Resets all internal statistics counters including ray
     * test count and overlapping pair count.</p>
     */
    void resetStats();

    /**
     * Interface for visitor pattern on overlapping pairs.
     */
    interface OverlappingPairVisitor extends Serializable {
        /**
         * Visits an overlapping pair.
         *
         * @param pair the overlapping pair to visit
         * @return true to continue visiting, false to stop
         */
        boolean visit(btBroadphasePair pair);
    }

    /**
     * Visits all overlapping pairs.
     *
     * <p>Iterates over all currently overlapping pairs and calls
     * the visitor for each one.</p>
     *
     * @param visitor the visitor to call for each pair
     */
    default void visitOverlappingPairs(OverlappingPairVisitor visitor) {
        // Default implementation delegates to computeOverlappingPairs
        List<btBroadphasePair> pairs = new java.util.ArrayList<>();
        computeOverlappingPairs(pairs);
        for (btBroadphasePair pair : pairs) {
            if (!visitor.visit(pair)) {
                break;
            }
        }
    }

    /**
     * Gets the world AABB that contains all proxies.
     *
     * <p>Returns the bounding box that minimally contains all
     * proxies currently registered in the broadphase. This is
     * useful for camera setup, culling, and other utilities.</p>
     *
     * @param aabbMin the minimum corner of the world AABB (output)
     * @param aabbMax the maximum corner of the world AABB (output)
     */
    void getWorldAabb(btVector3 aabbMin, btVector3 aabbMax);
}
