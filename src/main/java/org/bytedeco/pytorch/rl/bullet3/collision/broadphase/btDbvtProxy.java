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

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Additional DBVT (Dynamic Bounding Volume Tree) proxy utilities and
 * data structures for collision detection broadphase.
 *
 * <p>This class provides supporting data structures and utilities for
 * DBVT-based broadphase implementations, including:</p>
 * <ul>
 *   <li>DBVT proxy wrapper with extended state management</li>
 *   <li>DBVT staging area for deferred updates</li>
 *   <li>DBVT colliders for pair generation</li>
 *   <li>Ray test results with filtering</li>
 * </ul>
 *
 * <p>Reference: bullet3-master/src/BulletCollision/BroadphaseCollision/
 * and bullet3-master/src/LinearMath/btDbvt.h</p>
 *
 * @see btDbvtBroadphaseProxy
 * @see btCollisionBroadphase
 */
public final class btDbvtProxy {

    /**
     * Prohibited constructor.
     */
    private btDbvtProxy() {
        throw new UnsupportedOperationException("Utility class cannot be instantiated");
    }

    // ========== Proxy Wrapper ==========

    /**
     * Wrapper for a proxy with extended state information.
     *
     * <p>This wrapper adds temporal coherence and update tracking
     * to the basic proxy.</p>
     */
    public static class ProxyWrapper implements Serializable {
        private static final long serialVersionUID = 1L;

        public final btDbvtBroadphaseProxy proxy;
        public int frameID;
        public boolean modified;
        public double timestamp;

        public ProxyWrapper(btDbvtBroadphaseProxy proxy) {
            this.proxy = proxy;
            this.frameID = 0;
            this.modified = false;
            this.timestamp = 0.0;
        }

        /**
         * Marks the proxy as modified in the current frame.
         */
        public void markModified() {
            this.modified = true;
        }

        /**
         * Clears the modified flag.
         */
        public void clearModified() {
            this.modified = false;
        }

        /**
         * Updates the timestamp.
         */
        public void touch(double currentTime) {
            this.timestamp = currentTime;
            this.frameID++;
            clearModified();
        }
    }

    // ========== Staging Area ==========

    /**
     * Staging area for deferred proxy updates.
     *
     * <p>This class accumulates AABB updates and applies them in batch
     * for better performance when many proxies need updating.</p>
     */
    public static class StagingArea implements Serializable {
        private static final long serialVersionUID = 1L;

        /**
         * Pending update entry.
         */
        public static class UpdateEntry implements Serializable {
            private static final long serialVersionUID = 1L;

            public btDbvtBroadphaseProxy proxy;
            public btVector3 aabbMin;
            public btVector3 aabbMax;
            public double timestamp;

            public UpdateEntry(btDbvtBroadphaseProxy proxy,
                              btVector3 aabbMin, btVector3 aabbMax,
                              double timestamp) {
                this.proxy = proxy;
                this.aabbMin = new btVector3(aabbMin);
                this.aabbMax = new btVector3(aabbMax);
                this.timestamp = timestamp;
            }
        }

        private final List<UpdateEntry> pendingUpdates = new ArrayList<>();
        private final int maxPendingUpdates;

        public StagingArea() {
            this(16384);
        }

        public StagingArea(int maxPendingUpdates) {
            this.maxPendingUpdates = maxPendingUpdates;
        }

        /**
         * Adds a proxy to the staging area for deferred update.
         */
        public void addProxy(btDbvtBroadphaseProxy proxy,
                             btVector3 aabbMin, btVector3 aabbMax,
                             double timestamp) {
            if (pendingUpdates.size() < maxPendingUpdates) {
                pendingUpdates.add(new UpdateEntry(proxy, aabbMin, aabbMax, timestamp));
            }
        }

        /**
         * Flushes all pending updates to the broadphase.
         *
         * @param broadphase the broadphase to update
         */
        public void flush(btCollisionBroadphase broadphase) {
            for (UpdateEntry entry : pendingUpdates) {
                broadphase.setAabbForceUpdate(entry.proxy, entry.aabbMin, entry.aabbMax, null);
            }
            pendingUpdates.clear();
        }

        /**
         * Gets the number of pending updates.
         */
        public int size() {
            return pendingUpdates.size();
        }

        /**
         * Clears all pending updates.
         */
        public void clear() {
            pendingUpdates.clear();
        }

        /**
         * Checks if the staging area is full.
         */
        public boolean isFull() {
            return pendingUpdates.size() >= maxPendingUpdates;
        }
    }

    // ========== Ray Test Result ==========

    /**
     * Result of a ray test with additional information.
     */
    public static class RayTestResult implements Serializable {
        private static final long serialVersionUID = 1L;

        public btDbvtBroadphaseProxy proxy;
        public double hitFraction;
        public btVector3 hitNormal;
        public btVector3 hitPoint;
        public int flags;

        /**
         * Flags for ray test results.
         */
        public static final int FILTER_DYNAMIC = 0x01;
        public static final int FILTER_STATIC = 0x02;
        public static final int FILTER_KINEMATIC = 0x04;
        public static final int FILTER_TRIGGER = 0x08;

        public RayTestResult() {
            this.hitNormal = new btVector3();
            this.hitPoint = new btVector3();
            this.hitFraction = 1.0;
        }

        public RayTestResult(btDbvtBroadphaseProxy proxy, double hitFraction) {
            this();
            this.proxy = proxy;
            this.hitFraction = hitFraction;
        }

        /**
         * Checks if the result passes the given filter.
         */
        public boolean passesFilter(int filter) {
            if (proxy == null) return false;
            byte type = proxy.getType();
            if ((filter & FILTER_DYNAMIC) != 0 && type == btDbvtBroadphaseProxy.DYNAMIC_PROXY) {
                return true;
            }
            if ((filter & FILTER_STATIC) != 0 && type == btDbvtBroadphaseProxy.STATIC_PROXY) {
                return true;
            }
            if ((filter & FILTER_KINEMATIC) != 0 && type == btDbvtBroadphaseProxy.KINEMATIC_PROXY) {
                return true;
            }
            if ((filter & FILTER_TRIGGER) != 0 && type == btDbvtBroadphaseProxy.TRIGGER_PROXY) {
                return true;
            }
            return false;
        }

        /**
         * Calculates the hit point from ray and fraction.
         */
        public void calculateHitPoint(btVector3 rayFrom, btVector3 rayTo) {
            double t = hitFraction;
            hitPoint.setValue(
                rayFrom.x() + (rayTo.x() - rayFrom.x()) * t,
                rayFrom.y() + (rayTo.y() - rayFrom.y()) * t,
                rayFrom.z() + (rayTo.z() - rayFrom.z()) * t
            );
        }
    }

    // ========== Colliders ==========

    /**
     * Base class for DBVT colliders.
     *
     * <p>Colliders are used to traverse the DBVT and find
     * overlapping pairs or ray test results.</p>
     */
    public abstract static class Collider implements Serializable {
        private static final long serialVersionUID = 1L;

        public int m_numPairs;
        public int m_numChecks;

        protected Collider() {
            this.m_numPairs = 0;
            this.m_numChecks = 0;
        }

        /**
         * Resets the collider statistics.
         */
        public void reset() {
            m_numPairs = 0;
            m_numChecks = 0;
        }

        /**
         * Called when a leaf-leaf pair is found.
         */
        public abstract boolean process(btDbvtBroadphaseProxy proxy0, btDbvtBroadphaseProxy proxy1);

        /**
         * Called when a leaf is entered during traversal.
         */
        public void processInternal(btDbvtBroadphaseProxy proxy) {
            m_numChecks++;
        }
    }

    /**
     * Collision pair collider.
     *
     * <p>Finds all overlapping pairs between two DBVT trees.</p>
     */
    public static class PairCollider extends Collider {
        private static final long serialVersionUID = 1L;

        public List<btBroadphasePair> pairs;

        public PairCollider() {
            super();
        }

        /**
         * Initializes the collider with the output pair list.
         */
        public void init(List<btBroadphasePair> pairs) {
            this.pairs = pairs;
            reset();
        }

        @Override
        public boolean process(btDbvtBroadphaseProxy proxy0, btDbvtBroadphaseProxy proxy1) {
            m_numChecks++;
            if (proxy0.needsCollision(proxy1) && proxy0.isAabbOverlapping(proxy1)) {
                // Check for duplicates
                for (btBroadphasePair existing : pairs) {
                    if ((existing.m_pProxy0 == proxy0 && existing.m_pProxy1 == proxy1) ||
                        (existing.m_pProxy0 == proxy1 && existing.m_pProxy1 == proxy0)) {
                        return true;
                    }
                }
                pairs.add(new btBroadphasePair(proxy0, proxy1));
                m_numPairs++;
                return true;
            }
            return true;
        }
    }

    /**
     * Ray test collider.
     *
     * <p>Finds all proxies intersecting a ray.</p>
     */
    public static class RayCollider extends Collider {
        private static final long serialVersionUID = 1L;

        public btVector3 rayFrom;
        public btVector3 rayTo;
        public btVector3 rayDirInv;
        public double rayLength;
        public List<RayTestResult> results;
        public double[] sign = new double[3];
        public int[] ord = new int[3];

        public RayCollider() {
            super();
        }

        /**
         * Initializes the collider with ray parameters.
         */
        public void init(btVector3 rayFrom, btVector3 rayTo, List<RayTestResult> results) {
            this.rayFrom = rayFrom;
            this.rayTo = rayTo;
            this.results = results;

            btVector3 rayDir = btVector3.sub(rayTo, rayFrom);
            rayLength = rayDir.length();

            rayDirInv = new btVector3();
            for (int i = 0; i < 3; i++) {
                sign[i] = rayDir.get(i) < 0 ? 1 : -1;
                rayDirInv.setValue(
                    Math.abs(rayDir.x()) < 1e-8 ? Double.MAX_VALUE : 1.0 / rayDir.x(),
                    Math.abs(rayDir.y()) < 1e-8 ? Double.MAX_VALUE : 1.0 / rayDir.y(),
                    Math.abs(rayDir.z()) < 1e-8 ? Double.MAX_VALUE : 1.0 / rayDir.z()
                );
            }

            // Sort axes
            ord[0] = 0;
            ord[1] = Math.abs(rayDirInv.x()) >= Math.abs(rayDirInv.y()) ? 0 : 1;
            ord[2] = Math.abs(rayDirInv.y()) >= Math.abs(rayDirInv.z()) ? 1 : 2;
            if (Math.abs(rayDirInv.x()) >= Math.abs(rayDirInv.y())) {
                if (Math.abs(rayDirInv.x()) >= Math.abs(rayDirInv.z())) {
                    ord[0] = 0;
                    ord[1] = Math.abs(rayDirInv.y()) >= Math.abs(rayDirInv.z()) ? 1 : 2;
                    ord[2] = ord[1] == 1 ? 2 : 1;
                }
            } else if (Math.abs(rayDirInv.y()) >= Math.abs(rayDirInv.z())) {
                ord[0] = 1;
                ord[1] = Math.abs(rayDirInv.x()) >= Math.abs(rayDirInv.z()) ? 0 : 2;
                ord[2] = ord[1] == 0 ? 2 : 0;
            } else {
                ord[0] = 2;
                ord[1] = Math.abs(rayDirInv.x()) >= Math.abs(rayDirInv.y()) ? 0 : 1;
                ord[2] = ord[1] == 0 ? 1 : 0;
            }

            reset();
        }

        @Override
        public boolean process(btDbvtBroadphaseProxy proxy0, btDbvtBroadphaseProxy proxy1) {
            m_numChecks++;

            double[] hitFraction = new double[1];
            if (proxy0.rayTest(rayFrom, rayTo, hitFraction)) {
                RayTestResult result = new RayTestResult(proxy0, hitFraction[0]);
                result.calculateHitPoint(rayFrom, rayTo);
                results.add(result);
                m_numPairs++;
            }

            if (proxy1 != null && proxy1 != proxy0) {
                if (proxy1.rayTest(rayFrom, rayTo, hitFraction)) {
                    RayTestResult result = new RayTestResult(proxy1, hitFraction[0]);
                    result.calculateHitPoint(rayFrom, rayTo);
                    results.add(result);
                    m_numPairs++;
                }
            }

            return true;
        }

        /**
         * Sorts results by hit fraction.
         */
        public void sortResults() {
            results.sort((a, b) -> Double.compare(a.hitFraction, b.hitFraction));
        }
    }

    // ========== Utility Methods ==========

    /**
     * Calculates the volume-weighted center of a set of proxies.
     *
     * @param proxies the proxies
     * @param center the output center
     * @return the center
     */
    public static btVector3 calculateVolumeCenter(List<btDbvtBroadphaseProxy> proxies,
                                                  btVector3 center) {
        double totalVolume = 0;
        double weightedX = 0, weightedY = 0, weightedZ = 0;

        for (btDbvtBroadphaseProxy proxy : proxies) {
            double volume = proxy.volume();
            btVector3 proxyCenter = proxy.getCenter();
            weightedX += proxyCenter.x() * volume;
            weightedY += proxyCenter.y() * volume;
            weightedZ += proxyCenter.z() * volume;
            totalVolume += volume;
        }

        if (totalVolume > 0) {
            center.setValue(weightedX / totalVolume, weightedY / totalVolume, weightedZ / totalVolume);
        } else {
            center.setValue(0, 0, 0);
        }

        return center;
    }

    /**
     * Calculates the bounding box of a set of proxies.
     *
     * @param proxies the proxies
     * @param aabbMin the output minimum corner
     * @param aabbMax the output maximum corner
     */
    public static void calculateBounds(List<btDbvtBroadphaseProxy> proxies,
                                       btVector3 aabbMin, btVector3 aabbMax) {
        if (proxies.isEmpty()) {
            aabbMin.setValue(0, 0, 0);
            aabbMax.setValue(0, 0, 0);
            return;
        }

        aabbMin.setValue(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE);
        aabbMax.setValue(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE);

        for (btDbvtBroadphaseProxy proxy : proxies) {
            aabbMin.setValue(
                Math.min(aabbMin.x(), proxy.m_aabbMin.x()),
                Math.min(aabbMin.y(), proxy.m_aabbMin.y()),
                Math.min(aabbMin.z(), proxy.m_aabbMin.z())
            );
            aabbMax.setValue(
                Math.max(aabbMax.x(), proxy.m_aabbMax.x()),
                Math.max(aabbMax.y(), proxy.m_aabbMax.y()),
                Math.max(aabbMax.z(), proxy.m_aabbMax.z())
            );
        }
    }

    /**
     * Filters a list of proxies by type.
     *
     * @param input the input proxies
     * @param type the type to filter for
     * @param output the output list
     */
    public static void filterByType(List<btDbvtBroadphaseProxy> input,
                                     byte type,
                                     List<btDbvtBroadphaseProxy> output) {
        for (btDbvtBroadphaseProxy proxy : input) {
            if (proxy.getType() == type) {
                output.add(proxy);
            }
        }
    }

    /**
     * Calculates the SAH (Surface Area Heuristic) cost for a split.
     *
     * @param left the left AABB
     * @param right the right AABB
     * @param parent the parent AABB
     * @return the SAH cost
     */
    public static double calculateSAHCost(btVector3 leftMin, btVector3 leftMax,
                                           btVector3 rightMin, btVector3 rightMax,
                                           btVector3 parentMin, btVector3 parentMax) {
        double leftArea = btAabbUtil2.aabbSurfaceArea(leftMin, leftMax);
        double rightArea = btAabbUtil2.aabbSurfaceArea(rightMin, rightMax);
        double parentArea = btAabbUtil2.aabbSurfaceArea(parentMin, parentMax);
        return leftArea + rightArea;
    }
}
