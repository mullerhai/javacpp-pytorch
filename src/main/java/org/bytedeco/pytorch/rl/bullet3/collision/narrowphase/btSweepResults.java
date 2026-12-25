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

package org.bytedeco.pytorch.rl.bullet3.collision.narrowphase;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Results structure for sweep tests in the narrowphase collision
 * pipeline.
 *
 * <p>Sweep tests determine when and where two moving objects will
 * collide as one sweeps through space. This is used for continuous
 * collision detection (CCD) to prevent tunneling.</p>
 *
 * <p>Key applications include:</p>
 * <ul>
 *   <li>Time of impact (TOI) calculations for physics simulation</li>
 *   <li>Motion planning collision checking</li>
 *   <li>Ray casting with thickness (capsule sweep)</li>
 *   <li>Prediction of future collisions</li>
 * </ul>
 *
 * <p>Reference: Bullet3's sweep test result structures and
 * continuous collision detection algorithms.</p>
 *
 * @see btSweepInput
 * @see btCollisionAlgorithm#calculateTimeOfImpact
 */
public final class btSweepResults implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Maximum number of hits to store */
    public static final int MAX_HITS = 16;

    /** Hit records stored during sweep */
    private final List<HitRecord> m_hits = new ArrayList<>(MAX_HITS);

    /** Whether any hit was found */
    public boolean m_hasHit = false;

    /** Time of impact (0-1 fraction along sweep) */
    public double m_toi = 1.0;

    /** Hit point in world coordinates */
    public final btVector3 m_hitPoint = new btVector3();

    /** Hit normal at TOI (points from swept object to hit object) */
    public final btVector3 m_hitNormal = new btVector3();

    /** Local hit point on the swept object */
    public final btVector3 m_localPointOnSweptShape = new btVector3();

    /** Local hit point on the hit object */
    public final btVector3 m_localPointOnHitShape = new btVector3();

    /** Collision object that was hit */
    public Object m_hitCollisionObject = null;

    /** Part ID of the hit shape */
    public int m_hitPartId = -1;

    /** Index of the hit shape */
    public int m_hitIndex = -1;

    /** Hit fraction of the swept object */
    public double m_sweptShapeFraction = 1.0;

    /** Whether the sweep should terminate */
    public boolean m_terminateQuery = false;

    /** Closest distance between objects at TOI */
    public double m_closestDistance = Double.MAX_VALUE;

    /** Friction coefficient at hit point */
    public double m_friction = 0.5;

    /** Restitution coefficient at hit point */
    public double m_restitution = 0.0;

    /**
     * Individual hit record within sweep results.
     */
    public static final class HitRecord implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Time of impact fraction */
        public double toi = 1.0;

        /** Hit point in world space */
        public final btVector3 hitPoint = new btVector3();

        /** Hit normal in world space */
        public final btVector3 hitNormal = new btVector3();

        /** Collision object hit */
        public Object collisionObject = null;

        /** Part ID of hit shape */
        public int partId = -1;

        /** Index of hit shape */
        public int index = -1;

        /** Local hit point on swept shape */
        public final btVector3 localPointSwept = new btVector3();

        /** Local hit point on hit shape */
        public final btVector3 localPointHit = new btVector3();

        public HitRecord() {
        }

        public HitRecord(double toi, btVector3 hitPoint, btVector3 hitNormal,
                         Object collisionObject, int partId, int index) {
            this.toi = toi;
            this.hitPoint.setValue(hitPoint);
            this.hitNormal.setValue(hitNormal);
            this.collisionObject = collisionObject;
            this.partId = partId;
            this.index = index;
        }

        /**
         * Copy data from another hit record.
         */
        public void setFrom(HitRecord other) {
            toi = other.toi;
            hitPoint.setValue(other.hitPoint);
            hitNormal.setValue(other.hitNormal);
            collisionObject = other.collisionObject;
            partId = other.partId;
            index = other.index;
            localPointSwept.setValue(other.localPointSwept);
            localPointHit.setValue(other.localPointHit);
        }
    }

    /**
     * Default constructor.
     */
    public btSweepResults() {
        reset();
    }

    /**
     * Reset all results to initial state.
     *
     * @return This results for method chaining
     */
    public btSweepResults reset() {
        m_hasHit = false;
        m_toi = 1.0;
        m_hitPoint.setZero();
        m_hitNormal.setZero();
        m_localPointOnSweptShape.setZero();
        m_localPointOnHitShape.setZero();
        m_hitCollisionObject = null;
        m_hitPartId = -1;
        m_hitIndex = -1;
        m_sweptShapeFraction = 1.0;
        m_terminateQuery = false;
        m_closestDistance = Double.MAX_VALUE;
        m_friction = 0.5;
        m_restitution = 0.0;
        m_hits.clear();
        return this;
    }

    /**
     * Record a hit during sweep.
     *
     * @param record The hit record to add
     * @return true if the hit was added
     */
    public boolean addHit(HitRecord record) {
        if (m_hits.size() < MAX_HITS) {
            m_hits.add(record);
            return true;
        }
        // If at capacity, replace the furthest hit if this one is closer
        int furthestIndex = -1;
        double maxToi = -1.0;
        for (int i = 0; i < m_hits.size(); i++) {
            if (m_hits.get(i).toi > maxToi) {
                maxToi = m_hits.get(i).toi;
                furthestIndex = i;
            }
        }
        if (record.toi < maxToi) {
            m_hits.set(furthestIndex, record);
            return true;
        }
        return false;
    }

    /**
     * Record a hit with specified parameters.
     *
     * @param toi             Time of impact fraction
     * @param hitPoint        Hit point in world space
     * @param hitNormal       Hit normal in world space
     * @param collisionObject Hit collision object
     * @param partId          Part ID of hit shape
     * @param index           Index of hit shape
     * @return true if the hit was added
     */
    public boolean addHit(double toi, btVector3 hitPoint, btVector3 hitNormal,
                          Object collisionObject, int partId, int index) {
        HitRecord record = new HitRecord(toi, hitPoint, hitNormal,
                                         collisionObject, partId, index);
        return addHit(record);
    }

    /**
     * Get the number of hits recorded.
     *
     * @return Number of hit records
     */
    public int getNumHits() {
        return m_hits.size();
    }

    /**
     * Get a hit record by index.
     *
     * @param index Hit record index
     * @return The hit record, or null if index is out of range
     */
    public HitRecord getHit(int index) {
        if (index >= 0 && index < m_hits.size()) {
            return m_hits.get(index);
        }
        return null;
    }

    /**
     * Get all recorded hits.
     *
     * @return List of hit records
     */
    public List<HitRecord> getHits() {
        return new ArrayList<>(m_hits);
    }

    /**
     * Clear all recorded hits but keep other result data.
     *
     * @return This results for method chaining
     */
    public btSweepResults clearHits() {
        m_hits.clear();
        return this;
    }

    /**
     * Update the primary hit data from a hit record.
     *
     * <p>This copies the closest hit's data to the main result fields.</p>
     *
     * @param record The hit record to apply
     */
    public void applyHitRecord(HitRecord record) {
        m_toi = record.toi;
        m_hitPoint.setValue(record.hitPoint);
        m_hitNormal.setValue(record.hitNormal);
        m_hitCollisionObject = record.collisionObject;
        m_hitPartId = record.partId;
        m_hitIndex = record.index;
        m_localPointOnSweptShape.setValue(record.localPointSwept);
        m_localPointOnHitShape.setValue(record.localPointHit);
        m_hasHit = true;
    }

    /**
     * Take the closest hit and update primary result data.
     *
     * <p>After calling this, the main result fields will contain
     * data from the closest hit in the hit list.</p>
     *
     * @return true if there was a hit to apply
     */
    public boolean applyClosestHit() {
        if (m_hits.isEmpty()) {
            return false;
        }

        HitRecord closest = m_hits.get(0);
        for (HitRecord hit : m_hits) {
            if (hit.toi < closest.toi) {
                closest = hit;
            }
        }

        applyHitRecord(closest);
        return true;
    }

    /**
     * Set the time of impact.
     *
     * @param toi Time of impact fraction [0, 1]
     * @return This results for method chaining
     */
    public btSweepResults setTimeOfImpact(double toi) {
        m_toi = Math.max(0.0, Math.min(1.0, toi));
        if (m_toi < 1.0) {
            m_hasHit = true;
        }
        return this;
    }

    /**
     * Set the hit point.
     *
     * @param point Hit point coordinates
     * @return This results for method chaining
     */
    public btSweepResults setHitPoint(btVector3 point) {
        m_hitPoint.setValue(point);
        return this;
    }

    /**
     * Set the hit normal.
     *
     * @param normal Hit normal (should be normalized)
     * @return This results for method chaining
     */
    public btSweepResults setHitNormal(btVector3 normal) {
        m_hitNormal.setValue(normal);
        return this;
    }

    /**
     * Set the hit collision object.
     *
     * @param collisionObject The collision object that was hit
     * @return This results for method chaining
     */
    public btSweepResults setHitCollisionObject(Object collisionObject) {
        m_hitCollisionObject = collisionObject;
        return this;
    }

    /**
     * Set the sweep shape fraction.
     *
     * @param fraction Fraction along the swept path
     * @return This results for method chaining
     */
    public btSweepResults setSweptShapeFraction(double fraction) {
        m_sweptShapeFraction = Math.max(0.0, Math.min(1.0, fraction));
        return this;
    }

    /**
     * Request early termination of the sweep query.
     *
     * @return This results for method chaining
     */
    public btSweepResults terminate() {
        m_terminateQuery = true;
        return this;
    }

    /**
     * Check if termination was requested.
     *
     * @return true if terminate() was called
     */
    public boolean isTerminated() {
        return m_terminateQuery;
    }

    /**
     * Calculate world-space hit point from local hit point and transform.
     *
     * @param transform World transform at TOI
     * @param localPoint Local hit point
     * @return World-space hit point
     */
    public static btVector3 worldFromLocal(btTransform transform, btVector3 localPoint) {
        return transform.transform(localPoint);
    }

    /**
     * Calculate local-space hit point from world hit point and transform.
     *
     * @param transform World transform at TOI
     * @param worldPoint World hit point
     * @return Local-space hit point
     */
    public static btVector3 localFromWorld(btTransform transform, btVector3 worldPoint) {
        return transform.invXform(worldPoint);
    }

    @Override
    public String toString() {
        return "btSweepResults{" +
               "hasHit=" + m_hasHit +
               ", toi=" + m_toi +
               ", hitPoint=" + m_hitPoint +
               ", hitNormal=" + m_hitNormal +
               ", numHits=" + m_hits.size() +
               '}';
    }
}
