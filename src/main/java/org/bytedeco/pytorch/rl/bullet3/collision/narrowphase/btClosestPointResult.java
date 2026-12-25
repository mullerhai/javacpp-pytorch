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

import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Result structure for closest point queries in the narrowphase
 * collision pipeline.
 *
 * <p>Closest point queries compute the minimum distance and closest
 * points between two collision objects. This structure stores the
 * results of such queries.</p>
 *
 * <p>The closest point query is commonly used for:</p>
 *
 * <ul>
 *   <li>Distance field generation</li>
 *   <li>Proximity detection</li>
 *   <li>Collision avoidance in motion planning</li>
 *   <li>Warm starting for iterative collision detection</li>
 *   <li>Force calculation in soft body simulations</li>
 * </ul>
 *
 * <p>Reference: Bullet3's closest point result structures and
 * distance calculation results.</p>
 *
 * @see btClosestPointInput
 * @see btCollisionAlgorithm
 */
public final class btClosestPointResult implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Distance between closest points */
    public double m_distance = Double.MAX_VALUE;

    /** Closest point on object A in world coordinates */
    public final btVector3 m_pointOnA = new btVector3();

    /** Closest point on object B in world coordinates */
    public final btVector3 m_pointOnB = new btVector3();

    /** Vector from pointOnB to pointOnA (pointOnA - pointOnB) */
    public final btVector3 m_normalOnB = new btVector3();

    /** Closest point on object A in local coordinates */
    public final btVector3 m_localPointOnA = new btVector3();

    /** Closest point on object B in local coordinates */
    public final btVector3 m_localPointOnB = new btVector3();

    /** Whether the objects are penetrating (distance < 0) */
    public boolean m_isPenetrating = false;

    /** Collision object A */
    public Object m_collisionObjectA = null;

    /** Collision object B */
    public Object m_collisionObjectB = null;

    /** Part ID on object A */
    public int m_partIdA = -1;

    /** Part ID on object B */
    public int m_partIdB = -1;

    /** Index on object A */
    public int m_indexA = -1;

    /** Index on object B */
    public int m_indexB = -1;

    /** Number of iterations used to compute this result */
    public int m_numIterations = 0;

    /** Computation time in milliseconds (if tracked) */
    public double m_computationTimeMs = 0.0;

    /** Whether this result is valid */
    public boolean m_isValid = false;

    /** Convergence status message (for debugging) */
    public String m_convergenceStatus = "";

    /**
     * Default constructor.
     */
    public btClosestPointResult() {
        reset();
    }

    /**
     * Reset all values to initial state.
     *
     * @return This result for method chaining
     */
    public btClosestPointResult reset() {
        m_distance = Double.MAX_VALUE;
        m_pointOnA.setZero();
        m_pointOnB.setZero();
        m_normalOnB.setZero();
        m_localPointOnA.setZero();
        m_localPointOnB.setZero();
        m_isPenetrating = false;
        m_collisionObjectA = null;
        m_collisionObjectB = null;
        m_partIdA = -1;
        m_partIdB = -1;
        m_indexA = -1;
        m_indexB = -1;
        m_numIterations = 0;
        m_computationTimeMs = 0.0;
        m_isValid = false;
        m_convergenceStatus = "";
        return this;
    }

    /**
     * Check if the objects are separated (non-penetrating).
     *
     * @return true if distance > 0
     */
    public boolean isSeparated() {
        return !m_isPenetrating && m_distance > 0;
    }

    /**
     * Check if the objects are penetrating.
     *
     * @return true if distance <= 0
     */
    public boolean hasPenetration() {
        return m_isPenetrating || m_distance <= 0;
    }

    /**
     * Check if the objects are touching (distance approximately zero).
     *
     * @return true if distance is near zero
     */
    public boolean isTouching() {
        return btScalar.btFuzzyZero(m_distance);
    }

    /**
     * Set the distance.
     *
     * @param distance The distance value
     * @return This result for method chaining
     */
    public btClosestPointResult setDistance(double distance) {
        m_distance = distance;
        m_isPenetrating = distance <= 0;
        return this;
    }

    /**
     * Set the closest point on object A.
     *
     * @param point Closest point coordinates
     * @return This result for method chaining
     */
    public btClosestPointResult setPointOnA(btVector3 point) {
        m_pointOnA.setValue(point);
        return this;
    }

    /**
     * Set the closest point on object B.
     *
     * @param point Closest point coordinates
     * @return This result for method chaining
     */
    public btClosestPointResult setPointOnB(btVector3 point) {
        m_pointOnB.setValue(point);
        return this;
    }

    /**
     * Set both closest points.
     *
     * @param pointOnA Closest point on object A
     * @param pointOnB Closest point on object B
     * @return This result for method chaining
     */
    public btClosestPointResult setClosestPoints(btVector3 pointOnA, btVector3 pointOnB) {
        m_pointOnA.setValue(pointOnA);
        m_pointOnB.setValue(pointOnB);
        return this;
    }

    /**
     * Set the normal on object B.
     *
     * <p>The normal should point from B to A (from pointOnB to pointOnA).</p>
     *
     * @param normal Normal vector (should be normalized)
     * @return This result for method chaining
     */
    public btClosestPointResult setNormalOnB(btVector3 normal) {
        m_normalOnB.setValue(normal);
        return this;
    }

    /**
     * Calculate and set the normal from the closest points.
     *
     * <p>The normal is computed as the normalized vector from pointOnB to pointOnA.</p>
     *
     * @return This result for method chaining
     */
    public btClosestPointResult calculateNormal() {
        btVector3 diff = new btVector3(m_pointOnA).sub(m_pointOnB);
        double len = diff.length();
        if (len > btScalar.SIMD_EPSILON) {
            m_normalOnB.setValue(diff).div(len);
        }
        return this;
    }

    /**
     * Set local space closest points.
     *
     * @param localA Local point on object A
     * @param localB Local point on object B
     * @return This result for method chaining
     */
    public btClosestPointResult setLocalPoints(btVector3 localA, btVector3 localB) {
        m_localPointOnA.setValue(localA);
        m_localPointOnB.setValue(localB);
        return this;
    }

    /**
     * Set the collision objects involved.
     *
     * @param objA First collision object
     * @param objB Second collision object
     * @return This result for method chaining
     */
    public btClosestPointResult setCollisionObjects(Object objA, Object objB) {
        m_collisionObjectA = objA;
        m_collisionObjectB = objB;
        return this;
    }

    /**
     * Set the shape identifiers.
     *
     * @param partIdA Part ID on object A
     * @param indexA  Index on object A
     * @param partIdB Part ID on object B
     * @param indexB  Index on object B
     * @return This result for method chaining
     */
    public btClosestPointResult setIndices(int partIdA, int indexA,
                                            int partIdB, int indexB) {
        m_partIdA = partIdA;
        m_indexA = indexA;
        m_partIdB = partIdB;
        m_indexB = indexB;
        return this;
    }

    /**
     * Set the penetration depth.
     *
     * <p>For penetrating objects, the penetration depth is the
     * negative of the distance.</p>
     *
     * @param depth Penetration depth (should be positive for penetrating)
     * @return This result for method chaining
     */
    public btClosestPointResult setPenetrationDepth(double depth) {
        m_distance = -Math.abs(depth);
        m_isPenetrating = true;
        return this;
    }

    /**
     * Mark the result as valid.
     *
     * @param valid Whether the result is valid
     * @return This result for method chaining
     */
    public btClosestPointResult setValid(boolean valid) {
        m_isValid = valid;
        return this;
    }

    /**
     * Set the convergence status message.
     *
     * @param status Status message
     * @return This result for method chaining
     */
    public btClosestPointResult setConvergenceStatus(String status) {
        m_convergenceStatus = status != null ? status : "";
        return this;
    }

    /**
     * Get the penetration depth.
     *
     * @return Penetration depth, or 0 if separated
     */
    public double getPenetrationDepth() {
        return m_isPenetrating ? -m_distance : 0.0;
    }

    /**
     * Get the contact normal scaled by penetration depth.
     *
     * <p>This is useful for calculating separation vectors
     * needed to resolve penetration.</p>
     *
     * @param out Output vector
     * @return The scaled normal vector
     */
    public btVector3 getSeparationVector(btVector3 out) {
        double penetration = getPenetrationDepth();
        return out.set(m_normalOnB).mul(-penetration);
    }

    /**
     * Take the closest result between this and another.
     *
     * <p>If the other result has a smaller distance, copy its
     * data into this result.</p>
     *
     * @param other The other closest point result
     * @return true if the other result was closer and copied
     */
    public boolean takeClosest(btClosestPointResult other) {
        if (other.m_distance < m_distance) {
            m_distance = other.m_distance;
            m_pointOnA.setValue(other.m_pointOnA);
            m_pointOnB.setValue(other.m_pointOnB);
            m_normalOnB.setValue(other.m_normalOnB);
            m_localPointOnA.setValue(other.m_localPointOnA);
            m_localPointOnB.setValue(other.m_localPointOnB);
            m_isPenetrating = other.m_isPenetrating;
            m_collisionObjectA = other.m_collisionObjectA;
            m_collisionObjectB = other.m_collisionObjectB;
            m_partIdA = other.m_partIdA;
            m_partIdB = other.m_partIdB;
            m_indexA = other.m_indexA;
            m_indexB = other.m_indexB;
            m_numIterations = other.m_numIterations;
            m_isValid = other.m_isValid;
            m_convergenceStatus = other.m_convergenceStatus;
            return true;
        }
        return false;
    }

    /**
     * Create a copy of this result.
     *
     * @return A new btClosestPointResult with the same values
     */
    public btClosestPointResult copy() {
        btClosestPointResult result = new btClosestPointResult();
        result.m_distance = this.m_distance;
        result.m_pointOnA.setValue(this.m_pointOnA);
        result.m_pointOnB.setValue(this.m_pointOnB);
        result.m_normalOnB.setValue(this.m_normalOnB);
        result.m_localPointOnA.setValue(this.m_localPointOnA);
        result.m_localPointOnB.setValue(this.m_localPointOnB);
        result.m_isPenetrating = this.m_isPenetrating;
        result.m_collisionObjectA = this.m_collisionObjectA;
        result.m_collisionObjectB = this.m_collisionObjectB;
        result.m_partIdA = this.m_partIdA;
        result.m_partIdB = this.m_partIdB;
        result.m_indexA = this.m_indexA;
        result.m_indexB = this.m_indexB;
        result.m_numIterations = this.m_numIterations;
        result.m_computationTimeMs = this.m_computationTimeMs;
        result.m_isValid = this.m_isValid;
        result.m_convergenceStatus = this.m_convergenceStatus;
        return result;
    }

    @Override
    public String toString() {
        return "btClosestPointResult{" +
               "distance=" + m_distance +
               ", isPenetrating=" + m_isPenetrating +
               ", pointOnA=" + m_pointOnA +
               ", pointOnB=" + m_pointOnB +
               ", normalOnB=" + m_normalOnB +
               '}';
    }
}
