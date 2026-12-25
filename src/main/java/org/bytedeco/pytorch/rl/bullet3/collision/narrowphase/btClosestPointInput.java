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

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Input structure for closest point queries in the narrowphase
 * collision pipeline.
 *
 * <p>Closest point queries compute the minimum distance between two
 * collision objects. This structure encapsulates all parameters needed
 * for such queries, including:</p>
 *
 * <ul>
 *   <li>The two collision objects to query</li>
 *   <li>Their current transforms</li>
 *   <li>Configuration flags for the query</li>
 *   <li>Performance and quality settings</li>
 * </ul>
 *
 * <p>Reference: Bullet3's closest point input structures for
 * distance calculations and proximity queries.</p>
 *
 * @see btClosestPointResult
 * @see btCollisionAlgorithm
 */
public final class btClosestPointInput implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Maximum iterations for iterative closest point algorithms */
    public static final int DEFAULT_MAX_ITERATIONS = 100;

    /** Default convergence tolerance for closest point calculations */
    public static final double DEFAULT_CONVERGENCE_TOLERANCE = 1e-6;

    /** First collision object wrapper */
    public btCollisionObjectWrapper m_body0Wrap = null;

    /** Second collision object wrapper */
    public btCollisionObjectWrapper m_body1Wrap = null;

    /** Maximum distance threshold - points beyond this are ignored */
    public double m_maximumDistanceSquared = Double.MAX_VALUE;

    /** Whether to use margin (collision padding) in calculations */
    public boolean m_useMargin = true;

    /** Margin scale factor for the first object */
    public double m_marginA = 0.0;

    /** Margin scale factor for the second object */
    public double m_marginB = 0.0;

    /** Transform for the first object */
    public btTransform m_transformA = new btTransform();

    /** Transform for the second object */
    public btTransform m_transformB = new btTransform();

    /** Query mode flags */
    public int m_queryMode = QueryMode.DEFAULT;

    /** Maximum iterations for iterative algorithms */
    public int m_maxIterations = DEFAULT_MAX_ITERATIONS;

    /** Convergence tolerance for distance calculations */
    public double m_convergenceTolerance = DEFAULT_CONVERGENCE_TOLERANCE;

    /** Expected closest point hint (used for warm starting) */
    public btVector3 m_closestPointHint = new btVector3();

    /** Whether to enable warm starting from previous results */
    public boolean m_enableWarmStarting = true;

    /**
     * Query mode flags for closest point calculations.
     */
    public static class QueryMode {
        /** Default closest point query */
        public static final int DEFAULT = 0;

        /** Use GJK algorithm for convex shapes */
        public static final int USE_GJK = 1;

        /** Use SAT (Separating Axis Theorem) for convex shapes */
        public static final int USE_SAT = 2;

        /** Enable detailed statistics collection */
        public static final int COLLECT_STATISTICS = 4;

        /** Use simplified calculations for performance */
        public static final int FAST_MODE = 8;

        /** Enable iterative refinement */
        public static final int ITERATIVE_REFINEMENT = 16;
    }

    /**
     * Default constructor with identity transforms.
     */
    public btClosestPointInput() {
        setIdentity();
    }

    /**
     * Create input with specified collision objects.
     *
     * @param body0Wrap First collision object wrapper
     * @param body1Wrap Second collision object wrapper
     */
    public btClosestPointInput(btCollisionObjectWrapper body0Wrap,
                                btCollisionObjectWrapper body1Wrap) {
        m_body0Wrap = body0Wrap;
        m_body1Wrap = body1Wrap;
        if (body0Wrap != null) {
            m_transformA.setValue(body0Wrap.getWorldTransform());
        }
        if (body1Wrap != null) {
            m_transformB.setValue(body1Wrap.getWorldTransform());
        }
    }

    /**
     * Set all transforms to identity.
     *
     * @return This input for method chaining
     */
    public btClosestPointInput setIdentity() {
        m_transformA.setIdentity();
        m_transformB.setIdentity();
        return this;
    }

    /**
     * Set the first collision object wrapper.
     *
     * @param body0Wrap The first collision object wrapper
     * @return This input for method chaining
     */
    public btClosestPointInput setBody0Wrap(btCollisionObjectWrapper body0Wrap) {
        m_body0Wrap = body0Wrap;
        if (body0Wrap != null) {
            m_transformA.setValue(body0Wrap.getWorldTransform());
        }
        return this;
    }

    /**
     * Set the second collision object wrapper.
     *
     * @param body1Wrap The second collision object wrapper
     * @return This input for method chaining
     */
    public btClosestPointInput setBody1Wrap(btCollisionObjectWrapper body1Wrap) {
        m_body1Wrap = body1Wrap;
        if (body1Wrap != null) {
            m_transformB.setValue(body1Wrap.getWorldTransform());
        }
        return this;
    }

    /**
     * Set the maximum distance threshold.
     *
     * <p>Points with squared distance exceeding this value will be
     * ignored during closest point calculations.</p>
     *
     * @param maxDistance Maximum distance threshold
     * @return This input for method chaining
     */
    public btClosestPointInput setMaximumDistance(double maxDistance) {
        m_maximumDistanceSquared = maxDistance * maxDistance;
        return this;
    }

    /**
     * Set margins for both objects.
     *
     * @param marginA Margin for the first object
     * @param marginB Margin for the second object
     * @return This input for method chaining
     */
    public btClosestPointInput setMargins(double marginA, double marginB) {
        m_marginA = marginA;
        m_marginB = marginB;
        return this;
    }

    /**
     * Set the query mode flags.
     *
     * @param mode Query mode flags
     * @return This input for method chaining
     */
    public btClosestPointInput setQueryMode(int mode) {
        m_queryMode = mode;
        return this;
    }

    /**
     * Add query mode flags.
     *
     * @param mode Query mode flags to add
     * @return This input for method chaining
     */
    public btClosestPointInput addQueryMode(int mode) {
        m_queryMode |= mode;
        return this;
    }

    /**
     * Check if a specific query mode is enabled.
     *
     * @param mode Query mode flag to check
     * @return true if the mode is enabled
     */
    public boolean hasQueryMode(int mode) {
        return (m_queryMode & mode) != 0;
    }

    /**
     * Set convergence parameters for iterative algorithms.
     *
     * @param maxIterations Maximum iterations
     * @param tolerance Convergence tolerance
     * @return This input for method chaining
     */
    public btClosestPointInput setConvergenceParameters(int maxIterations,
                                                         double tolerance) {
        m_maxIterations = maxIterations;
        m_convergenceTolerance = tolerance;
        return this;
    }

    /**
     * Set the warm starting hint from previous results.
     *
     * @param hint Previous closest point result
     * @return This input for method chaining
     */
    public btClosestPointInput setWarmStartingHint(btVector3 hint) {
        m_closestPointHint.setValue(hint);
        return this;
    }

    /**
     * Enable or disable warm starting.
     *
     * @param enable true to enable warm starting
     * @return This input for method chaining
     */
    public btClosestPointInput enableWarmStarting(boolean enable) {
        m_enableWarmStarting = enable;
        return this;
    }

    /**
     * Get the maximum distance threshold.
     *
     * @return Maximum distance threshold
     */
    public double getMaximumDistance() {
        return Math.sqrt(m_maximumDistanceSquared);
    }

    /**
     * Check if the input is valid for processing.
     *
     * @return true if both body wrappers are set
     */
    public boolean isValid() {
        return m_body0Wrap != null && m_body1Wrap != null;
    }

    /**
     * Create a copy of this input.
     *
     * @return A new btClosestPointInput with the same values
     */
    public btClosestPointInput copy() {
        btClosestPointInput result = new btClosestPointInput();
        result.m_body0Wrap = this.m_body0Wrap;
        result.m_body1Wrap = this.m_body1Wrap;
        result.m_maximumDistanceSquared = this.m_maximumDistanceSquared;
        result.m_useMargin = this.m_useMargin;
        result.m_marginA = this.m_marginA;
        result.m_marginB = this.m_marginB;
        result.m_transformA.setValue(this.m_transformA);
        result.m_transformB.setValue(this.m_transformB);
        result.m_queryMode = this.m_queryMode;
        result.m_maxIterations = this.m_maxIterations;
        result.m_convergenceTolerance = this.m_convergenceTolerance;
        result.m_closestPointHint.setValue(this.m_closestPointHint);
        result.m_enableWarmStarting = this.m_enableWarmStarting;
        return result;
    }

    @Override
    public String toString() {
        return "btClosestPointInput{" +
               "body0Wrap=" + (m_body0Wrap != null ? "set" : "null") +
               ", body1Wrap=" + (m_body1Wrap != null ? "set" : "null") +
               ", maxDistance=" + getMaximumDistance() +
               ", useMargin=" + m_useMargin +
               ", queryMode=" + m_queryMode +
               '}';
    }
}
