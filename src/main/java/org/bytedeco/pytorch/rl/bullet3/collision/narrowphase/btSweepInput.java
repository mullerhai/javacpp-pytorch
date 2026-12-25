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
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Input structure for sweep tests in the narrowphase collision
 * pipeline.
 *
 * <p>Sweep tests determine the time of impact (TOI) when one object
 * sweeps through space and potentially collides with another object.
 * This is used for continuous collision detection (CCD) to prevent
 * tunneling at high velocities.</p>
 *
 * <p>The sweep input defines:</p>
 *
 * <ul>
 *   <li>The object being swept (m_sweptBullet0)</li>
 *   <li>The object being tested against (m_sweptBullet1)</li>
 *   <li>The transforms at start and end of sweep</li>
 *   <li>Configuration parameters for the sweep test</li>
 * </ul>
 *
 * <p>Reference: Bullet3's sweep test input structures and
 * continuous collision detection.</p>
 *
 * @see btSweepResults
 * @see btCollisionAlgorithm#calculateTimeOfImpact
 */
public final class btSweepInput implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Default maximum sweep iterations */
    public static final int DEFAULT_MAX_ITERATIONS = 10;

    /** Default convergence tolerance for TOI calculation */
    public static final double DEFAULT_TOLERANCE = 1e-6;

    /** Maximum allowed time of impact */
    public static final double MAX_TIME_OF_IMPACT = 1.0;

    /** Minimum time step for subdivision */
    public static final double MIN_TIME_STEP = 1e-6;

    /** Wrapper for the swept object */
    public Object m_sweptBullet0 = null;

    /** Wrapper for the object being tested against */
    public Object m_sweptBullet1 = null;

    /** Transform of swept object at start of sweep */
    public btTransform m_startTransform0 = new btTransform();

    /** Transform of swept object at end of sweep */
    public btTransform m_endTransform0 = new btTransform();

    /** Transform of object being tested against */
    public btTransform m_transform1 = new btTransform();

    /** Maximum time of impact to search for [0, 1] */
    public double m_maximumTimeOfImpact = 1.0;

    /** Allowed penetration depth for CCD */
    public double m_allowedCcdPenetration = 0.04;

    /** Number of subdivisions for iterative TOI finding */
    public int m_maxIterations = DEFAULT_MAX_ITERATIONS;

    /** Convergence tolerance for TOI calculation */
    public double m_tolerance = DEFAULT_TOLERANCE;

    /** Whether to use margin in sweep calculations */
    public boolean m_useMargin = true;

    /** Margin for the swept object */
    public double m_marginA = 0.0;

    /** Margin for the object being tested against */
    public double m_marginB = 0.0;

    /** Minimum advancement fraction per iteration */
    public double m_minAdvancement = 0.25;

    /** Maximum advancement fraction per iteration */
    public double m_maxAdvancement = 0.8;

    /** Custom callback for early termination */
    public Object m_earlyTerminationCriterion = null;

    /** Whether to collect detailed statistics */
    public boolean m_collectStatistics = false;

    /** Number of iterations performed (set by algorithm) */
    public int m_numIterations = 0;

    /** Whether to use temporal coherence for warm starting */
    public boolean m_useTemporalCoherence = true;

    /** Previous time of impact hint for warm starting */
    public double m_previousTimeOfImpact = 1.0;

    /**
     * Default constructor with identity transforms.
     */
    public btSweepInput() {
        setIdentity();
    }

    /**
     * Create sweep input for two collision object wrappers.
     *
     * @param sweptObject0 The object being swept
     * @param sweptObject1 The object being tested against
     */
    public btSweepInput(Object sweptObject0, Object sweptObject1) {
        m_sweptBullet0 = sweptObject0;
        m_sweptBullet1 = sweptObject1;
        setIdentity();
    }

    /**
     * Set all transforms to identity.
     *
     * @return This input for method chaining
     */
    public btSweepInput setIdentity() {
        m_startTransform0.setIdentity();
        m_endTransform0.setIdentity();
        m_transform1.setIdentity();
        return this;
    }

    /**
     * Set the swept object's start and end transforms.
     *
     * @param startTransform Transform at start of sweep
     * @param endTransform   Transform at end of sweep
     * @return This input for method chaining
     */
    public btSweepInput setSweptTransforms(btTransform startTransform,
                                            btTransform endTransform) {
        m_startTransform0.setValue(startTransform);
        m_endTransform0.setValue(endTransform);
        return this;
    }

    /**
     * Set the swept object's motion directly.
     *
     * <p>This calculates end transform from start transform and motion vector.</p>
     *
     * @param startTransform Starting transform
     * @param motion         Motion vector
     * @return This input for method chaining
     */
    public btSweepInput setSweptMotion(btTransform startTransform,
                                        btVector3 motion) {
        m_startTransform0.setValue(startTransform);
        m_endTransform0.setValue(startTransform);
        m_endTransform0.m_origin.add(motion);
        return this;
    }

    /**
     * Set the transform of the object being tested against.
     *
     * @param transform The static transform
     * @return This input for method chaining
     */
    public btSweepInput setTargetTransform(btTransform transform) {
        m_transform1.setValue(transform);
        return this;
    }

    /**
     * Set the maximum time of impact to search for.
     *
     * @param maxTOI Maximum time of impact [0, 1]
     * @return This input for method chaining
     */
    public btSweepInput setMaximumTimeOfImpact(double maxTOI) {
        m_maximumTimeOfImpact = Math.max(0.0, Math.min(MAX_TIME_OF_IMPACT, maxTOI));
        return this;
    }

    /**
     * Set the allowed CCD penetration depth.
     *
     * @param penetration Allowed penetration depth
     * @return This input for method chaining
     */
    public btSweepInput setAllowedCcdPenetration(double penetration) {
        m_allowedCcdPenetration = Math.max(0.0, penetration);
        return this;
    }

    /**
     * Set the margins for both objects.
     *
     * @param marginA Margin for swept object
     * @param marginB Margin for target object
     * @return This input for method chaining
     */
    public btSweepInput setMargins(double marginA, double marginB) {
        m_marginA = marginA;
        m_marginB = marginB;
        return this;
    }

    /**
     * Set convergence parameters.
     *
     * @param maxIterations Maximum iterations
     * @param tolerance     Convergence tolerance
     * @return This input for method chaining
     */
    public btSweepInput setConvergenceParameters(int maxIterations,
                                                  double tolerance) {
        m_maxIterations = Math.max(1, maxIterations);
        m_tolerance = Math.max(MIN_TIME_STEP, tolerance);
        return this;
    }

    /**
     * Set advancement bounds per iteration.
     *
     * @param minAdvancement Minimum advancement fraction
     * @param maxAdvancement Maximum advancement fraction
     * @return This input for method chaining
     */
    public btSweepInput setAdvancementBounds(double minAdvancement,
                                              double maxAdvancement) {
        m_minAdvancement = Math.max(0.0, Math.min(0.5, minAdvancement));
        m_maxAdvancement = Math.max(m_minAdvancement, Math.min(1.0, maxAdvancement));
        return this;
    }

    /**
     * Set temporal coherence parameters for warm starting.
     *
     * @param previousTOI Previous time of impact
     * @param enable      Whether to enable temporal coherence
     * @return This input for method chaining
     */
    public btSweepInput setTemporalCoherence(double previousTOI, boolean enable) {
        m_previousTimeOfImpact = Math.max(0.0, Math.min(1.0, previousTOI));
        m_useTemporalCoherence = enable;
        return this;
    }

    /**
     * Get the interpolated transform at a given time.
     *
     * @param time Fraction along the sweep [0, 1]
     * @param out  Output transform
     * @return The interpolated transform
     */
    public btTransform getInterpolatedTransform(double time, btTransform out) {
        // Linear interpolation: result = start + time * (end - start)
        double t = Math.max(0.0, Math.min(1.0, time));

        // Interpolate origin
        out.m_origin.set(
            btScalar.btLerp(m_startTransform0.m_origin.x(), m_endTransform0.m_origin.x(), t),
            btScalar.btLerp(m_startTransform0.m_origin.y(), m_endTransform0.m_origin.y(), t),
            btScalar.btLerp(m_startTransform0.m_origin.z(), m_endTransform0.m_origin.z(), t)
        );

        // Interpolate rotation (simplified - assumes small rotations)
        // For full interpolation, use quaternion slerp
        out.m_basis.setValue(m_startTransform0.m_basis);
        // Note: Full rotation interpolation would require quaternion handling

        return out;
    }

    /**
     * Get the swept motion vector.
     *
     * @param out Output vector for the motion
     * @return The motion vector
     */
    public btVector3 getMotionVector(btVector3 out) {
        return out.set(
            m_endTransform0.m_origin.x() - m_startTransform0.m_origin.x(),
            m_endTransform0.m_origin.y() - m_startTransform0.m_origin.y(),
            m_endTransform0.m_origin.z() - m_startTransform0.m_origin.z()
        );
    }

    /**
     * Get the motion magnitude.
     *
     * @return Length of the motion vector
     */
    public double getMotionMagnitude() {
        btVector3 motion = getMotionVector(new btVector3());
        return motion.length();
    }

    /**
     * Get the normalized motion direction.
     *
     * @param out Output vector for the direction
     * @return The normalized direction
     */
    public btVector3 getMotionDirection(btVector3 out) {
        btVector3 motion = getMotionVector(out);
        return motion.normalize();
    }

    /**
     * Calculate time when point on swept object reaches a target.
     *
     * @param localPoint  Point in local space of swept object
     * @param targetPoint Target point in world space
     * @return Time of impact, or 1.0 if no intersection
     */
    public double timeOfImpact(btVector3 localPoint, btVector3 targetPoint) {
        btTransform startWorld = new btTransform();
        startWorld.transform(localPoint, new btVector3());

        btVector3 startPos = startWorld.getOrigin();
        btVector3 toTarget = new btVector3(targetPoint).sub(startPos);
        btVector3 motion = getMotionVector(new btVector3());

        double motionLength = motion.length();
        if (motionLength < MIN_TIME_STEP) {
            return 1.0;
        }

        double projection = toTarget.dot(motion) / motionLength;
        if (projection < 0) {
            return 1.0; // Target is behind start position
        }

        return projection / motionLength;
    }

    /**
     * Get the effective margin for the sweep test.
     *
     * @return Combined effective margin
     */
    public double getEffectiveMargin() {
        return m_marginA + m_marginB;
    }

    /**
     * Check if temporal coherence should be used.
     *
     * @return true if temporal coherence is enabled and valid
     */
    public boolean shouldUseTemporalCoherence() {
        return m_useTemporalCoherence && m_previousTimeOfImpact < 1.0;
    }

    /**
     * Create a copy of this input.
     *
     * @return A new btSweepInput with the same values
     */
    public btSweepInput copy() {
        btSweepInput result = new btSweepInput();
        result.m_sweptBullet0 = this.m_sweptBullet0;
        result.m_sweptBullet1 = this.m_sweptBullet1;
        result.m_startTransform0.setValue(this.m_startTransform0);
        result.m_endTransform0.setValue(this.m_endTransform0);
        result.m_transform1.setValue(this.m_transform1);
        result.m_maximumTimeOfImpact = this.m_maximumTimeOfImpact;
        result.m_allowedCcdPenetration = this.m_allowedCcdPenetration;
        result.m_maxIterations = this.m_maxIterations;
        result.m_tolerance = this.m_tolerance;
        result.m_useMargin = this.m_useMargin;
        result.m_marginA = this.m_marginA;
        result.m_marginB = this.m_marginB;
        result.m_minAdvancement = this.m_minAdvancement;
        result.m_maxAdvancement = this.m_maxAdvancement;
        result.m_earlyTerminationCriterion = this.m_earlyTerminationCriterion;
        result.m_collectStatistics = this.m_collectStatistics;
        result.m_numIterations = this.m_numIterations;
        result.m_useTemporalCoherence = this.m_useTemporalCoherence;
        result.m_previousTimeOfImpact = this.m_previousTimeOfImpact;
        return result;
    }

    @Override
    public String toString() {
        return "btSweepInput{" +
               "maxTOI=" + m_maximumTimeOfImpact +
               ", allowedPenetration=" + m_allowedCcdPenetration +
               ", marginA=" + m_marginA +
               ", marginB=" + m_marginB +
               ", motion=" + getMotionVector(new btVector3()) +
               '}';
    }
}
