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

/**
 * Package-level constants and configuration for the narrowphase
 * collision detection pipeline.
 *
 * <p>This class defines tuning parameters, limits, and configuration
 * values used throughout the narrowphase collision detection system.</p>
 *
 * <p>Key areas of configuration:</p>
 *
 * <ul>
 *   <li>Algorithm iteration limits and convergence criteria</li>
 *   <li>Contact manifold management parameters</li>
 *   <li>Performance optimization thresholds</li>
 *   <li>Debugging and validation settings</li>
 * </ul>
 *
 * <p>Reference: Bullet3's narrowphase configuration and tuning parameters.</p>
 *
 * @see btCollisionAlgorithm
 * @see btPersistentManifold
 */
public final class btNarrowphaseConfig {

    /** Private constructor to prevent instantiation */
    private btNarrowphaseConfig() {
    }

    // ===== Algorithm Limits =====

    /** Maximum iterations for GJK algorithm */
    public static final int GJK_MAX_ITERATIONS = 64;

    /** Maximum iterations for EPA algorithm */
    public static final int EPA_MAX_ITERATIONS = 64;

    /** Maximum iterations for closest point calculation */
    public static final int CLOSEST_POINT_MAX_ITERATIONS = 100;

    /** Maximum iterations for sweep test TOI calculation */
    public static final int SWEEP_MAX_ITERATIONS = 10;

    /** Maximum iterations for SAT collision detection */
    public static final int SAT_MAX_ITERATIONS = 64;

    // ===== Convergence Criteria =====

    /** GJK convergence tolerance */
    public static final double GJK_CONVERGENCE_TOLERANCE = 1e-6;

    /** EPA convergence tolerance */
    public static final double EPA_CONVERGENCE_TOLERANCE = 1e-6;

    /** Closest point convergence tolerance */
    public static final double CLOSEST_POINT_TOLERANCE = 1e-6;

    /** Sweep test convergence tolerance */
    public static final double SWEEP_TOLERANCE = 1e-6;

    // ===== Contact Manifold Parameters =====

    /** Maximum contact points per manifold */
    public static final int MAX_CONTACT_POINTS_PER_MANIFOLD = 4;

    /** Default contact breaking threshold */
    public static final double DEFAULT_CONTACT_BREAKING_THRESHOLD = 0.02;

    /** Default contact processing threshold */
    public static final double DEFAULT_CONTACT_PROCESSING_THRESHOLD = 0.02;

    /** Minimum contact distance to be considered touching */
    public static final double MIN_CONTACT_DISTANCE = 1e-5;

    /** Contact distance threshold for initialization */
    public static final double CONTACT_DISTANCE_THRESHOLD = 0.01;

    // ===== Penetration Parameters =====

    /** Default allowed penetration depth */
    public static final double DEFAULT_ALLOWED_PENETRATION = 0.04;

    /** Maximum allowed penetration depth */
    public static final double MAX_ALLOWED_PENETRATION = 0.5;

    /** Minimum allowed penetration depth for early exit */
    public static final double MIN_ALLOWED_PENETRATION = 1e-8;

    /** Default contact margin for solver */
    public static final double DEFAULT_CONTACT_MARGIN = 0.02;

    // ===== Performance Parameters =====

    /** Minimum object motion to require CCD */
    public static final double MIN_CCD_MOTION = 0.001;

    /** Maximum time of impact to search for */
    public static final double MAX_TIME_OF_IMPACT = 1.0;

    /** Minimum time step for subdivision */
    public static final double MIN_TIME_STEP = 1e-6;

    /** Fraction of time step to advance minimum per iteration */
    public static final double MIN_ADVANCEMENT_FRACTION = 0.25;

    /** Fraction of time step to advance maximum per iteration */
    public static final double MAX_ADVANCEMENT_FRACTION = 0.8;

    // ===== Debugging and Validation =====

    /** Enable narrowphase debugging output */
    public static final boolean ENABLE_DEBUG_OUTPUT = false;

    /** Enable algorithm statistics collection */
    public static final boolean COLLECT_STATISTICS = false;

    /** Enable validation of collision results */
    public static final boolean VALIDATE_RESULTS = false;

    /** Verbose level for debugging (0 = none, 1 = errors, 2 = info, 3 = debug) */
    public static final int VERBOSE_LEVEL = 0;

    // ===== SIMD and Optimization =====

    /** Enable SIMD optimizations where available */
    public static final boolean ENABLE_SIMD = true;

    /** Enable warm starting for iterative algorithms */
    public static final boolean ENABLE_WARM_STARTING = true;

    /** Enable temporal coherence for sweep tests */
    public static final boolean ENABLE_TEMPORAL_COHERENCE = true;

    /** Cache size for algorithm data (in elements) */
    public static final int CACHE_SIZE = 256;

    // ===== Helper Methods =====

    /**
     * Check if debugging is enabled.
     *
     * @return true if debug output is enabled
     */
    public static boolean isDebugEnabled() {
        return ENABLE_DEBUG_OUTPUT || VERBOSE_LEVEL > 0;
    }

    /**
     * Check if statistics collection is enabled.
     *
     * @return true if statistics are being collected
     */
    public static boolean isStatisticsEnabled() {
        return COLLECT_STATISTICS || VERBOSE_LEVEL >= 2;
    }

    /**
     * Check if result validation is enabled.
     *
     * @return true if results should be validated
     */
    public static boolean isValidationEnabled() {
        return VALIDATE_RESULTS || VERBOSE_LEVEL >= 3;
    }

    /**
     * Get the effective GJK maximum iterations based on mode.
     *
     * @param fastMode Whether to use reduced iterations
     * @return Maximum iterations for GJK
     */
    public static int getGjkMaxIterations(boolean fastMode) {
        return fastMode ? GJK_MAX_ITERATIONS / 2 : GJK_MAX_ITERATIONS;
    }

    /**
     * Get the effective sweep maximum iterations based on mode.
     *
     * @param fastMode Whether to use reduced iterations
     * @return Maximum iterations for sweep
     */
    public static int getSweepMaxIterations(boolean fastMode) {
        return fastMode ? SWEEP_MAX_ITERATIONS / 2 : SWEEP_MAX_ITERATIONS;
    }
}
