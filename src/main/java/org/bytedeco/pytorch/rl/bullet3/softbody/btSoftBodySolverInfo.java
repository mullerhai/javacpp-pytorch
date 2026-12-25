/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java implementation of soft body solver configuration.
 * Reference: bullet3-master/src/SoftBody/btSolveSoftBody.h
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.io.Serializable;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Configuration parameters for the soft body solver.
 *
 * <p>This class provides all tunable parameters that control the
 * numerical solver behavior, including:</p>
 *
 * <ul>
 *   <li><b>Solver iterations</b> - Accuracy vs. performance tradeoff</li>
 *   <li><b>Force parameters</b> - Gravity, drag, wind</li>
 *   <li><b>Collision parameters</b> - Contact handling</li>
 *   <li><b>Performance settings</b> - Parallelization, memory</li>
 * </ul>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * btSoftBodySolver solver = btSoftBodySolver.createDefaultSolver();
 * btSoftBodySolverInfo info = solver.getSolverInfo();
 * 
 * // Faster, less accurate
 * info.m_solverIterations = 5;
 * info.m_sorFactor = 1.3;
 * 
 * // Physics parameters
 * info.m_gravityEnabled = true;
 * info.m_gravity.setValue(0, -9.81, 0);
 * info.m_dragEnabled = true;
 * info.m_dragCoefficient = 0.01;
 * }</pre>
 *
 * <p>Performance tips:</p>
 * <ul>
 *   <li>More iterations = more accurate but slower</li>
 *   <li>Higher SOR factor can speed up convergence</li>
 *   <li>Disabling features you don't need improves performance</li>
 * </ul>
 */
public class btSoftBodySolverInfo implements Serializable {
    private static final long serialVersionUID = 1L;

    // ===== Solver Parameters =====

    /**
     * Number of constraint solver iterations per frame.
     * 
     * <ul>
     *   <li>1-3: Fast, may be unstable</li>
     *   <li>5-10: Balanced (recommended)</li>
     *   <li>20+: Very accurate, slower</li>
     * </ul>
     */
    public int m_solverIterations;

    /**
     * Velocity constraint iterations.
     * Number of iterations for velocity-level constraints.
     */
    public int m_velocityIterations;

    /**
     * Position constraint iterations.
     * Number of iterations for position-level constraints.
     */
    public int m_positionIterations;

    /**
     * SOR (Successive Over-Relaxation) factor [1.0, 2.0].
     * Values > 1.0 can accelerate convergence but may cause instability.
     */
    public double m_sorFactor;

    /**
     * Tolerance for constraint convergence.
     * Solver stops when errors fall below this threshold.
     */
    public double m_tolerance;

    /**
     * Maximum timestep allowed.
     */
    public double m_maxTimeStep;

    // ===== Force Parameters =====

    /**
     * Enable gravity simulation.
     */
    public boolean m_gravityEnabled;

    /**
     * Gravity acceleration vector.
     * Default: (0, -9.81, 0) - Earth gravity
     */
    public btVector3 m_gravity;

    /**
     * Enable drag simulation.
     */
    public boolean m_dragEnabled;

    /**
     * Drag coefficient for aerodynamic drag.
     */
    public double m_dragCoefficient;

    /**
     * Wind velocity for drag calculations.
     */
    public btVector3 m_windVelocity;

    /**
     * Enable lift forces.
     */
    public boolean m_liftEnabled;

    /**
     * Lift coefficient.
     */
    public double m_liftCoefficient;

    // ===== Collision Parameters =====

    /**
     * Enable collision with rigid bodies.
     */
    public boolean m_rigidBodyCollisionEnabled;

    /**
     * Enable self-collision.
     */
    public boolean m_selfCollisionEnabled;

    /**
     * Enable soft body to soft body collision.
     */
    public boolean m_softBodyCollisionEnabled;

    /**
     * Collision margin (distance to trigger collision).
     */
    public double m_collisionMargin;

    /**
     * Contact restitution coefficient.
     */
    public double m_contactRestitution;

    /**
     * Contact friction coefficient.
     */
    public double m_contactFriction;

    /**
     * Contact stiffness.
     */
    public double m_contactStiffness;

    /**
     * Distance threshold for collision detection.
     */
    public double m_contactDistanceThreshold;

    // ===== Cluster Parameters =====

    /**
     * Enable cluster-based collision.
     */
    public boolean m_clusterCollisionEnabled;

    /**
     * Maximum number of clusters per soft body.
     */
    public int m_maxClustersPerBody;

    /**
     * Cluster formation threshold.
     * Relative velocity threshold for cluster splitting.
     */
    public double m_clusterVelocityThreshold;

    /**
     * Cluster mass threshold.
     * Minimum mass for cluster formation.
     */
    public double m_clusterMassThreshold;

    /**
     * Cluster hardness coefficient.
     */
    public double m_clusterHardness;

    /**
     * Cluster damping coefficient.
     */
    public double m_clusterDamping;

    // ===== Performance Parameters =====

    /**
     * Enable multi-threading.
     */
    public boolean m_multiThreadingEnabled;

    /**
     * Number of threads for parallel processing.
     * 0 = auto-detect based on CPU cores.
     */
    public int m_numThreads;

    /**
     * Batch size for parallel processing.
     */
    public int m_batchSize;

    /**
     * Enable SIMD vectorization.
     */
    public boolean m_simdEnabled;

    /**
     * Use hardware acceleration when available.
     */
    public boolean m_hardwareAccelerationEnabled;

    /**
     * Preferred solver type.
     * 0 = CPU, 1 = OpenCL, 2 = CUDA
     */
    public int m_preferredSolver;

    // ===== Timestep Parameters =====

    /**
     * Fixed timestep for simulation.
     * 0 = use variable timestep from frame time.
     */
    public double m_fixedTimeStep;

    /**
     * Use fixed timestep.
     */
    public boolean m_useFixedTimeStep;

    /**
     * Number of sub-steps for stability.
     */
    public int m_numSubSteps;

    /**
     * Time scale factor.
     * 1.0 = real-time, 0.5 = slow motion, 2.0 = fast forward.
     */
    public double m_timeScale;

    // ===== Integration Parameters =====

    /**
     * Integration method.
     * 0 = Verlet, 1 = Implicit Euler, 2 = Semi-implicit Euler, 3 = RK4
     */
    public int m_integrationMethod;

    /**
     * Velocity damping factor.
     */
    public double m_velocityDamping;

    /**
     * Angular velocity damping factor.
     */
    public double m_angularVelocityDamping;

    // ===== Diagnostic Parameters =====

    /**
     * Enable performance profiling.
     */
    public boolean m_profilingEnabled;

    /**
     * Print debug information.
     */
    public boolean m_debugEnabled;

    /**
     * Verbose output level.
     */
    public int m_verboseLevel;

    // ===== Warm Starting =====

    /**
     * Enable warm starting (use previous frame's solution).
     */
    public boolean m_warmStartingEnabled;

    /**
     * Warm starting factor.
     */
    public double m_warmStartingFactor;

    // ===== Split Impulse =====

    /**
     * Enable split impulse for position correction.
     * More stable but slightly slower.
     */
    public boolean m_splitImpulseEnabled;

    /**
     * Split impulse tolerance.
     */
    public double m_splitImpulseTolerance;

    /**
     * Split impulse bias factor.
     */
    public double m_splitImpulseBiasFactor;

    // ===== Default Constructor =====

    /**
     * Create solver info with default values.
     */
    public btSoftBodySolverInfo() {
        setDefaults();
    }

    /**
     * Set all parameters to default values.
     */
    public void setDefaults() {
        // Solver
        m_solverIterations = 10;
        m_velocityIterations = 4;
        m_positionIterations = 1;
        m_sorFactor = 1.0;
        m_tolerance = 1e-6;
        m_maxTimeStep = 0.033; // ~30 FPS minimum

        // Forces
        m_gravityEnabled = true;
        m_gravity = new btVector3(0, -9.81, 0);
        m_dragEnabled = false;
        m_dragCoefficient = 0.01;
        m_windVelocity = new btVector3(0, 0, 0);
        m_liftEnabled = false;
        m_liftCoefficient = 0.0;

        // Collision
        m_rigidBodyCollisionEnabled = true;
        m_selfCollisionEnabled = false;
        m_softBodyCollisionEnabled = true;
        m_collisionMargin = 0.04;
        m_contactRestitution = 0.3;
        m_contactFriction = 0.5;
        m_contactStiffness = 1.0;
        m_contactDistanceThreshold = 0.25;

        // Clusters
        m_clusterCollisionEnabled = false;
        m_maxClustersPerBody = 64;
        m_clusterVelocityThreshold = 1.0;
        m_clusterMassThreshold = 1.0;
        m_clusterHardness = 0.5;
        m_clusterDamping = 0.1;

        // Performance
        m_multiThreadingEnabled = false;
        m_numThreads = 0;
        m_batchSize = 64;
        m_simdEnabled = false;
        m_hardwareAccelerationEnabled = false;
        m_preferredSolver = 0;

        // Timestep
        m_fixedTimeStep = 0.016; // ~60 FPS
        m_useFixedTimeStep = false;
        m_numSubSteps = 1;
        m_timeScale = 1.0;

        // Integration
        m_integrationMethod = 0; // Verlet
        m_velocityDamping = 0.02;
        m_angularVelocityDamping = 0.02;

        // Diagnostics
        m_profilingEnabled = false;
        m_debugEnabled = false;
        m_verboseLevel = 0;

        // Warm starting
        m_warmStartingEnabled = true;
        m_warmStartingFactor = 0.9;

        // Split impulse
        m_splitImpulseEnabled = true;
        m_splitImpulseTolerance = 0.001;
        m_splitImpulseBiasFactor = 0.2;
    }

    // ===== Presets =====

    /**
     * Apply preset for real-time performance.
     */
    public void applyPerformancePreset() {
        m_solverIterations = 5;
        m_sorFactor = 1.2;
        m_multiThreadingEnabled = true;
        m_numThreads = 0; // Auto
        m_useFixedTimeStep = true;
        m_fixedTimeStep = 0.016;
        m_numSubSteps = 1;
        m_selfCollisionEnabled = false;
    }

    /**
     * Apply preset for quality/simulation.
     */
    public void applyQualityPreset() {
        m_solverIterations = 20;
        m_sorFactor = 1.0;
        m_multiThreadingEnabled = true;
        m_numThreads = 0;
        m_useFixedTimeStep = true;
        m_fixedTimeStep = 0.008; // 120 FPS target
        m_numSubSteps = 2;
        m_selfCollisionEnabled = true;
        m_warmStartingEnabled = true;
    }

    /**
     * Apply preset for stability testing.
     */
    public void applyStabilityPreset() {
        m_solverIterations = 30;
        m_sorFactor = 0.8;
        m_multiThreadingEnabled = false;
        m_useFixedTimeStep = true;
        m_fixedTimeStep = 0.004; // 250 FPS target
        m_numSubSteps = 4;
        m_tolerance = 1e-8;
        m_splitImpulseEnabled = true;
        m_warmStartingEnabled = true;
        m_warmStartingFactor = 0.95;
    }

    /**
     * Apply preset for mobile/low-power devices.
     */
    public void applyMobilePreset() {
        m_solverIterations = 3;
        m_sorFactor = 1.3;
        m_multiThreadingEnabled = false;
        m_simdEnabled = false;
        m_hardwareAccelerationEnabled = false;
        m_useFixedTimeStep = true;
        m_fixedTimeStep = 0.033;
        m_numSubSteps = 1;
        m_selfCollisionEnabled = false;
        m_clusterCollisionEnabled = false;
        m_debugEnabled = false;
    }

    /**
     * Apply preset for VR applications.
     */
    public void applyVRPreset() {
        m_solverIterations = 8;
        m_sorFactor = 1.1;
        m_useFixedTimeStep = true;
        m_fixedTimeStep = 0.0111; // ~90 FPS
        m_numSubSteps = 1;
        m_multiThreadingEnabled = true;
        m_hardwareAccelerationEnabled = true;
        m_collisionMargin = 0.02;
        m_selfCollisionEnabled = false;
    }

    // ===== Validation =====

    /**
     * Validate all parameters.
     */
    public boolean isValid() {
        if (m_solverIterations < 1) return false;
        if (m_tolerance < 0) return false;
        if (m_sorFactor < 0.5 || m_sorFactor > 2.0) return false;
        if (m_contactRestitution < 0 || m_contactRestitution > 1) return false;
        if (m_contactFriction < 0 || m_contactFriction > 1) return false;
        if (m_collisionMargin < 0) return false;
        if (m_fixedTimeStep <= 0) return false;
        if (m_numSubSteps < 1) return false;
        if (m_timeScale <= 0) return false;
        return true;
    }

    /**
     * Clamp parameters to valid ranges.
     */
    public void clamp() {
        m_solverIterations = Math.max(1, Math.min(100, m_solverIterations));
        m_velocityIterations = Math.max(1, Math.min(50, m_velocityIterations));
        m_positionIterations = Math.max(0, Math.min(20, m_positionIterations));
        m_sorFactor = Math.max(0.5, Math.min(2.0, m_sorFactor));
        m_tolerance = Math.max(0, m_tolerance);
        m_contactRestitution = Math.max(0, Math.min(1, m_contactRestitution));
        m_contactFriction = Math.max(0, Math.min(1, m_contactFriction));
        m_collisionMargin = Math.max(0, m_collisionMargin);
        m_numSubSteps = Math.max(1, Math.min(10, m_numSubSteps));
        m_timeScale = Math.max(0.01, Math.min(10, m_timeScale));
        m_warmStartingFactor = Math.max(0, Math.min(1, m_warmStartingFactor));
    }

    // ===== Copy Operations =====

    /**
     * Copy parameters from another instance.
     */
    public void copyFrom(btSoftBodySolverInfo other) {
        m_solverIterations = other.m_solverIterations;
        m_velocityIterations = other.m_velocityIterations;
        m_positionIterations = other.m_positionIterations;
        m_sorFactor = other.m_sorFactor;
        m_tolerance = other.m_tolerance;
        m_maxTimeStep = other.m_maxTimeStep;

        m_gravityEnabled = other.m_gravityEnabled;
        m_gravity = other.m_gravity != null ? new btVector3(other.m_gravity) : null;
        m_dragEnabled = other.m_dragEnabled;
        m_dragCoefficient = other.m_dragCoefficient;
        m_windVelocity = other.m_windVelocity != null ? new btVector3(other.m_windVelocity) : null;
        m_liftEnabled = other.m_liftEnabled;
        m_liftCoefficient = other.m_liftCoefficient;

        m_rigidBodyCollisionEnabled = other.m_rigidBodyCollisionEnabled;
        m_selfCollisionEnabled = other.m_selfCollisionEnabled;
        m_softBodyCollisionEnabled = other.m_softBodyCollisionEnabled;
        m_collisionMargin = other.m_collisionMargin;
        m_contactRestitution = other.m_contactRestitution;
        m_contactFriction = other.m_contactFriction;
        m_contactStiffness = other.m_contactStiffness;
        m_contactDistanceThreshold = other.m_contactDistanceThreshold;

        m_clusterCollisionEnabled = other.m_clusterCollisionEnabled;
        m_maxClustersPerBody = other.m_maxClustersPerBody;
        m_clusterVelocityThreshold = other.m_clusterVelocityThreshold;
        m_clusterMassThreshold = other.m_clusterMassThreshold;
        m_clusterHardness = other.m_clusterHardness;
        m_clusterDamping = other.m_clusterDamping;

        m_multiThreadingEnabled = other.m_multiThreadingEnabled;
        m_numThreads = other.m_numThreads;
        m_batchSize = other.m_batchSize;
        m_simdEnabled = other.m_simdEnabled;
        m_hardwareAccelerationEnabled = other.m_hardwareAccelerationEnabled;
        m_preferredSolver = other.m_preferredSolver;

        m_fixedTimeStep = other.m_fixedTimeStep;
        m_useFixedTimeStep = other.m_useFixedTimeStep;
        m_numSubSteps = other.m_numSubSteps;
        m_timeScale = other.m_timeScale;

        m_integrationMethod = other.m_integrationMethod;
        m_velocityDamping = other.m_velocityDamping;
        m_angularVelocityDamping = other.m_angularVelocityDamping;

        m_profilingEnabled = other.m_profilingEnabled;
        m_debugEnabled = other.m_debugEnabled;
        m_verboseLevel = other.m_verboseLevel;

        m_warmStartingEnabled = other.m_warmStartingEnabled;
        m_warmStartingFactor = other.m_warmStartingFactor;

        m_splitImpulseEnabled = other.m_splitImpulseEnabled;
        m_splitImpulseTolerance = other.m_splitImpulseTolerance;
        m_splitImpulseBiasFactor = other.m_splitImpulseBiasFactor;
    }

    /**
     * Create a copy of this configuration.
     */
    public btSoftBodySolverInfo copy() {
        btSoftBodySolverInfo copy = new btSoftBodySolverInfo();
        copy.copyFrom(this);
        return copy;
    }

    // ===== Debug Output =====

    /**
     * Get formatted debug string.
     */
    public String toDebugString() {
        StringBuilder sb = new StringBuilder();
        sb.append("btSoftBodySolverInfo:\n");
        sb.append("  Solver:\n");
        sb.append("    iterations=").append(m_solverIterations).append("\n");
        sb.append("    sorFactor=").append(m_sorFactor).append("\n");
        sb.append("    tolerance=").append(m_tolerance).append("\n");
        sb.append("  Forces:\n");
        sb.append("    gravity=").append(m_gravityEnabled ? "enabled" : "disabled").append("\n");
        if (m_gravity != null) {
            sb.append("    gravityVec=").append(m_gravity).append("\n");
        }
        sb.append("    drag=").append(m_dragEnabled ? "enabled" : "disabled").append("\n");
        sb.append("  Collision:\n");
        sb.append("    rigid=").append(m_rigidBodyCollisionEnabled).append("\n");
        sb.append("    self=").append(m_selfCollisionEnabled).append("\n");
        sb.append("    margin=").append(m_collisionMargin).append("\n");
        sb.append("  Performance:\n");
        sb.append("    threads=").append(m_numThreads).append("\n");
        sb.append("    fixedDt=").append(m_useFixedTimeStep ? m_fixedTimeStep : "variable").append("\n");
        return sb.toString();
    }

    @Override
    public String toString() {
        return "btSoftBodySolverInfo(iterations=" + m_solverIterations +
               ", gravity=" + (m_gravityEnabled ? "on" : "off") +
               ", threads=" + m_numThreads + ")";
    }
}
