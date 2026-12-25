/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java implementation of soft body configuration parameters.
 * Reference: bullet3-master/src/SoftBody/btSoftBody.h (Config struct)
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.io.Serializable;

/**
 * Configuration parameters for soft body simulation.
 *
 * <p>This class holds all tunable parameters that control the behavior
 * of a soft body simulation, including:</p>
 *
 * <ul>
 *   <li><b>Stiffness coefficients</b> - Control how much the soft body
 *       resists deformation</li>
 *   <li><b>Damping coefficients</b> - Control energy dissipation</li>
 *   <li><b>Pressure settings</b> - For inflatable/volumetric bodies</li>
 *   <li><b>Pose matching</b> - For shape preservation</li>
 *   <li><b>Collision parameters</b> - For contact handling</li>
 *   <li><b>Cluster settings</b> - For rigid-soft interactions</li>
 * </ul>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * btSoftBody body = btSoftBodyHelpers.CreateCloth(...);
 * 
 * // Stiff, low-damping cloth
 * body.m_cfg.m_kST = 0.9;
 * body.m_cfg.m_damping = 0.01;
 * 
 * // Inflatable balloon
 * body.m_cfg.m_pressure = 500.0;
 * body.m_cfg.m_kPR = 1.0;
 * }</pre>
 *
 * <p>Default values are tuned for stable simulation with reasonable
 * physical behavior. Adjustments may be needed for specific use cases.</p>
 */
public class btSoftBodyConfigData implements Serializable {
    private static final long serialVersionUID = 1L;

    // ===== Stiffness Parameters =====

    /**
     * Scalars/stiffness coefficient [0, 1].
     * Controls overall stiffness of the soft body.
     * 
     * <ul>
     *   <li>0.0 = Very soft, easily deformable</li>
     *   <li>0.5 = Moderate stiffness</li>
     *   <li>1.0 = Maximum stiffness (nearly rigid)</li>
     * </ul>
     */
    public double m_kST;

    /**
     * Volume stiffness coefficient [0, 1].
     * Controls resistance to volume change for inflatable bodies.
     */
    public double m_kVC;

    /**
     * Volume stiffness (alternative parameter).
     */
    public double m_kVST;

    /**
     * Imitation stiffness coefficient [0, 1].
     * How much to match an imitation model.
     */
    public double m_ist;

    /**
     * Shape hardness coefficient [0, 1].
     * Controls resistance to shape deformation.
     */
    public double m_kSH;

    /**
     * Area stiffness coefficient [0, 1].
     * Controls resistance to face area change.
     */
    public double m_kAST;

    /**
     * Volume hardness coefficient [0, 1].
     * Controls resistance to volume deformation.
     */
    public double m_kVHN;

    /**
     * Volume softness coefficient [0, 1].
     * Inverse of volume hardness.
     */
    public double m_kVSM;

    // ===== Damping Parameters =====

    /**
     * Linear damping coefficient [0, 1].
     * Fraction of velocity lost per second.
     * 
     * <p>Effective damping per step: 1.0 - dt * m_damping</p>
     */
    public double m_damping;

    /**
     * Drag force coefficient.
     * Used for aerodynamic drag calculation.
     */
    public double m_kDF;

    /**
     * Drag coefficient (alternative).
     */
    public double m_kDR;

    /**
     * Angular damping coefficient.
     * For rotational motion damping.
     */
    public double m_kAD;

    /**
     * Drag margin.
     * Margin for drag force calculations.
     */
    public double m_dragMargin;

    /**
     * Angular drag coefficient.
     */
    public double m_kADR;

    // ===== Pressure Parameters =====

    /**
     * Pressure coefficient.
     * Internal pressure for inflatable bodies.
     * 
     * <p>Higher values create more inflated/rigid appearance.
     * Used with gas equation: P = k * (1/V - 1/V_rest)</p>
     */
    public double m_pressure;

    /**
     * Pressure coefficient (alternative parameter).
     */
    public double m_kPR;

    /**
     * Volume preservation coefficient [0, 1].
     * How strongly to preserve volume.
     */
    public double m_volumeConservation;

    /**
     * Pressure frequency.
     * For dynamic pressure adjustment.
     */
    public double m_pressureFrequency;

    // ===== Pose Matching =====

    /**
     * Pose matching coefficient [0, 1].
     * How strongly to match the original pose.
     * 
     * <p>Higher values make the body return to its original shape
     * more strongly after deformation.</p>
     */
    public double m_kMT;

    /**
     * Pose matching time scale.
     * Controls speed of pose restoration.
     */
    public double m_timeScale;

    /**
     * Pose matching scale (alternative).
     */
    public double m_poseMatchingScale;

    /**
     * Pose mass coefficient.
     * Mass used in pose matching calculations.
     */
    public double m_poseMass;

    /**
     * Pose stiffness coefficient.
     */
    public double m_poseStiffness;

    /**
     * Pose damping coefficient.
     */
    public double m_poseDamping;

    // ===== Aerodynamic/Lift Forces =====

    /**
     * Lift coefficient.
     * For aerodynamic lift forces.
     */
    public double m_kLF;

    /**
     * Fluid density for drag calculations.
     */
    public double m_fluidDensity;

    // ===== Collision Parameters =====

    /**
     * Rigid contact hardness.
     * How hard contacts are with rigid bodies.
     */
    public double m_kCHR;

    /**
     * Kinetic contact hardness.
     * Contact hardness with moving objects.
     */
    public double m_kKHR;

    /**
     * Soft contact hardness.
     * Contact hardness with soft bodies.
     */
    public double m_kSHR;

    /**
     * Soft/rigid contact hardness.
     */
    public double m_kSKHR;

    /**
     * Contact restitution coefficient [0, 1].
     * Bounciness of contacts.
     */
    public double m_contactRestitution;

    /**
     * Contact friction coefficient.
     * Friction in contacts.
     */
    public double m_contactFriction;

    /**
     * Contact distance threshold.
     * Distance at which contacts are detected.
     */
    public double m_contactDistanceThreshold;

    /**
     * Contact cluster coefficient.
     * Controls clustering behavior in contacts.
     */
    public double m_contactClusterCoefficient;

    // ===== Cluster Parameters =====

    /**
     * Cluster hardness coefficient.
     * Hardness of clustered regions.
     */
    public double m_clusterHardness;

    /**
     * Cluster damping coefficient.
     */
    public double m_clusterDamping;

    /**
     * Cluster count limit.
     * Maximum number of clusters.
     */
    public int m_clusterCountLimit;

    /**
     * Cluster mass threshold.
     * Minimum mass for cluster formation.
     */
    public double m_clusterMassThreshold;

    /**
     * Cluster velocity threshold.
     */
    public double m_clusterVelocityThreshold;

    // ===== Shape Matching =====

    /**
     * Shape matching coefficient.
     */
    public double m_shapeRestMatchingCoefficient;

    /**
     * Shape stiffness coefficient.
     */
    public double m_shapeStiffnessCoefficient;

    /**
     * Shape damping coefficient.
     */
    public double m_shapeDampingCoefficient;

    // ===== Simulation Quality =====

    /**
     * Maximum number of constraint solver iterations.
     * More iterations = more accurate but slower.
     */
    public int m_solverIterations;

    /**
     * Time scale factor.
     * Scales the simulation time step.
     */
    public double m_timeScaleFactor;

    /**
     * Velocity threshold for sleep.
     * Below this velocity, object may sleep.
     */
    public double m_sleepVelocityThreshold;

    /**
     * Sleep time threshold.
     * Time to wait before sleeping.
     */
    public double m_sleepTimeThreshold;

    // ===== Volume/Link Management =====

    /**
     * Maximum number of volume links.
     */
    public int m_maxVolumeLinks;

    /**
     * Volume margin level.
     */
    public double m_volumeMarginLevel;

    /**
     * Hardware volume threshold.
     * Volume above which hardware acceleration is used.
     */
    public double m_volumeHardwareThreshold;

    /**
     * Hardware area threshold.
     * Area above which hardware acceleration is used.
     */
    public double m_areaHardwareThreshold;

    /**
     * Maximum area for links.
     */
    public double m_maxAreaForLinks;

    // ===== Material-specific Parameters =====

    /**
     * Hardness coefficient [0, 1].
     * General hardness control.
     */
    public double m_hardness;

    /**
     * Softness coefficient [0, 1].
     * General softness control (inverse of hardness).
     */
    public double m_softness;

    /**
     * Rigid hardness coefficient.
     */
    public double m_rigidHardness;

    /**
     * Soft hardness coefficient.
     */
    public double m_softHardness;

    /**
     * Rigid softness coefficient.
     */
    public double m_rigidSoftness;

    /**
     * Soft softness coefficient.
     */
    public double m_softSoftness;

    /**
     * Split threshold for clustering.
     */
    public double m_splitThreshold;

    // ===== Density/Mass Parameters =====

    /**
     * Density threshold.
     * Minimum density for simulation.
     */
    public double m_densityThreshold;

    /**
     * Density fold threshold.
     */
    public double m_densityFoldThreshold;

    /**
     * Density scale factor.
     */
    public double m_densityScale;

    /**
     * Mass threshold.
     * Minimum mass for nodes.
     */
    public double m_massThreshold;

    /**
     * Inverse mass scale.
     */
    public double m_inverseMassScale;

    // ===== Scale Parameters =====

    /**
     * Scale factor for the soft body.
     */
    public double m_scale;

    /**
     * Frame scale factor.
     */
    public double m_frameScale;

    // ===== Default Constructor =====

    /**
     * Create configuration with default values.
     * 
     * <p>Default values are tuned for stable, physically reasonable
     * simulation of cloth-like materials.</p>
     */
    public btSoftBodyConfigData() {
        setDefaults();
    }

    /**
     * Set all parameters to default values.
     */
    public void setDefaults() {
        // Stiffness
        m_kST = 0.5;
        m_kVC = 0.0;
        m_kVST = 0.0;
        m_ist = 0.0;
        m_kSH = 0.5;
        m_kAST = 0.0;
        m_kVHN = 0.5;
        m_kVSM = 0.0;

        // Damping
        m_damping = 0.02;
        m_kDF = 0.1;
        m_kDR = 0.0;
        m_kAD = 0.1;
        m_dragMargin = 0.25;
        m_kADR = 0.0;

        // Pressure
        m_pressure = 0.0;
        m_kPR = 0.0;
        m_volumeConservation = 0.5;
        m_pressureFrequency = 0.0;

        // Pose matching
        m_kMT = 0.0;
        m_timeScale = 1.0;
        m_poseMatchingScale = 0.0;
        m_poseMass = 1.0;
        m_poseStiffness = 0.5;
        m_poseDamping = 0.0;

        // Aerodynamics
        m_kLF = 0.0;
        m_fluidDensity = 0.0;

        // Collision
        m_kCHR = 1.0;
        m_kKHR = 0.1;
        m_kSHR = 1.0;
        m_kSKHR = 0.5;
        m_contactRestitution = 0.3;
        m_contactFriction = 0.5;
        m_contactDistanceThreshold = 0.25;
        m_contactClusterCoefficient = 0.5;

        // Clusters
        m_clusterHardness = 0.5;
        m_clusterDamping = 0.1;
        m_clusterCountLimit = 64;
        m_clusterMassThreshold = 1.0;
        m_clusterVelocityThreshold = 0.1;

        // Shape matching
        m_shapeRestMatchingCoefficient = 0.0;
        m_shapeStiffnessCoefficient = 0.5;
        m_shapeDampingCoefficient = 0.1;

        // Simulation
        m_solverIterations = 10;
        m_timeScaleFactor = 1.0;
        m_sleepVelocityThreshold = 0.1;
        m_sleepTimeThreshold = 1.0;

        // Volume/links
        m_maxVolumeLinks = 1000;
        m_volumeMarginLevel = 0.0;
        m_volumeHardwareThreshold = 10000;
        m_areaHardwareThreshold = 1000;
        m_maxAreaForLinks = 100;

        // Material
        m_hardness = 0.5;
        m_softness = 0.5;
        m_rigidHardness = 1.0;
        m_softHardness = 0.5;
        m_rigidSoftness = 0.5;
        m_softSoftness = 1.0;
        m_splitThreshold = 0.25;

        // Density/mass
        m_densityThreshold = 0.001;
        m_densityFoldThreshold = 0.01;
        m_densityScale = 1.0;
        m_massThreshold = 0.001;
        m_inverseMassScale = 1.0;

        // Scale
        m_scale = 1.0;
        m_frameScale = 1.0;
    }

    // ===== Preset Configurations =====

    /**
     * Apply configuration preset for rope/chain simulation.
     */
    public void applyRopePreset() {
        setDefaults();
        m_kST = 0.9;
        m_damping = 0.01;
        m_kDF = 0.05;
        m_kMT = 0.0;
        m_pressure = 0.0;
    }

    /**
     * Apply configuration preset for cloth simulation.
     */
    public void applyClothPreset() {
        setDefaults();
        m_kST = 0.5;
        m_damping = 0.02;
        m_kDF = 0.2;
        m_kAST = 0.5;
        m_kMT = 0.3;
        m_contactFriction = 0.3;
    }

    /**
     * Apply configuration preset for soft ball/balloon.
     */
    public void applyBallPreset(double pressure) {
        setDefaults();
        m_kST = 0.8;
        m_damping = 0.01;
        m_pressure = pressure;
        m_kPR = pressure;
        m_kVC = 0.5;
        m_volumeConservation = 0.5;
        m_contactRestitution = 0.5;
    }

    /**
     * Apply configuration preset for rubber-like material.
     */
    public void applyRubberPreset() {
        setDefaults();
        m_kST = 1.0;
        m_kVC = 0.9;
        m_damping = 0.01;
        m_kDF = 0.1;
        m_contactRestitution = 0.7;
    }

    /**
     * Apply configuration preset for gelatinous material.
     */
    public void applyGelPreset() {
        setDefaults();
        m_kST = 0.3;
        m_kVC = 0.8;
        m_damping = 0.05;
        m_kDF = 0.3;
        m_pressure = 50.0;
        m_kPR = 50.0;
    }

    /**
     * Apply configuration preset for meat-like material.
     */
    public void applyMeatPreset() {
        setDefaults();
        m_kST = 0.4;
        m_kVC = 0.7;
        m_damping = 0.08;
        m_kDF = 0.25;
        m_kMT = 0.2;
        m_contactRestitution = 0.3;
    }

    // ===== Utility Methods =====

    /**
     * Copy configuration from another instance.
     */
    public void copyFrom(btSoftBodyConfigData other) {
        m_kST = other.m_kST;
        m_kVC = other.m_kVC;
        m_kVST = other.m_kVST;
        m_ist = other.m_ist;
        m_kSH = other.m_kSH;
        m_kAST = other.m_kAST;
        m_kVHN = other.m_kVHN;
        m_kVSM = other.m_kVSM;

        m_damping = other.m_damping;
        m_kDF = other.m_kDF;
        m_kDR = other.m_kDR;
        m_kAD = other.m_kAD;
        m_dragMargin = other.m_dragMargin;
        m_kADR = other.m_kADR;

        m_pressure = other.m_pressure;
        m_kPR = other.m_kPR;
        m_volumeConservation = other.m_volumeConservation;
        m_pressureFrequency = other.m_pressureFrequency;

        m_kMT = other.m_kMT;
        m_timeScale = other.m_timeScale;
        m_poseMatchingScale = other.m_poseMatchingScale;
        m_poseMass = other.m_poseMass;
        m_poseStiffness = other.m_poseStiffness;
        m_poseDamping = other.m_poseDamping;

        m_kLF = other.m_kLF;
        m_fluidDensity = other.m_fluidDensity;

        m_kCHR = other.m_kCHR;
        m_kKHR = other.m_kKHR;
        m_kSHR = other.m_kSHR;
        m_kSKHR = other.m_kSKHR;
        m_contactRestitution = other.m_contactRestitution;
        m_contactFriction = other.m_contactFriction;
        m_contactDistanceThreshold = other.m_contactDistanceThreshold;
        m_contactClusterCoefficient = other.m_contactClusterCoefficient;

        m_clusterHardness = other.m_clusterHardness;
        m_clusterDamping = other.m_clusterDamping;
        m_clusterCountLimit = other.m_clusterCountLimit;
        m_clusterMassThreshold = other.m_clusterMassThreshold;
        m_clusterVelocityThreshold = other.m_clusterVelocityThreshold;

        m_shapeRestMatchingCoefficient = other.m_shapeRestMatchingCoefficient;
        m_shapeStiffnessCoefficient = other.m_shapeStiffnessCoefficient;
        m_shapeDampingCoefficient = other.m_shapeDampingCoefficient;

        m_solverIterations = other.m_solverIterations;
        m_timeScaleFactor = other.m_timeScaleFactor;
        m_sleepVelocityThreshold = other.m_sleepVelocityThreshold;
        m_sleepTimeThreshold = other.m_sleepTimeThreshold;

        m_maxVolumeLinks = other.m_maxVolumeLinks;
        m_volumeMarginLevel = other.m_volumeMarginLevel;
        m_volumeHardwareThreshold = other.m_volumeHardwareThreshold;
        m_areaHardwareThreshold = other.m_areaHardwareThreshold;
        m_maxAreaForLinks = other.m_maxAreaForLinks;

        m_hardness = other.m_hardness;
        m_softness = other.m_softness;
        m_rigidHardness = other.m_rigidHardness;
        m_softHardness = other.m_softHardness;
        m_rigidSoftness = other.m_rigidSoftness;
        m_softSoftness = other.m_softSoftness;
        m_splitThreshold = other.m_splitThreshold;

        m_densityThreshold = other.m_densityThreshold;
        m_densityFoldThreshold = other.m_densityFoldThreshold;
        m_densityScale = other.m_densityScale;
        m_massThreshold = other.m_massThreshold;
        m_inverseMassScale = other.m_inverseMassScale;

        m_scale = other.m_scale;
        m_frameScale = other.m_frameScale;
    }

    /**
     * Validate configuration parameters.
     * Ensures all values are within valid ranges.
     */
    public boolean isValid() {
        // Check stiffness values
        if (m_kST < 0 || m_kST > 1) return false;
        if (m_kVC < 0 || m_kVC > 1) return false;
        if (m_kSH < 0 || m_kSH > 1) return false;
        if (m_kAST < 0 || m_kAST > 1) return false;

        // Check damping values
        if (m_damping < 0 || m_damping > 1) return false;
        if (m_kDF < 0 || m_kDF > 1) return false;
        if (m_kAD < 0 || m_kAD > 1) return false;

        // Check pose matching
        if (m_kMT < 0 || m_kMT > 1) return false;

        // Check contact parameters
        if (m_contactRestitution < 0 || m_contactRestitution > 1) return false;
        if (m_contactFriction < 0 || m_contactFriction > 1) return false;

        // Check iterations
        if (m_solverIterations < 1 || m_solverIterations > 1000) return false;

        // Check mass threshold
        if (m_massThreshold < 0) return false;

        return true;
    }

    /**
     * Clamp all parameters to valid ranges.
     */
    public void clamp() {
        // Clamp stiffness to [0, 1]
        m_kST = clamp(m_kST, 0, 1);
        m_kVC = clamp(m_kVC, 0, 1);
        m_kVST = clamp(m_kVST, 0, 1);
        m_kSH = clamp(m_kSH, 0, 1);
        m_kAST = clamp(m_kAST, 0, 1);
        m_kVHN = clamp(m_kVHN, 0, 1);
        m_kVSM = clamp(m_kVSM, 0, 1);

        // Clamp damping to [0, 1]
        m_damping = clamp(m_damping, 0, 1);
        m_kDF = clamp(m_kDF, 0, 1);
        m_kDR = clamp(m_kDR, 0, 1);
        m_kAD = clamp(m_kAD, 0, 1);
        m_kADR = clamp(m_kADR, 0, 1);

        // Clamp pose matching to [0, 1]
        m_kMT = clamp(m_kMT, 0, 1);

        // Clamp contact parameters to [0, 1]
        m_kCHR = clamp(m_kCHR, 0, 1);
        m_kKHR = clamp(m_kKHR, 0, 1);
        m_kSHR = clamp(m_kSHR, 0, 1);
        m_contactRestitution = clamp(m_contactRestitution, 0, 1);
        m_contactFriction = clamp(m_contactFriction, 0, 1);

        // Clamp hardness to [0, 1]
        m_hardness = clamp(m_hardness, 0, 1);
        m_softness = clamp(m_softness, 0, 1);
        m_rigidHardness = clamp(m_rigidHardness, 0, 1);
        m_softHardness = clamp(m_softHardness, 0, 1);
        m_rigidSoftness = clamp(m_rigidSoftness, 0, 1);
        m_softSoftness = clamp(m_softSoftness, 0, 1);

        // Ensure positive values
        m_solverIterations = Math.max(1, m_solverIterations);
        m_massThreshold = Math.max(0, m_massThreshold);
        m_contactDistanceThreshold = Math.max(0, m_contactDistanceThreshold);
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    @Override
    public String toString() {
        return "btSoftBodyConfigData(" +
               "kST=" + m_kST +
               ", damping=" + m_damping +
               ", pressure=" + m_pressure +
               ", kMT=" + m_kMT +
               ", kDF=" + m_kDF +
               ")";
    }
}
