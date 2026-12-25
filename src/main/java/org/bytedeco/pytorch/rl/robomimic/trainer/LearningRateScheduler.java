/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's learning rate scheduler.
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
package org.bytedeco.pytorch.rl.robomimic.trainer;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Learning rate scheduler with multiple scheduling strategies.
 *
 * <p>
 * This class implements various learning rate scheduling strategies:
 * <ul>
 *   <li>Constant - Fixed learning rate</li>
 *   <li>Linear decay - Linear decrease to minimum</li>
 *   <li>Cosine annealing - Cosine curve decay</li>
 *   <li>Step decay - Discrete steps</li>
 *   <li>Exponential decay - Exponential decrease</li>
 *   <li>Polynomial decay - Polynomial decrease</li>
 *   <li>Warmup + decay - Warmup followed by decay</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * LearningRateScheduler scheduler = new LearningRateScheduler(
 *     1e-3,                    // Initial LR
 *     "cosine",                // Schedule type
 *     100,                     // Total epochs
 *     0.5,                     // Decay fraction
 *     1e-6,                    // Minimum LR
 *     10,                      // Warmup steps
 *     0.1,                     // Warmup multiplier
 *     1e-7                     // Cosine min LR
 * );
 *
 * for (int epoch = 0; epoch < 100; epoch++) {
 *     double lr = scheduler.getLearningRate(epoch);
 *     // Use lr for training
 * }
 * }</pre>
 *
 * @see TrainerConfig
 */
public class LearningRateScheduler {

    // ========== Schedule Types ==========

    /** Constant learning rate (no decay) */
    public static final String CONSTANT = "constant";

    /** Linear decay to minimum */
    public static final String LINEAR_DECAY = "linear_decay";

    /** Cosine annealing */
    public static final String COSINE = "cosine";

    /** Step decay at discrete intervals */
    public static final String STEP = "step";

    /** Exponential decay */
    public static final String EXPONENTIAL = "exponential";

    /** Polynomial decay */
    public static final String POLYNOMIAL = "polynomial";

    /** Warmup followed by constant */
    public static final String WARMUP_CONSTANT = "warmup_constant";

    /** Warmup followed by linear decay */
    public static final String WARMUP_LINEAR_DECAY = "warmup_linear_decay";

    /** Warmup followed by cosine annealing */
    public static final String WARMUP_COSINE = "warmup_cosine";

    // ========== Configuration ==========

    /** Initial learning rate */
    private final double initialLr;

    /** Schedule type */
    private final String scheduleType;

    /** Total number of epochs */
    private final int totalEpochs;

    /** Fraction of training for decay (linear, polynomial) */
    private final double decayFraction;

    /** Minimum learning rate */
    private final double minLr;

    /** Number of warmup epochs/steps */
    private final int warmupSteps;

    /** Learning rate multiplier at end of warmup */
    private final double warmupMultiplier;

    /** Minimum LR for cosine annealing */
    private final double cosineEtaMin;

    /** Step size for step decay */
    private final int stepSize;

    /** Gamma for step/exponential decay */
    private final double gamma;

    /** Power for polynomial decay */
    private final double polyPower;

    // ========== State ==========

    /** Cache for computed learning rates */
    private final Map<Integer, Double> lrCache;

    /** Last requested epoch (for cache invalidation) */
    private int lastEpoch = -1;

    /** Last computed LR (for incremental calculation) */
    private double lastLr;

    // ========== Constructors ==========

    /**
     * Create a new learning rate scheduler.
     *
     * @param initialLr       Initial learning rate
     * @param scheduleType    Schedule type (see constants)
     * @param totalEpochs     Total number of training epochs
     */
    public LearningRateScheduler(double initialLr, String scheduleType, int totalEpochs) {
        this(initialLr, scheduleType, totalEpochs, 1.0, 0.0, 0, 0.0, 0.0);
    }

    /**
     * Create a new learning rate scheduler with full options.
     *
     * @param initialLr       Initial learning rate
     * @param scheduleType    Schedule type
     * @param totalEpochs     Total number of training epochs
     * @param decayFraction   Fraction of training for decay
     * @param minLr           Minimum learning rate
     * @param warmupSteps     Number of warmup epochs/steps
     * @param warmupMultiplier LR multiplier at end of warmup
     * @param cosineEtaMin    Minimum LR for cosine annealing
     */
    public LearningRateScheduler(double initialLr, String scheduleType, int totalEpochs,
                                  double decayFraction, double minLr, int warmupSteps,
                                  double warmupMultiplier, double cosineEtaMin) {
        this(initialLr, scheduleType, totalEpochs, decayFraction, minLr,
             warmupSteps, warmupMultiplier, cosineEtaMin, 30, 0.1, 1.0);
    }

    /**
     * Create a new learning rate scheduler with all options.
     *
     * @param initialLr       Initial learning rate
     * @param scheduleType    Schedule type
     * @param totalEpochs     Total number of training epochs
     * @param decayFraction   Fraction of training for decay
     * @param minLr           Minimum learning rate
     * @param warmupSteps     Number of warmup epochs/steps
     * @param warmupMultiplier LR multiplier at end of warmup
     * @param cosineEtaMin    Minimum LR for cosine annealing
     * @param stepSize        Step size for step decay
     * @param gamma           Decay factor for step/exponential
     * @param polyPower       Power for polynomial decay
     */
    public LearningRateScheduler(double initialLr, String scheduleType, int totalEpochs,
                                  double decayFraction, double minLr, int warmupSteps,
                                  double warmupMultiplier, double cosineEtaMin,
                                  int stepSize, double gamma, double polyPower) {
        this.initialLr = initialLr;
        this.scheduleType = scheduleType != null ? scheduleType : CONSTANT;
        this.totalEpochs = totalEpochs;
        this.decayFraction = decayFraction;
        this.minLr = minLr;
        this.warmupSteps = warmupSteps;
        this.warmupMultiplier = warmupMultiplier;
        this.cosineEtaMin = cosineEtaMin;
        this.stepSize = stepSize;
        this.gamma = gamma;
        this.polyPower = polyPower;
        this.lrCache = new ConcurrentHashMap<>();
        this.lastLr = initialLr;
    }

    // ========== Main Interface ==========

    /**
     * Get the learning rate for a given epoch.
     *
     * @param epoch Epoch number (0-indexed)
     * @return Learning rate for the epoch
     */
    public double getLearningRate(int epoch) {
        // Check cache first
        if (lrCache.containsKey(epoch)) {
            return lrCache.get(epoch);
        }

        // Compute learning rate based on schedule
        double lr = computeLearningRate(epoch);

        // Apply minimum bound
        lr = Math.max(lr, minLr);

        // Update state
        lastEpoch = epoch;
        lastLr = lr;

        // Cache result
        lrCache.put(epoch, lr);

        return lr;
    }

    /**
     * Compute the learning rate without caching.
     *
     * @param epoch Epoch number
     * @return Computed learning rate
     */
    protected double computeLearningRate(int epoch) {
        // Handle warmup
        double warmupLr = getWarmupLearningRate(epoch);

        // Handle decay
        double decayLr = getDecayLearningRate(epoch);

        // Combine warmup and decay
        if (warmupSteps > 0 && epoch < warmupSteps) {
            return warmupLr;
        }

        return decayLr;
    }

    /**
     * Get learning rate during warmup phase.
     */
    private double getWarmupLearningRate(int epoch) {
        if (warmupSteps <= 0 || epoch >= warmupSteps) {
            return initialLr;
        }

        // Linear warmup
        double progress = (double) epoch / warmupSteps;
        return initialLr * (warmupMultiplier + (1 - warmupMultiplier) * progress);
    }

    /**
     * Get learning rate for decay phase.
     */
    private double getDecayLearningRate(int epoch) {
        // Adjust epoch for warmup
        int decayEpoch = epoch;
        if (warmupSteps > 0) {
            decayEpoch = epoch - warmupSteps;
        }

        // Compute effective total epochs for decay
        int decayTotal = totalEpochs;
        if (warmupSteps > 0) {
            decayTotal = totalEpochs - warmupSteps;
        }

        switch (scheduleType) {
            case CONSTANT:
                return initialLr;

            case LINEAR_DECAY:
                return getLinearDecayLr(decayEpoch, decayTotal);

            case COSINE:
                return getCosineDecayLr(decayEpoch, decayTotal);

            case STEP:
                return getStepDecayLr(decayEpoch);

            case EXPONENTIAL:
                return getExponentialDecayLr(decayEpoch);

            case POLYNOMIAL:
                return getPolynomialDecayLr(decayEpoch, decayTotal);

            case WARMUP_CONSTANT:
                return initialLr;

            case WARMUP_LINEAR_DECAY:
                return getLinearDecayLr(decayEpoch, decayTotal);

            case WARMUP_COSINE:
                return getCosineDecayLr(decayEpoch, decayTotal);

            default:
                return initialLr;
        }
    }

    // ========== Schedule Implementations ==========

    /**
     * Linear decay from initial LR to min LR.
     */
    private double getLinearDecayLr(int epoch, int totalEpochs) {
        if (totalEpochs <= 0) {
            return initialLr;
        }

        double decayEpochs = totalEpochs * decayFraction;
        if (epoch >= decayEpochs) {
            return minLr;
        }

        double progress = epoch / Math.max(1, decayEpochs);
        return initialLr - (initialLr - minLr) * progress;
    }

    /**
     * Cosine annealing from initial LR to eta_min.
     *
     * <p>
     * Uses the formula from SGDR:
     * LR = eta_min + (base_lr - eta_min) * (1 + cos(pi * t / T)) / 2
     * </p>
     */
    private double getCosineDecayLr(int epoch, int totalEpochs) {
        if (totalEpochs <= 0) {
            return initialLr;
        }

        double effectiveEtaMin = (cosineEtaMin > 0) ? cosineEtaMin : minLr;
        double progress = Math.min(1.0, (double) epoch / totalEpochs);

        return effectiveEtaMin + (initialLr - effectiveEtaMin) *
               (1 + Math.cos(Math.PI * progress)) / 2;
    }

    /**
     * Step decay: multiply by gamma every step_size epochs.
     */
    private double getStepDecayLr(int epoch) {
        double lr = initialLr;
        int numDecays = epoch / stepSize;
        return lr * Math.pow(gamma, numDecays);
    }

    /**
     * Exponential decay: multiply by gamma each epoch.
     */
    private double getExponentialDecayLr(int epoch) {
        return initialLr * Math.pow(gamma, epoch);
    }

    /**
     * Polynomial decay: (1 - t/T)^power.
     */
    private double getPolynomialDecayLr(int epoch, int totalEpochs) {
        if (totalEpochs <= 0) {
            return minLr;
        }

        double progress = Math.min(1.0, (double) epoch / totalEpochs);
        return minLr + (initialLr - minLr) * Math.pow(1 - progress, polyPower);
    }

    // ========== Utility Methods ==========

    /**
     * Get the learning rate for a specific step within an epoch.
     *
     * @param epoch        Epoch number
     * @param stepInEpoch  Step within the epoch
     * @param stepsPerEpoch Total steps per epoch
     * @return Learning rate
     */
    public double getLearningRate(int epoch, int stepInEpoch, int stepsPerEpoch) {
        // For simplicity, use epoch-level LR
        // Subclasses could implement step-level scheduling
        return getLearningRate(epoch);
    }

    /**
     * Get the decay factor for the current epoch.
     *
     * @param epoch Epoch number
     * @return Decay factor (0 to 1)
     */
    public double getDecayFactor(int epoch) {
        return getLearningRate(epoch) / initialLr;
    }

    /**
     * Get the current schedule phase.
     *
     * @param epoch Epoch number
     * @return Phase name
     */
    public String getPhase(int epoch) {
        if (warmupSteps > 0 && epoch < warmupSteps) {
            return "warmup";
        }
        return scheduleType;
    }

    /**
     * Clear the learning rate cache.
     */
    public void clearCache() {
        lrCache.clear();
        lastEpoch = -1;
    }

    /**
     * Get the initial learning rate.
     *
     * @return Initial learning rate
     */
    public double getInitialLr() {
        return initialLr;
    }

    /**
     * Get the minimum learning rate.
     *
     * @return Minimum learning rate
     */
    public double getMinLr() {
        return minLr;
    }

    /**
     * Get the schedule type.
     *
     * @return Schedule type string
     */
    public String getScheduleType() {
        return scheduleType;
    }

    /**
     * Get the total number of epochs.
     *
     * @return Total epochs
     */
    public int getTotalEpochs() {
        return totalEpochs;
    }

    /**
     * Get the last computed learning rate.
     *
     * @return Last learning rate
     */
    public double getLastLr() {
        return lastLr;
    }

    /**
     * Get the epoch corresponding to a learning rate value.
     *
     * @param targetLr Target learning rate
     * @return Epoch where LR first reaches target (approx)
     */
    public int getEpochForLr(double targetLr) {
        for (int epoch = 0; epoch < totalEpochs; epoch++) {
            if (getLearningRate(epoch) <= targetLr) {
                return epoch;
            }
        }
        return totalEpochs;
    }

    // ========== Serialization ==========

    /**
     * Create a state map for checkpointing.
     *
     * @return State map
     */
    public Map<String, Object> getState() {
        Map<String, Object> state = new ConcurrentHashMap<>();
        state.put("initialLr", initialLr);
        state.put("scheduleType", scheduleType);
        state.put("totalEpochs", totalEpochs);
        state.put("decayFraction", decayFraction);
        state.put("minLr", minLr);
        state.put("warmupSteps", warmupSteps);
        state.put("warmupMultiplier", warmupMultiplier);
        state.put("cosineEtaMin", cosineEtaMin);
        state.put("stepSize", stepSize);
        state.put("gamma", gamma);
        state.put("polyPower", polyPower);
        state.put("lastEpoch", lastEpoch);
        state.put("lastLr", lastLr);
        return state;
    }

    /**
     * Create a scheduler from a state map.
     *
     * @param state State map
     * @return New scheduler instance
     */
    public static LearningRateScheduler fromState(Map<String, Object> state) {
        LearningRateScheduler scheduler = new LearningRateScheduler(
            (Double) state.get("initialLr"),
            (String) state.get("scheduleType"),
            (Integer) state.get("totalEpochs"),
            (Double) state.get("decayFraction"),
            (Double) state.get("minLr"),
            (Integer) state.get("warmupSteps"),
            (Double) state.get("warmupMultiplier"),
            (Double) state.get("cosineEtaMin"),
            (Integer) state.get("stepSize"),
            (Double) state.get("gamma"),
            (Double) state.get("polyPower")
        );
        return scheduler;
    }

    @Override
    public String toString() {
        return String.format(
            "LearningRateScheduler(type=%s, initial=%.6f, min=%.6f, warmup=%d)",
            scheduleType, initialLr, minLr, warmupSteps
        );
    }
}
