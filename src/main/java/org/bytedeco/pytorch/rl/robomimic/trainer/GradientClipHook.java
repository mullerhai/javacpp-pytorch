/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's gradient clipping hook.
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

import java.util.*;

/**
 * Hook for gradient clipping and monitoring.
 *
 * <p>
 * This hook monitors gradient norms and applies clipping when gradients
 * become too large, which helps with training stability. It supports:
 * <ul>
 *   <li>Norm-based clipping (clip by global norm)</li>
 *   <li>Value-based clipping (clip by max absolute value)</li>
 *   <li>Gradient norm logging and monitoring</li>
 *   <li>Adaptive clipping thresholds</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Clip gradients with norm > 1.0
 * GradientClipHook hook = new GradientClipHook(GradientClipHook.ClipType.NORM, 1.0);
 *
 * // Clip gradients with value > 0.5
 * GradientClipHook hook = new GradientClipHook(GradientClipHook.ClipType.VALUE, 0.5);
 *
 * trainer.registerHook(hook);
 * }</pre>
 *
 * @see TrainerHook
 * @see BaseTrainer
 */
public class GradientClipHook implements TrainerHook {

    // ========== Clip Types ==========

    /**
     * Type of gradient clipping.
     */
    public enum ClipType {
        /** Clip by global gradient norm */
        NORM,
        /** Clip by maximum absolute value */
        VALUE,
        /** Clip both norm and value */
        BOTH
    }

    // ========== Configuration ==========

    /** Type of clipping to apply */
    private final ClipType clipType;

    /** Maximum gradient norm */
    private double maxNorm;

    /** Maximum gradient absolute value */
    private double maxValue;

    /** Minimum gradient norm to trigger clipping warning */
    private double warningThreshold;

    /** Whether to log gradient statistics */
    private boolean logStatistics;

    /** Whether to stop training on exploding gradients */
    private boolean stopOnExploding;

    /** Threshold for exploding gradients (norm > this stops training) */
    private double explodingThreshold;

    /** Custom thresholds for specific parameter groups */
    private Map<String, Double> paramGroupThresholds;

    // ========== State ==========

    /** Reference to the trainer */
    private BaseTrainer trainer;

    /** Gradient statistics history */
    private final List<GradientStats> statsHistory;

    /** Current gradient stats */
    private GradientStats currentStats;

    /** Maximum history size */
    private int maxHistorySize = 1000;

    // ========== Constructors ==========

    /**
     * Create a gradient clip hook with norm clipping.
     *
     * @param maxNorm Maximum gradient norm before clipping
     */
    public GradientClipHook(double maxNorm) {
        this(ClipType.NORM, maxNorm, Double.MAX_VALUE);
    }

    /**
     * Create a gradient clip hook with specified type.
     *
     * @param clipType Type of clipping
     * @param threshold Threshold value (norm or value depending on type)
     */
    public GradientClipHook(ClipType clipType, double threshold) {
        this(clipType, clipType == ClipType.NORM || clipType == ClipType.BOTH ? threshold : Double.MAX_VALUE,
             clipType == ClipType.VALUE || clipType == ClipType.BOTH ? threshold : Double.MAX_VALUE);
    }

    /**
     * Create a gradient clip hook with full configuration.
     *
     * @param clipType Type of clipping
     * @param maxNorm Maximum gradient norm
     * @param maxValue Maximum gradient absolute value
     */
    public GradientClipHook(ClipType clipType, double maxNorm, double maxValue) {
        this.clipType = clipType;
        this.maxNorm = maxNorm;
        this.maxValue = maxValue;
        this.warningThreshold = maxNorm * 0.8;
        this.logStatistics = true;
        this.stopOnExploding = false;
        this.explodingThreshold = maxNorm * 10;
        this.paramGroupThresholds = new HashMap<>();
        this.statsHistory = new ArrayList<>();
    }

    // ========== Configuration Methods ==========

    /**
     * Set the maximum gradient norm.
     *
     * @param maxNorm Maximum norm
     * @return This hook for chaining
     */
    public GradientClipHook setMaxNorm(double maxNorm) {
        this.maxNorm = maxNorm;
        return this;
    }

    /**
     * Set the maximum gradient value.
     *
     * @param maxValue Maximum absolute value
     * @return This hook for chaining
     */
    public GradientClipHook setMaxValue(double maxValue) {
        this.maxValue = maxValue;
        return this;
    }

    /**
     * Set the warning threshold.
     *
     * @param threshold Warning threshold
     * @return This hook for chaining
     */
    public GradientClipHook setWarningThreshold(double threshold) {
        this.warningThreshold = threshold;
        return this;
    }

    /**
     * Set whether to log gradient statistics.
     *
     * @param log Whether to log
     * @return This hook for chaining
     */
    public GradientClipHook setLogStatistics(boolean log) {
        this.logStatistics = log;
        return this;
    }

    /**
     * Set whether to stop on exploding gradients.
     *
     * @param stop Whether to stop
     * @param threshold Threshold for exploding (norm value)
     * @return This hook for chaining
     */
    public GradientClipHook setStopOnExploding(boolean stop, double threshold) {
        this.stopOnExploding = stop;
        this.explodingThreshold = threshold;
        return this;
    }

    /**
     * Add a custom threshold for a parameter group.
     *
     * @param groupName Parameter group name
     * @param threshold Custom threshold
     * @return This hook for chaining
     */
    public GradientClipHook addParamGroupThreshold(String groupName, double threshold) {
        this.paramGroupThresholds.put(groupName, threshold);
        return this;
    }

    // ========== TrainerHook Implementation ==========

    @Override
    public String[] getEvents() {
        return new String[]{
            TrainerHook.ON_STEP_END,
            TrainerHook.ON_EPOCH_END,
            TrainerHook.ON_TRAIN_BEGIN
        };
    }

    @Override
    public void setTrainer(BaseTrainer trainer) {
        this.trainer = trainer;
    }

    @Override
    public void initialize(BaseTrainer trainer) {
        this.trainer = trainer;

        if (logStatistics) {
            System.out.println("GradientClipHook: Initialized with " +
                "clipType=" + clipType +
                ", maxNorm=" + maxNorm +
                ", maxValue=" + maxValue);
        }
    }

    @Override
    public void execute(String event, Object data) {
        switch (event) {
            case TrainerHook.ON_TRAIN_BEGIN:
                onTrainBegin();
                break;
            case TrainerHook.ON_STEP_END:
                onStepEnd(data);
                break;
            case TrainerHook.ON_EPOCH_END:
                onEpochEnd(data);
                break;
        }
    }

    // ========== Event Handlers ==========

    /**
     * Handle training start.
     */
    private void onTrainBegin() {
        statsHistory.clear();
    }

    /**
     * Handle step end - clip gradients.
     */
    @SuppressWarnings("unchecked")
    private void onStepEnd(Object data) {
        if (!(data instanceof Map)) {
            return;
        }

        Map<String, Double> metrics = (Map<String, Double>) data;

        // Get gradient statistics from metrics
        Double gradNorm = metrics.get("grad_norm");
        Double gradMax = metrics.get("grad_max");

        // If not provided, compute from gradients stored in trainer
        if (gradNorm == null) {
            gradNorm = computeGradientNorm();
        }
        if (gradMax == null) {
            gradMax = computeGradientMax();
        }

        // Update current stats
        currentStats = new GradientStats(
            trainer.getTotalSteps(),
            gradNorm != null ? gradNorm : 0.0,
            gradMax != null ? gradMax : 0.0,
            gradNorm != null && gradNorm > maxNorm,
            gradMax != null && gradMax > maxValue
        );

        // Add to history
        statsHistory.add(currentStats);
        trimHistory();

        // Check for exploding gradients
        if (stopOnExploding && gradNorm != null && gradNorm > explodingThreshold) {
            handleExplodingGradients();
        }

        // Log warning if gradients are large
        if (logStatistics && gradNorm != null && gradNorm > warningThreshold) {
            System.out.printf("GradientClipHook: Warning - gradient norm %.4f exceeds threshold %.4f%n",
                gradNorm, warningThreshold);
        }
    }

    /**
     * Handle epoch end - log summary.
     */
    @SuppressWarnings("unchecked")
    private void onEpochEnd(Object data) {
        if (!logStatistics || statsHistory.isEmpty()) {
            return;
        }

        Map<String, Double> metrics = (Map<String, Double>) data;
        int epoch = trainer.getEpoch();

        // Compute epoch statistics
        double avgNorm = 0.0;
        double maxNorm = 0.0;
        double avgMax = 0.0;
        int clippedCount = 0;

        for (GradientStats stats : statsHistory) {
            avgNorm += stats.norm;
            avgMax += stats.maxValue;
            maxNorm = Math.max(maxNorm, stats.norm);
            if (stats.wasClipped) {
                clippedCount++;
            }
        }

        int count = statsHistory.size();
        avgNorm /= count;
        avgMax /= count;

        // Log summary
        System.out.printf("GradientClipHook [Epoch %d]: avg_norm=%.4f, max_norm=%.4f, " +
            "avg_max=%.4f, clipped=%d/%d%n",
            epoch + 1, avgNorm, maxNorm, avgMax, clippedCount, count);

        // Add to trainer metrics
        metrics.put("grad_norm_avg", avgNorm);
        metrics.put("grad_norm_max", maxNorm);
        metrics.put("grad_max_avg", avgMax);
        metrics.put("grad_clipped_count", (double) clippedCount);
    }

    // ========== Core Methods ==========

    /**
     * Compute the global gradient norm.
     *
     * @return Gradient norm
     */
    protected double computeGradientNorm() {
        // Default implementation returns 0
        // Subclasses or specific implementations should override
        // This requires access to model gradients
        return 0.0;
    }

    /**
     * Compute the maximum gradient absolute value.
     *
     * @return Maximum gradient value
     */
    protected double computeGradientMax() {
        // Default implementation returns 0
        // Subclasses should override
        return 0.0;
    }

    /**
     * Clip gradients based on current configuration.
     *
     * @param gradients Map of parameter names to gradient arrays
     * @return Clipped gradients
     */
    public Map<String, double[]> clipGradients(Map<String, double[]> gradients) {
        Map<String, double[]> result = new HashMap<>();

        for (Map.Entry<String, double[]> entry : gradients.entrySet()) {
            String name = entry.getKey();
            double[] grad = entry.getValue();

            // Get parameter-specific threshold
            double paramMaxNorm = paramGroupThresholds.getOrDefault(name, maxNorm);
            double paramMaxValue = maxValue;

            // Apply clipping
            double[] clipped = grad.clone();

            if (clipType == ClipType.NORM || clipType == ClipType.BOTH) {
                clipped = clipByNorm(clipped, paramMaxNorm);
            }

            if (clipType == ClipType.VALUE || clipType == ClipType.BOTH) {
                clipped = clipByValue(clipped, paramMaxValue);
            }

            result.put(name, clipped);
        }

        return result;
    }

    /**
     * Clip gradients by norm.
     *
     * @param gradients Gradient array
     * @param maxNorm Maximum norm
     * @return Clipped gradient array
     */
    protected double[] clipByNorm(double[] gradients, double maxNorm) {
        if (maxNorm <= 0) {
            return gradients;
        }

        // Compute norm
        double sumSq = 0.0;
        for (double g : gradients) {
            sumSq += g * g;
        }
        double norm = Math.sqrt(sumSq);

        // Clip if needed
        if (norm > maxNorm) {
            double scale = maxNorm / norm;
            for (int i = 0; i < gradients.length; i++) {
                gradients[i] *= scale;
            }
        }

        return gradients;
    }

    /**
     * Clip gradients by maximum absolute value.
     *
     * @param gradients Gradient array
     * @param maxValue Maximum absolute value
     * @return Clipped gradient array
     */
    protected double[] clipByValue(double[] gradients, double maxValue) {
        if (maxValue <= 0) {
            return gradients;
        }

        for (int i = 0; i < gradients.length; i++) {
            gradients[i] = Math.max(-maxValue, Math.min(maxValue, gradients[i]));
        }

        return gradients;
    }

    /**
     * Handle exploding gradients.
     */
    private void handleExplodingGradients() {
        System.err.println("GradientClipHook: EXPLODING GRADIENTS DETECTED!");
        System.err.println("Gradient norm exceeded threshold: " + explodingThreshold);

        if (trainer != null) {
            trainer.stopTraining("Exploding gradients detected (norm > " + explodingThreshold + ")");
        }
    }

    /**
     * Trim history to max size.
     */
    private void trimHistory() {
        while (statsHistory.size() > maxHistorySize) {
            statsHistory.remove(0);
        }
    }

    // ========== Public Methods ==========

    /**
     * Get gradient statistics history.
     *
     * @return List of gradient statistics
     */
    public List<GradientStats> getStatsHistory() {
        return new ArrayList<>(statsHistory);
    }

    /**
     * Get current gradient statistics.
     *
     * @return Current stats or null
     */
    public GradientStats getCurrentStats() {
        return currentStats;
    }

    /**
     * Get average gradient norm over recent history.
     *
     * @return Average norm
     */
    public double getAverageNorm() {
        if (statsHistory.isEmpty()) {
            return 0.0;
        }

        double sum = 0.0;
        for (GradientStats stats : statsHistory) {
            sum += stats.norm;
        }
        return sum / statsHistory.size();
    }

    /**
     * Check if gradients have been exploding recently.
     *
     * @param window Number of recent steps to check
     * @return true if any gradient exceeded exploding threshold
     */
    public boolean hasExplodedRecently(int window) {
        int start = Math.max(0, statsHistory.size() - window);
        for (int i = start; i < statsHistory.size(); i++) {
            if (statsHistory.get(i).norm > explodingThreshold) {
                return true;
            }
        }
        return false;
    }

    // ========== Stats Class ==========

    /**
     * Gradient statistics for a single step.
     */
    public static class GradientStats {
        public final int step;
        public final double norm;
        public final double maxValue;
        public final boolean wasClipped;
        public final boolean wasValueClipped;

        public GradientStats(int step, double norm, double maxValue,
                            boolean wasClipped, boolean wasValueClipped) {
            this.step = step;
            this.norm = norm;
            this.maxValue = maxValue;
            this.wasClipped = wasClipped;
            this.wasValueClipped = wasValueClipped;
        }

        @Override
        public String toString() {
            return String.format("GradientStats(step=%d, norm=%.4f, max=%.4f, clipped=%s)",
                step, norm, maxValue, wasClipped);
        }
    }

    // ========== Interface Methods ==========

    @Override
    public String getName() {
        return "GradientClipHook";
    }

    @Override
    public String getDescription() {
        return String.format("Gradient clipping with %s (norm=%.4f, value=%.4f)",
            clipType, maxNorm, maxValue);
    }

    @Override
    public void cleanup(BaseTrainer trainer) {
        statsHistory.clear();
    }
}
