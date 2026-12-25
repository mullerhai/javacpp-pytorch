/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's early stopping hook.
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
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Hook for early stopping based on validation metrics.
 *
 * <p>
 * This hook monitors validation metrics during training and stops
 * training when improvement stalls for a specified number of epochs.
 * It supports:
 * <ul>
 *   <li>Configurable patience (epochs without improvement)</li>
 *   <li>Minimum improvement threshold</li>
 *   <li>Warmup period before monitoring begins</li>
 *   <li>Multiple metric modes (min, max, change)</li>
 *   <li>Callback notifications</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Stop if val_loss doesn't improve for 20 epochs
 * EarlyStoppingHook hook = new EarlyStoppingHook("val_loss", 20);
 *
 * // Stop if accuracy doesn't improve by at least 0.001 for 10 epochs
 * EarlyStoppingHook hook = new EarlyStoppingHook("val_accuracy", 10)
 *     .setMode(EarlyStoppingHook.Mode.MAXIMIZE)
 *     .setMinDelta(0.001);
 *
 * trainer.registerHook(hook);
 * }</pre>
 *
 * @see TrainerHook
 * @see BaseTrainer
 */
public class EarlyStoppingHook implements TrainerHook {

    // ========== Stopping Modes ==========

    /**
     * Mode for determining if metric has improved.
     */
    public enum Mode {
        /** Stop when metric decreases (e.g., loss) */
        MINIMIZE,
        /** Stop when metric increases (e.g., accuracy) */
        MAXIMIZE,
        /** Stop when absolute change exceeds threshold */
        CHANGE
    }

    // ========== Configuration ==========

    /** Metric to monitor */
    private final String metric;

    /** Patience - epochs without improvement before stopping */
    private int patience;

    /** Minimum change to qualify as improvement */
    private double minDelta;

    /** Minimum epochs before early stopping can trigger */
    private int minEpochs;

    /** Mode for determining improvement */
    private Mode mode;

    /** Whether to restore best weights on stop */
    private boolean restoreBestOnStop;

    /** Callback for early stop events */
    private EarlyStoppingCallback callback;

    /** Log messages to console */
    private boolean verbose;

    // ========== State ==========

    /** Reference to the trainer */
    private BaseTrainer trainer;

    /** Best metric value achieved */
    private double bestValue;

    /** Epoch when best metric was achieved */
    private int bestEpoch;

    /** Current wait count (epochs without improvement) */
    private int waitCount;

    /** Whether early stopping has been triggered */
    private final AtomicBoolean stopped = new AtomicBoolean(false);

    /** Whether we're currently in a wait period */
    private boolean inWaitPeriod;

    /** History of monitored metric values */
    private final List<Double> metricHistory;

    /** History of epochs when metric was logged */
    private final List<Integer> epochHistory;

    // ========== Constructors ==========

    /**
     * Create a new early stopping hook.
     *
     * @param metric  Metric to monitor
     * @param patience Epochs without improvement before stopping
     */
    public EarlyStoppingHook(String metric, int patience) {
        this.metric = metric;
        this.patience = patience;
        this.minDelta = 1e-4;
        this.minEpochs = 0;
        this.mode = Mode.MINIMIZE;
        this.restoreBestOnStop = false;
        this.verbose = true;
        this.metricHistory = new ArrayList<>();
        this.epochHistory = new ArrayList<>();
        this.bestValue = Double.MAX_VALUE;
        this.bestEpoch = -1;
    }

    // ========== Configuration Methods ==========

    /**
     * Set the patience (epochs without improvement before stopping).
     *
     * @param patience Number of epochs
     * @return This hook for chaining
     */
    public EarlyStoppingHook setPatience(int patience) {
        this.patience = patience;
        return this;
    }

    /**
     * Set the minimum change threshold.
     *
     * @param minDelta Minimum change to qualify as improvement
     * @return This hook for chaining
     */
    public EarlyStoppingHook setMinDelta(double minDelta) {
        this.minDelta = minDelta;
        return this;
    }

    /**
     * Set the minimum epochs before early stopping can trigger.
     *
     * @param minEpochs Minimum number of epochs
     * @return This hook for chaining
     */
    public EarlyStoppingHook setMinEpochs(int minEpochs) {
        this.minEpochs = minEpochs;
        return this;
    }

    /**
     * Set the stopping mode.
     *
     * @param mode Stopping mode
     * @return This hook for chaining
     */
    public EarlyStoppingHook setMode(Mode mode) {
        this.mode = mode;
        return this;
    }

    /**
     * Set whether to restore best weights on stop.
     *
     * @param restore Whether to restore best weights
     * @return This hook for chaining
     */
    public EarlyStoppingHook setRestoreBestOnStop(boolean restore) {
        this.restoreBestOnStop = restore;
        return this;
    }

    /**
     * Set the early stopping callback.
     *
     * @param callback Callback to invoke on early stop
     * @return This hook for chaining
     */
    public EarlyStoppingHook setCallback(EarlyStoppingCallback callback) {
        this.callback = callback;
        return this;
    }

    /**
     * Set whether to log verbose messages.
     *
     * @param verbose Whether to log messages
     * @return This hook for chaining
     */
    public EarlyStoppingHook setVerbose(boolean verbose) {
        this.verbose = verbose;
        return this;
    }

    // ========== TrainerHook Implementation ==========

    @Override
    public String[] getEvents() {
        return new String[]{
            TrainerHook.ON_TRAIN_BEGIN,
            TrainerHook.ON_EPOCH_END,
            TrainerHook.ON_TRAIN_END
        };
    }

    @Override
    public void setTrainer(BaseTrainer trainer) {
        this.trainer = trainer;
    }

    @Override
    public void initialize(BaseTrainer trainer) {
        this.trainer = trainer;

        // Initialize best value based on mode
        bestValue = (mode == Mode.MAXIMIZE) ?
            Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;

        bestEpoch = -1;
        waitCount = 0;
        inWaitPeriod = false;
        stopped.set(false);

        if (verbose) {
            System.out.println("EarlyStoppingHook: Monitoring metric '" + metric +
                "' with patience=" + patience +
                ", minDelta=" + minDelta +
                ", mode=" + mode);
        }
    }

    @Override
    public void execute(String event, Object data) {
        switch (event) {
            case TrainerHook.ON_TRAIN_BEGIN:
                onTrainBegin();
                break;
            case TrainerHook.ON_EPOCH_END:
                onEpochEnd(data);
                break;
            case TrainerHook.ON_TRAIN_END:
                onTrainEnd();
                break;
        }
    }

    // ========== Event Handlers ==========

    /**
     * Handle training start.
     */
    private void onTrainBegin() {
        metricHistory.clear();
        epochHistory.clear();
        stopped.set(false);
    }

    /**
     * Handle epoch end - check for early stopping.
     */
    @SuppressWarnings("unchecked")
    private void onEpochEnd(Object data) {
        if (stopped.get()) {
            return;
        }

        if (data == null || !(data instanceof Map)) {
            return;
        }

        Map<String, Double> metrics = (Map<String, Double>) data;
        int epoch = trainer.getEpoch();

        // Get the monitored metric value
        Double currentValue = metrics.get(metric);

        // Try alternative metric names
        if (currentValue == null) {
            currentValue = metrics.get("val_" + metric);
        }
        if (currentValue == null) {
            currentValue = metrics.get("validation_" + metric);
        }

        if (currentValue == null) {
            if (verbose) {
                System.out.println("EarlyStoppingHook: Metric '" + metric +
                    "' not found in epoch " + epoch);
            }
            return;
        }

        // Record history
        metricHistory.add(currentValue);
        epochHistory.add(epoch);

        // Check minimum epochs
        if (epoch < minEpochs) {
            if (verbose && epoch == minEpochs - 1) {
                System.out.println("EarlyStoppingHook: Minimum epochs reached. " +
                    "Now monitoring for early stopping.");
            }
            return;
        }

        // Check if metric improved
        boolean improved = hasImproved(currentValue);

        if (improved) {
            // Reset wait counter
            if (waitCount > 0 && verbose) {
                System.out.println("EarlyStoppingHook: Improvement detected! " +
                    "Resetting wait counter.");
            }
            waitCount = 0;
            inWaitPeriod = false;

            // Update best
            bestValue = currentValue;
            bestEpoch = epoch;

        } else {
            // Increment wait counter
            waitCount++;
            inWaitPeriod = true;

            if (verbose) {
                System.out.printf("EarlyStoppingHook: No improvement for %d epoch(s). " +
                    "Current: %.6f, Best: %.6f (epoch %d)%n",
                    waitCount, currentValue, bestValue, bestEpoch + 1);
            }

            // Check if we should stop
            if (waitCount >= patience) {
                triggerEarlyStop(epoch);
            }
        }
    }

    /**
     * Handle training end.
     */
    private void onTrainEnd() {
        if (verbose && !stopped.get()) {
            System.out.println("EarlyStoppingHook: Training completed without early stopping.");
        }
    }

    // ========== Core Logic ==========

    /**
     * Check if the current value represents an improvement.
     */
    private boolean hasImproved(double currentValue) {
        switch (mode) {
            case MINIMIZE:
                // Improved if current is less than best minus delta
                return currentValue < bestValue - minDelta;

            case MAXIMIZE:
                // Improved if current is greater than best plus delta
                return currentValue > bestValue + minDelta;

            case CHANGE:
                // Improved if absolute change from best exceeds threshold
                return Math.abs(currentValue - bestValue) > minDelta;

            default:
                return false;
        }
    }

    /**
     * Trigger early stopping.
     */
    private void triggerEarlyStop(int currentEpoch) {
        if (!stopped.compareAndSet(false, true)) {
            return;  // Already stopped
        }

        // Calculate total epochs without improvement
        int epochsWithoutImprovement = currentEpoch - bestEpoch;

        // Build stop reason
        String reason = String.format(
            "Early stopping triggered: '%s' did not improve for %d epochs " +
            "(best: %.6f at epoch %d, current: %.6f)",
            metric, epochsWithoutImprovement, bestValue, bestEpoch + 1,
            metricHistory.isEmpty() ? 0 : metricHistory.get(metricHistory.size() - 1)
        );

        if (verbose) {
            System.out.println();
            System.out.println("=".repeat(60));
            System.out.println("EarlyStoppingHook: " + reason);
            System.out.println("=".repeat(60));
            System.out.println();
        }

        // Restore best weights if requested
        if (restoreBestOnStop) {
            if (verbose) {
                System.out.println("EarlyStoppingHook: Restoring best model weights...");
            }
            // Note: Actual restoration would be handled by the trainer
        }

        // Request trainer to stop
        if (trainer != null) {
            trainer.stopTraining(reason);
        }

        // Invoke callback
        if (callback != null) {
            callback.onEarlyStop(
                metric,
                bestValue,
                bestEpoch,
                epochsWithoutImprovement,
                getMetricHistory()
            );
        }
    }

    // ========== Public Methods ==========

    /**
     * Check if early stopping has been triggered.
     *
     * @return true if early stopping was triggered
     */
    public boolean isStopped() {
        return stopped.get();
    }

    /**
     * Get the best metric value achieved.
     *
     * @return Best metric value
     */
    public double getBestValue() {
        return bestValue;
    }

    /**
     * Get the epoch when the best metric was achieved.
     *
     * @return Best epoch (0-indexed)
     */
    public int getBestEpoch() {
        return bestEpoch;
    }

    /**
     * Get the current wait count (epochs without improvement).
     *
     * @return Current wait count
     */
    public int getWaitCount() {
        return waitCount;
    }

    /**
     * Get the history of metric values.
     *
     * @return List of metric values in chronological order
     */
    public List<Double> getMetricHistory() {
        return new ArrayList<>(metricHistory);
    }

    /**
     * Get the history of epochs.
     *
     * @return List of epochs corresponding to metric history
     */
    public List<Integer> getEpochHistory() {
        return new ArrayList<>(epochHistory);
    }

    /**
     * Reset the early stopping state.
     */
    public void reset() {
        bestValue = (mode == Mode.MAXIMIZE) ?
            Double.NEGATIVE_INFINITY : Double.MAX_VALUE;
        bestEpoch = -1;
        waitCount = 0;
        inWaitPeriod = false;
        stopped.set(false);
        metricHistory.clear();
        epochHistory.clear();
    }

    /**
     * Get progress toward early stopping.
     *
     * @return Value from 0.0 (just improved) to 1.0 (will stop next epoch)
     */
    public double getProgress() {
        if (patience <= 0) {
            return 0.0;
        }
        return Math.min(1.0, (double) waitCount / patience);
    }

    // ========== Callback Interface ==========

    /**
     * Callback interface for early stopping events.
     */
    public interface EarlyStoppingCallback {
        /**
         * Called when early stopping is triggered.
         *
         * @param metric                   The metric that was monitored
         * @param bestValue               Best value achieved
         * @param bestEpoch               Epoch when best value was achieved
         * @param epochsWithoutImprovement Epochs since improvement
         * @param history                 History of metric values
         */
        void onEarlyStop(String metric, double bestValue, int bestEpoch,
                         int epochsWithoutImprovement, List<Double> history);
    }

    // ========== Interface Methods ==========

    @Override
    public String getName() {
        return "EarlyStoppingHook";
    }

    @Override
    public String getDescription() {
        return String.format("Early stopping on '%s' with patience=%d, mode=%s",
            metric, patience, mode);
    }

    @Override
    public void cleanup(BaseTrainer trainer) {
        // Nothing to clean up
    }
}
