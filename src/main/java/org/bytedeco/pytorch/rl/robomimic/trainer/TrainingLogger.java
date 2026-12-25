/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's training logger.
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
import java.util.concurrent.ConcurrentHashMap;

/**
 * Centralized logger for training metrics and events.
 *
 * <p>
 * The TrainingLogger manages multiple metric writers and provides
 * a unified interface for logging metrics during training. It handles:
 * <ul>
 *   <li>Multiple output destinations (console, file, etc.)</li>
 *   <li>Metric aggregation and filtering</li>
 *   <li>Scoped logging (e.g., training vs validation)</li>
 *   <li>Automatic flushing and cleanup</li>
 * </ul>
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * TrainingLogger logger = new TrainingLogger(config);
 * logger.addWriter(new ConsoleMetricWriter());
 * logger.addWriter(new FileMetricWriter("logs/training.csv"));
 *
 * // Log metrics
 * logger.logScalar("train/loss", 0.5, 100);
 * logger.logScalar("train/accuracy", 0.9, 100);
 *
 * // Log epoch summary
 * logger.logEpoch(epoch, epochMetrics);
 *
 * // Clean up
 * logger.close();
 * }</pre>
 *
 * <h2>Metric Naming Convention</h2>
 *
 * <p>
 * Metrics are organized using a hierarchical naming scheme:
 * </p>
 * <ul>
 *   <li>{@code train/loss} - Training loss</li>
 *   <li>{@code train/accuracy} - Training accuracy</li>
 *   <li>{@code val/loss} - Validation loss</li>
 *   <li>{@code val/accuracy} - Validation accuracy</li>
 *   <li>{@code lr} - Learning rate</li>
 * </ul>
 *
 * @see MetricWriter
 * @see ConsoleMetricWriter
 * @see FileMetricWriter
 */
public class TrainingLogger {

    // ========== Configuration ==========

    /** Training configuration */
    private final TrainerConfig config;

    /** Registered metric writers */
    private final List<MetricWriter> writers;

    /** Whether logging is enabled */
    private final boolean enabled;

    /** Default scope prefix */
    private String currentScope = "";

    // ========== State ==========

    /** Cached global step */
    private int currentStep;

    /** Start time for timing metrics */
    private long startTime;

    /** Metrics to skip during logging */
    private final Set<String> skipMetrics;

    /** Metrics that have been logged (for ordering) */
    private final LinkedHashMap<String, Integer> loggedMetricOrder;

    /** Custom metric display names */
    private final Map<String, String> metricDisplayNames;

    /** Whether the logger has been closed */
    private boolean closed = false;

    // ========== Constructors ==========

    /**
     * Create a new training logger.
     *
     * @param config Training configuration
     */
    public TrainingLogger(TrainerConfig config) {
        this.config = config;
        this.writers = new ArrayList<>();
        this.enabled = config.isLogging();
        this.skipMetrics = new HashSet<>();
        this.loggedMetricOrder = new LinkedHashMap<>();
        this.metricDisplayNames = new ConcurrentHashMap<>();
        this.startTime = System.currentTimeMillis();
        this.currentStep = 0;

        // Initialize with configured writers
        initializeWriters();
    }

    /**
     * Create a new training logger with custom writers.
     *
     * @param config  Training configuration
     * @param writers Metric writers to use
     */
    public TrainingLogger(TrainerConfig config, List<MetricWriter> writers) {
        this.config = config;
        this.writers = new ArrayList<>(writers);
        this.enabled = config.isLogging();
        this.skipMetrics = new HashSet<>();
        this.loggedMetricOrder = new LinkedHashMap<>();
        this.metricDisplayNames = new ConcurrentHashMap<>();
        this.startTime = System.currentTimeMillis();
        this.currentStep = 0;
    }

    // ========== Initialization ==========

    /**
     * Initialize writers based on configuration.
     */
    private void initializeWriters() {
        if (config.isLogToConsole()) {
            addWriter(new ConsoleMetricWriter());
        }

        if (config.isLogToFile()) {
            String logFile = config.getLogDir() + "/training.csv";
            addWriter(new FileMetricWriter(logFile));
        }

        // TensorBoard support (if directory configured)
        if (config.getTensorboardLogDir() != null) {
            // TensorBoard writer would be implemented here
            // addWriter(new TensorBoardMetricWriter(config.getTensorboardLogDir()));
        }
    }

    // ========== Writer Management ==========

    /**
     * Add a metric writer.
     *
     * @param writer Metric writer to add
     * @return This logger for chaining
     */
    public TrainingLogger addWriter(MetricWriter writer) {
        if (!enabled) {
            return this;
        }
        writers.add(writer);
        return this;
    }

    /**
     * Remove a metric writer.
     *
     * @param writer Metric writer to remove
     * @return true if the writer was found and removed
     */
    public boolean removeWriter(MetricWriter writer) {
        return writers.remove(writer);
    }

    /**
     * Get all registered writers.
     *
     * @return List of writers
     */
    public List<MetricWriter> getWriters() {
        return new ArrayList<>(writers);
    }

    // ========== Metric Logging ==========

    /**
     * Log a scalar metric.
     *
     * @param tag   Metric name
     * @param value Metric value
     * @param step  Step number
     */
    public void logScalar(String tag, double value, int step) {
        if (!enabled || closed) {
            return;
        }

        if (shouldSkip(tag)) {
            return;
        }

        // Apply scope prefix
        String fullTag = applyScope(tag);

        // Track metric order
        loggedMetricOrder.putIfAbsent(fullTag, loggedMetricOrder.size());

        // Write to all writers
        for (MetricWriter writer : writers) {
            try {
                writer.writeScalar(fullTag, value, step);
            } catch (Exception e) {
                System.err.println("Error writing metric " + fullTag + ": " + e.getMessage());
            }
        }
    }

    /**
     * Log a scalar metric using current step.
     *
     * @param tag   Metric name
     * @param value Metric value
     */
    public void logScalar(String tag, double value) {
        logScalar(tag, value, currentStep);
    }

    /**
     * Log multiple scalar metrics.
     *
     * @param metrics Map of metric names to values
     * @param step    Step number
     */
    public void logScalars(Map<String, Double> metrics, int step) {
        if (!enabled || closed || metrics == null) {
            return;
        }

        for (Map.Entry<String, Double> entry : metrics.entrySet()) {
            logScalar(entry.getKey(), entry.getValue(), step);
        }
    }

    /**
     * Log multiple scalar metrics with a prefix.
     *
     * @param prefix  Prefix to add to all metric names
     * @param metrics Map of metric names to values
     * @param step    Step number
     */
    public void logScalars(String prefix, Map<String, Double> metrics, int step) {
        if (!enabled || closed || metrics == null) {
            return;
        }

        startScope(prefix);
        logScalars(metrics, step);
        endScope();
    }

    /**
     * Log a histogram metric.
     *
     * @param tag    Metric name
     * @param values Values for the histogram
     * @param step   Step number
     */
    public void logHistogram(String tag, double[] values, int step) {
        if (!enabled || closed) {
            return;
        }

        String fullTag = applyScope(tag);

        for (MetricWriter writer : writers) {
            if (writer.supportsType("histogram")) {
                try {
                    writer.writeHistogram(fullTag, values, step);
                } catch (Exception e) {
                    System.err.println("Error writing histogram " + fullTag + ": " + e.getMessage());
                }
            }
        }
    }

    /**
     * Log histogram statistics.
     *
     * @param tag   Metric name
     * @param mean  Mean value
     * @param std   Standard deviation
     * @param count Sample count
     * @param min   Minimum value
     * @param max   Maximum value
     * @param step  Step number
     */
    public void logHistogramStats(String tag, double mean, double std,
                                   int count, double min, double max, int step) {
        if (!enabled || closed) {
            return;
        }

        String fullTag = applyScope(tag);

        for (MetricWriter writer : writers) {
            if (writer.supportsType("histogram")) {
                try {
                    writer.writeHistogramStats(fullTag, mean, std, count, min, max, step);
                } catch (Exception e) {
                    System.err.println("Error writing histogram stats " + fullTag + ": " + e.getMessage());
                }
            }
        }
    }

    /**
     * Log an image.
     *
     * @param tag  Metric name
     * @param data Image data
     * @param step Step number
     */
    public void logImage(String tag, byte[] data, int step) {
        if (!enabled || closed) {
            return;
        }

        String fullTag = applyScope(tag);

        for (MetricWriter writer : writers) {
            if (writer.supportsType("image")) {
                try {
                    writer.writeImage(fullTag, data, step);
                } catch (Exception e) {
                    System.err.println("Error writing image " + fullTag + ": " + e.getMessage());
                }
            }
        }
    }

    /**
     * Log a text message.
     *
     * @param tag  Message tag
     * @param text Text content
     * @param step Step number
     */
    public void logText(String tag, String text, int step) {
        if (!enabled || closed) {
            return;
        }

        String fullTag = applyScope(tag);

        for (MetricWriter writer : writers) {
            if (writer.supportsType("text")) {
                try {
                    writer.writeText(fullTag, text, step);
                } catch (Exception e) {
                    System.err.println("Error writing text " + fullTag + ": " + e.getMessage());
                }
            }
        }
    }

    // ========== Epoch Logging ==========

    /**
     * Log epoch-level metrics.
     *
     * <p>
     * This method processes epoch metrics and logs them appropriately,
     * separating training and validation metrics.
     * </p>
     *
     * @param epoch   Epoch number
     * @param metrics Epoch metrics map
     */
    public void logEpoch(int epoch, Map<String, Double> metrics) {
        if (!enabled || closed || metrics == null) {
            return;
        }

        // Calculate global step
        int epochStep = epoch * config.getnStepsPerEpoch();

        // Separate training and validation metrics
        Map<String, Double> trainMetrics = new HashMap<>();
        Map<String, Double> valMetrics = new HashMap<>();

        for (Map.Entry<String, Double> entry : metrics.entrySet()) {
            String key = entry.getKey();

            // Skip internal metrics
            if (key.endsWith("_sum") || key.endsWith("_count")) {
                continue;
            }

            if (key.startsWith("val_") || key.startsWith("validation_")) {
                valMetrics.put(key, entry.getValue());
            } else {
                trainMetrics.put(key, entry.getValue());
            }
        }

        // Log training metrics
        if (!trainMetrics.isEmpty()) {
            currentScope = "train";
            logScalars(trainMetrics, epochStep);
        }

        // Log validation metrics
        if (!valMetrics.isEmpty()) {
            currentScope = "val";
            logScalars(valMetrics, epochStep);
        }

        // Log timing metrics
        Double epochTime = metrics.get("epoch_time");
        if (epochTime != null) {
            logScalar("time/epoch", epochTime / 1000.0, epochStep);  // Convert to seconds
        }

        // Log learning rate
        Double lr = metrics.get("learning_rate");
        if (lr != null) {
            logScalar("lr", lr, epochStep);
        }

        currentScope = "";
        currentStep = epochStep;

        // Print epoch summary to console
        printEpochSummary(epoch, trainMetrics, valMetrics);

        // Flush all writers
        flush();
    }

    /**
     * Print a summary of the epoch to console.
     */
    private void printEpochSummary(int epoch, Map<String, Double> trainMetrics,
                                   Map<String, Double> valMetrics) {
        StringBuilder sb = new StringBuilder();

        sb.append(String.format("Epoch %3d |", epoch + 1));

        // Print key training metrics
        for (Map.Entry<String, Double> entry : trainMetrics.entrySet()) {
            String key = entry.getKey();
            if (isKeyMetric(key)) {
                sb.append(String.format(" %s: %.4f", key, entry.getValue()));
            }
        }

        // Print validation metrics if available
        if (!valMetrics.isEmpty()) {
            sb.append(" | Val:");
            for (Map.Entry<String, Double> entry : valMetrics.entrySet()) {
                String key = entry.getKey().replace("val_", "").replace("validation_", "");
                if (isKeyMetric(key)) {
                    sb.append(String.format(" %s: %.4f", key, entry.getValue()));
                }
            }
        }

        System.out.println(sb.toString());
    }

    /**
     * Check if a metric key is a "key" metric to display.
     */
    private boolean isKeyMetric(String key) {
        return key.contains("loss") ||
               key.contains("accuracy") ||
               key.contains("error") ||
               key.contains("reward");
    }

    // ========== Scope Management ==========

    /**
     * Start a new scope for metric grouping.
     *
     * @param name Scope name
     */
    public void startScope(String name) {
        if (currentScope.isEmpty()) {
            currentScope = name;
        } else {
            currentScope = currentScope + "/" + name;
        }

        for (MetricWriter writer : writers) {
            writer.startScope(name);
        }
    }

    /**
     * End the current scope.
     */
    public void endScope() {
        int lastSlash = currentScope.lastIndexOf('/');
        if (lastSlash > 0) {
            currentScope = currentScope.substring(0, lastSlash);
        } else {
            currentScope = "";
        }

        for (MetricWriter writer : writers) {
            writer.endScope();
        }
    }

    /**
     * Apply the current scope to a metric tag.
     */
    private String applyScope(String tag) {
        if (currentScope.isEmpty()) {
            return tag;
        }
        return currentScope + "/" + tag;
    }

    // ========== Metric Filtering ==========

    /**
     * Add a metric to skip during logging.
     *
     * @param metric Metric name pattern (supports wildcards)
     */
    public void skipMetric(String metric) {
        skipMetrics.add(metric);
    }

    /**
     * Remove a metric from the skip list.
     *
     * @param metric Metric name pattern
     */
    public void unskipMetric(String metric) {
        skipMetrics.remove(metric);
    }

    /**
     * Check if a metric should be skipped.
     */
    private boolean shouldSkip(String metric) {
        for (String pattern : skipMetrics) {
            if (matchesPattern(metric, pattern)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Simple pattern matching for metric names.
     */
    private boolean matchesPattern(String metric, String pattern) {
        if (pattern.equals("*")) {
            return true;
        }
        if (pattern.endsWith("*")) {
            String prefix = pattern.substring(0, pattern.length() - 1);
            return metric.startsWith(prefix);
        }
        return metric.equals(pattern);
    }

    /**
     * Set display name for a metric.
     *
     * @param metric    Metric name
     * @param dispName  Display name
     */
    public void setMetricDisplayName(String metric, String dispName) {
        metricDisplayNames.put(metric, dispName);
    }

    /**
     * Get display name for a metric.
     */
    public String getMetricDisplayName(String metric) {
        return metricDisplayNames.getOrDefault(metric, metric);
    }

    // ========== Lifecycle ==========

    /**
     * Flush all writers.
     */
    public void flush() {
        for (MetricWriter writer : writers) {
            try {
                writer.flush();
            } catch (Exception e) {
                System.err.println("Error flushing writer: " + e.getMessage());
            }
        }
    }

    /**
     * Close the logger and all writers.
     */
    public void close() {
        if (closed) {
            return;
        }

        flush();

        for (MetricWriter writer : writers) {
            try {
                writer.close();
            } catch (Exception e) {
                System.err.println("Error closing writer: " + e.getMessage());
            }
        }

        writers.clear();
        closed = true;
    }

    // ========== Utility Methods ==========

    /**
     * Update the current step counter.
     *
     * @param step New step value
     */
    public void setStep(int step) {
        this.currentStep = step;
    }

    /**
     * Get the current step counter.
     *
     * @return Current step
     */
    public int getStep() {
        return currentStep;
    }

    /**
     * Get elapsed time since logger creation.
     *
     * @return Elapsed time in milliseconds
     */
    public long getElapsedTime() {
        return System.currentTimeMillis() - startTime;
    }

    /**
     * Get the order in which metrics have been logged.
     *
     * @return Map of metric names to order index
     */
    public LinkedHashMap<String, Integer> getLoggedMetricOrder() {
        return new LinkedHashMap<>(loggedMetricOrder);
    }

    /**
     * Check if the logger is enabled.
     */
    public boolean isEnabled() {
        return enabled;
    }

    /**
     * Check if the logger has been closed.
     */
    public boolean isClosed() {
        return closed;
    }
}
