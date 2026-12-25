/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's metric writer interface.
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

/**
 * Interface for writing training metrics to various output destinations.
 *
 * <p>
 * Implementations of this interface can write metrics to console,
 * files, TensorBoard, or any other destination. This allows for
 * flexible metric logging that can be configured at runtime.
 * </p>
 *
 * <h2>Usage Example</h2>
 *
 * <pre>{@code
 * // Console writer
 * MetricWriter consoleWriter = new ConsoleMetricWriter();
 *
 * // File writer
 * MetricWriter fileWriter = new FileMetricWriter("logs/training.csv");
 *
 * // Combined writer
 * CompositeMetricWriter composite = new CompositeMetricWriter();
 * composite.addWriter(consoleWriter);
 * composite.addWriter(fileWriter);
 *
 * // Write metrics
 * composite.writeScalar("loss", 0.5, 100);
 * composite.writeScalar("accuracy", 0.9, 100);
 * }</pre>
 *
 * @see TrainingLogger
 * @see ConsoleMetricWriter
 * @see FileMetricWriter
 */
public interface MetricWriter {

    // ========== Scalar Metrics ==========

    /**
     * Write a scalar metric.
     *
     * @param tag  Metric name/identifier
     * @param value Metric value
     * @param step Global step counter
     */
    void writeScalar(String tag, double value, int step);

    /**
     * Write a scalar metric with a custom wall time.
     *
     * @param tag     Metric name/identifier
     * @param value   Metric value
     * @param step    Global step counter
     * @param wallTime Wall time in milliseconds (0 for current time)
     */
    default void writeScalar(String tag, double value, int step, long wallTime) {
        writeScalar(tag, value, step);
    }

    // ========== Histogram Metrics ==========

    /**
     * Write a histogram metric.
     *
     * @param tag   Metric name/identifier
     * @param values Array of values for the histogram
     * @param step  Global step counter
     */
    default void writeHistogram(String tag, double[] values, int step) {
        // Default implementation does nothing
        // Subclasses can override to provide histogram support
    }

    /**
     * Write a histogram metric with statistics.
     *
     * @param tag     Metric name/identifier
     * @param mean    Mean of the distribution
     * @param std     Standard deviation
     * @param count   Number of samples
     * @param min     Minimum value
     * @param max     Maximum value
     * @param step    Global step counter
     */
    default void writeHistogramStats(String tag, double mean, double std,
                                     int count, double min, double max, int step) {
        // Default implementation does nothing
    }

    // ========== Image Metrics ==========

    /**
     * Write an image metric.
     *
     * @param tag  Metric name/identifier
     * @param data Image data (e.g., PNG bytes)
     * @param step Global step counter
     */
    default void writeImage(String tag, byte[] data, int step) {
        // Default implementation does nothing
        // Subclasses can override to provide image support
    }

    /**
     * Write an image metric with dimensions.
     *
     * @param tag     Metric name/identifier
     * @param data    Image data
     * @param height  Image height
     * @param width   Image width
     * @param channels Number of channels
     * @param step    Global step counter
     */
    default void writeImage(String tag, byte[] data, int height, int width,
                           int channels, int step) {
        writeImage(tag, data, step);
    }

    // ========== Text/Message ==========

    /**
     * Write a text message or summary.
     *
     * @param tag  Message identifier
     * @param text Text content
     * @param step Global step counter
     */
    default void writeText(String tag, String text, int step) {
        // Default implementation does nothing
    }

    // ========== Metadata ==========

    /**
     * Write a metadata tag for an entity.
     *
     * @param tag     Tag name
     * @param metadata Metadata content
     * @param step    Global step counter
     */
    default void writeMetadata(String tag, String metadata, int step) {
        // Default implementation does nothing
    }

    // ========== Grouping ==========

    /**
     * Start a scope for grouping metrics.
     *
     * <p>
     * All metrics written after this call will be scoped under
     * the given name. Call {@link #endScope()} to exit the scope.
     * </p>
     *
     * @param name Scope name
     */
    default void startScope(String name) {
        // Default implementation does nothing
    }

    /**
     * End the current scope.
     */
    default void endScope() {
        // Default implementation does nothing
    }

    // ========== Lifecycle ==========

    /**
     * Flush any buffered writes to the output.
     *
     * <p>
     * This should be called periodically to ensure metrics are written.
     * </p>
     */
    default void flush() {
        // Default implementation does nothing
    }

    /**
     * Close the writer and release any resources.
     */
    default void close() {
        // Default implementation does nothing
    }

    /**
     * Reset the writer state.
     *
     * <p>
     * This should clear any buffers and prepare the writer for
     * a new logging session.
     * </p>
     */
    default void reset() {
        // Default implementation does nothing
    }

    // ========== Utility Methods ==========

    /**
     * Get the writer name for identification.
     *
     * @return Writer name
     */
    default String getName() {
        return getClass().getSimpleName();
    }

    /**
     * Check if this writer supports a specific metric type.
     *
     * @param type Metric type ("scalar", "histogram", "image", "text")
     * @return true if the type is supported
     */
    default boolean supportsType(String type) {
        switch (type) {
            case "scalar":
                return true;
            case "histogram":
            case "image":
            case "text":
                return false;
            default:
                return false;
        }
    }

    /**
     * Get the output destination description.
     *
     * @return Description of where metrics are written
     */
    default String getDestination() {
        return "Unknown";
    }
}
