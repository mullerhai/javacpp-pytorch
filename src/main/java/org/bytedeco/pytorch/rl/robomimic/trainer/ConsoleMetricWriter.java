/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's console metric writer.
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
 * Metric writer that outputs to the console (stdout/stderr).
 *
 * <p>
 * This writer prints scalar metrics in a human-readable format,
 * making it useful for real-time monitoring of training progress.
 * </p>
 *
 * <h2>Example Output</h2>
 *
 * <pre>{@code
 * [Step 100] loss: 0.5234 | accuracy: 0.8734 | lr: 0.0001
 * }</pre>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * ConsoleMetricWriter writer = new ConsoleMetricWriter();
 * writer.setFormat(ConsoleMetricWriter.Format.VERBOSE);
 * writer.writeScalar("loss", 0.5, 100);
 * }</pre>
 *
 * @see MetricWriter
 * @see FileMetricWriter
 */
public class ConsoleMetricWriter implements MetricWriter {

    /**
     * Output format for console writer.
     */
    public enum Format {
        /** Compact single-line format */
        COMPACT,
        /** Standard format with step prefix */
        STANDARD,
        /** Verbose format with timestamp */
        VERBOSE
    }

    // ========== Configuration ==========

    /** Output format */
    private Format format = Format.STANDARD;

    /** Print to stderr instead of stdout */
    private boolean useErrorStream = false;

    /** Enable colored output */
    private boolean enableColors = true;

    /** Show step counter */
    private boolean showStep = true;

    /** Show timestamp */
    private boolean showTimestamp = false;

    /** Decimal precision for values */
    private int precision = 4;

    // ========== State ==========

    /** Last values for each tag (for delta computation) */
    private final Map<String, Double> lastValues = new ConcurrentHashMap<>();

    /** Buffer for batched output */
    private final StringBuilder buffer = new StringBuilder();

    /** Buffer flush threshold */
    private int bufferFlushThreshold = 10;

    /** Current buffer count */
    private int bufferCount = 0;

    // ========== Constructors ==========

    /**
     * Create a new console metric writer with default settings.
     */
    public ConsoleMetricWriter() {
        // Use defaults
    }

    /**
     * Create a new console metric writer with specified format.
     *
     * @param format Output format
     */
    public ConsoleMetricWriter(Format format) {
        this.format = format;
    }

    // ========== Configuration Methods ==========

    /**
     * Set the output format.
     *
     * @param format Output format
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setFormat(Format format) {
        this.format = format;
        return this;
    }

    /**
     * Set whether to use stderr for output.
     *
     * @param useError Whether to use stderr
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setUseErrorStream(boolean useError) {
        this.useErrorStream = useError;
        return this;
    }

    /**
     * Set whether to enable colored output.
     *
     * @param enable Whether to enable colors
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setEnableColors(boolean enable) {
        this.enableColors = enable && isColorSupported();
        return this;
    }

    /**
     * Set whether to show the step counter.
     *
     * @param show Whether to show step
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setShowStep(boolean show) {
        this.showStep = show;
        return this;
    }

    /**
     * Set whether to show timestamps.
     *
     * @param show Whether to show timestamp
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setShowTimestamp(boolean show) {
        this.showTimestamp = show;
        return this;
    }

    /**
     * Set decimal precision for values.
     *
     * @param precision Number of decimal places
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setPrecision(int precision) {
        this.precision = Math.max(0, precision);
        return this;
    }

    /**
     * Set the buffer flush threshold.
     *
     * @param threshold Number of writes before flush
     * @return This writer for chaining
     */
    public ConsoleMetricWriter setBufferFlushThreshold(int threshold) {
        this.bufferFlushThreshold = threshold;
        return this;
    }

    // ========== MetricWriter Implementation ==========

    @Override
    public void writeScalar(String tag, double value, int step) {
        String output = formatScalarOutput(tag, value, step, null);
        print(output);
        lastValues.put(tag, value);

        bufferCount++;
        if (bufferCount >= bufferFlushThreshold) {
            flush();
        }
    }

    @Override
    public void writeScalar(String tag, double value, int step, long wallTime) {
        String output = formatScalarOutput(tag, value, step, wallTime);
        print(output);
        lastValues.put(tag, value);
    }

    @Override
    public void flush() {
        if (buffer.length() > 0) {
            System.out.print(buffer.toString());
            buffer.setLength(0);
        }
        bufferCount = 0;
    }

    @Override
    public void reset() {
        lastValues.clear();
        buffer.setLength(0);
        bufferCount = 0;
    }

    // ========== Format Methods ==========

    /**
     * Format a scalar metric for output.
     *
     * @param tag      Metric tag
     * @param value    Metric value
     * @param step     Step number
     * @param wallTime Wall time (null for current time)
     * @return Formatted output string
     */
    protected String formatScalarOutput(String tag, double value, int step, Long wallTime) {
        StringBuilder sb = new StringBuilder();

        switch (format) {
            case COMPACT:
                formatCompact(sb, tag, value);
                break;
            case VERBOSE:
                formatVerbose(sb, tag, value, step, wallTime);
                break;
            case STANDARD:
            default:
                formatStandard(sb, tag, value, step);
                break;
        }

        return sb.toString();
    }

    /**
     * Format in compact style: "tag: value"
     */
    private void formatCompact(StringBuilder sb, String tag, double value) {
        if (enableColors) {
            sb.append(colorize(tag, AnsiColor.CYAN));
            sb.append(": ");
            sb.append(formatValue(value));
            sb.append(" | ");
        } else {
            sb.append(tag);
            sb.append(": ");
            sb.append(formatValue(value));
            sb.append(" | ");
        }
    }

    /**
     * Format in standard style: "[Step N] tag: value"
     */
    private void formatStandard(StringBuilder sb, String tag, double value, int step) {
        sb.append("[");

        if (showStep) {
            if (enableColors) {
                sb.append(colorize("Step", AnsiColor.GREEN));
            } else {
                sb.append("Step");
            }
            sb.append(" ");
            sb.append(step);
            sb.append("] ");
        }

        if (enableColors) {
            sb.append(colorize(tag, AnsiColor.CYAN));
        } else {
            sb.append(tag);
        }
        sb.append(": ");
        sb.append(formatValue(value));
        sb.append("\n");
    }

    /**
     * Format in verbose style with timestamp.
     */
    private void formatVerbose(StringBuilder sb, String tag, double value,
                               int step, Long wallTime) {
        if (showTimestamp || wallTime != null) {
            long time = wallTime != null ? wallTime : System.currentTimeMillis();
            sb.append("[");
            sb.append(formatTime(time));
            sb.append("] ");
        }

        if (showStep) {
            sb.append("[Step ");
            sb.append(step);
            sb.append("] ");
        }

        if (enableColors) {
            sb.append(colorize(tag, AnsiColor.CYAN));
        } else {
            sb.append(tag);
        }
        sb.append(": ");
        sb.append(formatValue(value));

        // Show delta from last value
        Double lastValue = lastValues.get(tag);
        if (lastValue != null) {
            double delta = value - lastValue;
            sb.append(" (");
            if (delta > 0) {
                if (enableColors) {
                    sb.append(colorize("+", AnsiColor.RED));
                } else {
                    sb.append("+");
                }
            }
            sb.append(formatValue(delta));
            sb.append(")");
        }

        sb.append("\n");
    }

    // ========== Utility Methods ==========

    /**
     * Format a numeric value with the configured precision.
     *
     * @param value The value to format
     * @return Formatted string
     */
    protected String formatValue(double value) {
        if (Double.isNaN(value) || Double.isInfinite(value)) {
            return String.valueOf(value);
        }

        String format = "%." + precision + "f";
        return String.format(format, value);
    }

    /**
     * Format a timestamp.
     *
     * @param timeMs Time in milliseconds
     * @return Formatted time string
     */
    protected String formatTime(long timeMs) {
        long seconds = (timeMs / 1000) % 60;
        long minutes = (timeMs / (1000 * 60)) % 60;
        long hours = (timeMs / (1000 * 60 * 60)) % 24;
        return String.format("%02d:%02d:%02d", hours, minutes, seconds);
    }

    /**
     * Print a message to the configured output stream.
     *
     * @param message The message to print
     */
    protected void print(String message) {
        if (useErrorStream) {
            System.err.print(message);
        } else {
            System.out.print(message);
        }
    }

    /**
     * Check if the terminal supports colors.
     *
     * @return true if colors are supported
     */
    private boolean isColorSupported() {
        String term = System.getenv("TERM");
        return term != null && !term.equals("dumb");
    }

    /**
     * ANSI color codes for terminal output.
     */
    private enum AnsiColor {
        RESET("\u001B[0m"),
        BLACK("\u001B[30m"),
        RED("\u001B[31m"),
        GREEN("\u001B[32m"),
        YELLOW("\u001B[33m"),
        BLUE("\u001B[34m"),
        CYAN("\u001B[36m"),
        WHITE("\u001B[37m");

        private final String code;

        AnsiColor(String code) {
            this.code = code;
        }
    }

    /**
     * Apply color to a string.
     *
     * @param text  Text to colorize
     * @param color Color to apply
     * @return Colorized string
     */
    protected String colorize(String text, AnsiColor color) {
        if (!enableColors) {
            return text;
        }
        return color.code + text + AnsiColor.RESET.code;
    }

    // ========== Interface Methods ==========

    @Override
    public String getName() {
        return "ConsoleMetricWriter";
    }

    @Override
    public String getDestination() {
        return useErrorStream ? "stderr" : "stdout";
    }

    @Override
    public void close() {
        flush();
    }
}
