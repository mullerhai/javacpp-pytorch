/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's file metric writer.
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

import java.io.*;
import java.nio.file.*;
import java.text.SimpleDateFormat;
import java.util.*;

/**
 * Metric writer that outputs to a file.
 *
 * <p>
 * This writer supports multiple output formats:
 * <ul>
 *   <li>CSV format for easy analysis in spreadsheets</li>
 *   <li>JSON format for structured data</li>
 *   <li>Plain text format for readability</li>
 * </ul>
 * </p>
 *
 * <h2>CSV Format Example</h2>
 *
 * <pre>{@code
 * step,loss,accuracy,lr
 * 0,1.2345,0.1234,0.0010
 * 100,0.9876,0.4567,0.0010
 * 200,0.7654,0.6789,0.0009
 * }</pre>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * FileMetricWriter writer = new FileMetricWriter("logs/training.csv");
 * writer.setFormat(FileMetricWriter.Format.CSV);
 * writer.writeScalar("loss", 0.5, 100);
 * writer.close();
 * }</pre>
 *
 * @see MetricWriter
 * @see ConsoleMetricWriter
 */
public class FileMetricWriter implements MetricWriter {

    /**
     * Output format for file writer.
     */
    public enum Format {
        /** Comma-separated values */
        CSV,
        /** JSON Lines format */
        JSON,
        /** Key-value pairs per line */
        TEXT,
        /** TensorBoard-compatible TFEvent format (stub) */
        TENSORBOARD
    }

    // ========== Configuration ==========

    /** Output file path */
    private final String filePath;

    /** Output format */
    private Format format = Format.CSV;

    /** Whether to append to existing file */
    private boolean append = false;

    /** Whether to write headers */
    private boolean writeHeaders = true;

    /** CSV delimiter */
    private String delimiter = ",";

    /** Include timestamp in entries */
    private boolean includeTimestamp = true;

    /** Auto-flush on each write */
    private boolean autoFlush = false;

    // ========== State ==========

    /** File writer */
    private PrintWriter writer;

    /** Buffered writer for raw access */
    private BufferedWriter bufferedWriter;

    /** Set of seen tags (for CSV headers) */
    private final Set<String> seenTags = new LinkedHashSet<>();

    /** Lock for thread safety */
    private final Object fileLock = new Object();

    /** Whether the file is open */
    private boolean isOpen = false;

    /** File creation time */
    private long fileCreationTime;

    /** Current line count */
    private int lineCount = 0;

    // ========== Constructors ==========

    /**
     * Create a new file metric writer.
     *
     * @param filePath Path to the output file
     */
    public FileMetricWriter(String filePath) {
        this.filePath = filePath;
    }

    /**
     * Create a new file metric writer with specified format.
     *
     * @param filePath Path to the output file
     * @param format   Output format
     */
    public FileMetricWriter(String filePath, Format format) {
        this.filePath = filePath;
        this.format = format;
    }

    // ========== Configuration Methods ==========

    /**
     * Set the output format.
     *
     * @param format Output format
     * @return This writer for chaining
     */
    public FileMetricWriter setFormat(Format format) {
        this.format = format;
        return this;
    }

    /**
     * Set whether to append to existing file.
     *
     * @param append Whether to append
     * @return This writer for chaining
     */
    public FileMetricWriter setAppend(boolean append) {
        this.append = append;
        return this;
    }

    /**
     * Set whether to write CSV headers.
     *
     * @param writeHeaders Whether to write headers
     * @return This writer for chaining
     */
    public FileMetricWriter setWriteHeaders(boolean writeHeaders) {
        this.writeHeaders = writeHeaders;
        return this;
    }

    /**
     * Set the CSV delimiter.
     *
     * @param delimiter Delimiter character
     * @return This writer for chaining
     */
    public FileMetricWriter setDelimiter(String delimiter) {
        this.delimiter = delimiter;
        return this;
    }

    /**
     * Set whether to include timestamps.
     *
     * @param include Whether to include timestamps
     * @return This writer for chaining
     */
    public FileMetricWriter setIncludeTimestamp(boolean include) {
        this.includeTimestamp = include;
        return this;
    }

    /**
     * Set whether to auto-flush on each write.
     *
     * @param autoFlush Whether to auto-flush
     * @return This writer for chaining
     */
    public FileMetricWriter setAutoFlush(boolean autoFlush) {
        this.autoFlush = autoFlush;
        return this;
    }

    // ========== Lifecycle ==========

    /**
     * Initialize the file and open for writing.
     *
     * @throws IOException if file cannot be opened
     */
    protected void initialize() throws IOException {
        if (isOpen) {
            return;
        }

        // Create parent directories if needed
        Path path = Paths.get(filePath);
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }

        // Open file
        boolean fileExists = Files.exists(path);
        FileOutputStream fos = new FileOutputStream(filePath, append);
        bufferedWriter = new BufferedWriter(new OutputStreamWriter(fos, "UTF-8"));
        writer = new PrintWriter(bufferedWriter);

        fileCreationTime = System.currentTimeMillis();
        isOpen = true;

        // Write headers for CSV format
        if (format == Format.CSV && writeHeaders && !append && (!fileExists || append)) {
            writeCsvHeaders();
        }
    }

    /**
     * Write CSV headers.
     */
    private void writeCsvHeaders() {
        StringBuilder sb = new StringBuilder();
        if (includeTimestamp) {
            sb.append("timestamp").append(delimiter);
        }
        sb.append("step");
        writer.println(sb.toString());
    }

    @Override
    public void flush() {
        synchronized (fileLock) {
            if (writer != null) {
                writer.flush();
            }
        }
    }

    @Override
    public void close() {
        synchronized (fileLock) {
            if (writer != null) {
                writer.flush();
                writer.close();
                writer = null;
                bufferedWriter = null;
                isOpen = false;
            }
        }
    }

    @Override
    public void reset() {
        seenTags.clear();
        lineCount = 0;
    }

    // ========== MetricWriter Implementation ==========

    @Override
    public void writeScalar(String tag, double value, int step) {
        writeScalar(tag, value, step, 0);
    }

    @Override
    public void writeScalar(String tag, double value, int step, long wallTime) {
        try {
            initialize();
        } catch (IOException e) {
            System.err.println("Failed to initialize file writer: " + e.getMessage());
            return;
        }

        seenTags.add(tag);

        synchronized (fileLock) {
            switch (format) {
                case CSV:
                    writeCsvLine(tag, value, step, wallTime);
                    break;
                case JSON:
                    writeJsonLine(tag, value, step, wallTime);
                    break;
                case TEXT:
                    writeTextLine(tag, value, step, wallTime);
                    break;
                default:
                    writeCsvLine(tag, value, step, wallTime);
                    break;
            }

            if (autoFlush) {
                writer.flush();
            }
        }
    }

    @Override
    public void writeHistogramStats(String tag, double mean, double std,
                                     int count, double min, double max, int step) {
        try {
            initialize();
        } catch (IOException e) {
            System.err.println("Failed to initialize file writer: " + e.getMessage());
            return;
        }

        synchronized (fileLock) {
            if (format == Format.JSON) {
                StringBuilder sb = new StringBuilder();
                sb.append("{");
                sb.append("\"tag\":\"").append(tag).append("\",");
                sb.append("\"step\":").append(step).append(",");
                sb.append("\"type\":\"histogram\",");
                sb.append("\"mean\":").append(mean).append(",");
                sb.append("\"std\":").append(std).append(",");
                sb.append("\"count\":").append(count).append(",");
                sb.append("\"min\":").append(min).append(",");
                sb.append("\"max\":").append(max);
                sb.append("}");
                writer.println(sb.toString());
            }

            if (autoFlush) {
                writer.flush();
            }
        }
    }

    // ========== Format-Specific Writers ==========

    /**
     * Write a line in CSV format.
     *
     * <p>
     * CSV format stores each metric as a separate row with:
     * timestamp, step, tag, value
     * </p>
     */
    private void writeCsvLine(String tag, double value, int step, long wallTime) {
        StringBuilder sb = new StringBuilder();

        if (includeTimestamp) {
            long time = wallTime > 0 ? wallTime : System.currentTimeMillis();
            sb.append(time).append(delimiter);
        }

        sb.append(step).append(delimiter);
        sb.append("\"").append(tag).append("\"").append(delimiter);
        sb.append(value);

        writer.println(sb.toString());
        lineCount++;
    }

    /**
     * Write a line in JSON Lines format.
     *
     * <p>
     * JSON format stores each metric as a separate JSON object per line.
     * </p>
     */
    private void writeJsonLine(String tag, double value, int step, long wallTime) {
        StringBuilder sb = new StringBuilder();
        sb.append("{");

        if (includeTimestamp) {
            long time = wallTime > 0 ? wallTime : System.currentTimeMillis();
            sb.append("\"timestamp\":").append(time).append(",");
        }

        sb.append("\"step\":").append(step).append(",");
        sb.append("\"tag\":\"").append(escapeJson(tag)).append("\",");
        sb.append("\"value\":").append(value);
        sb.append("}");

        writer.println(sb.toString());
        lineCount++;
    }

    /**
     * Write a line in plain text format.
     */
    private void writeTextLine(String tag, double value, int step, long wallTime) {
        StringBuilder sb = new StringBuilder();

        if (includeTimestamp) {
            long time = wallTime > 0 ? wallTime : System.currentTimeMillis();
            SimpleDateFormat sdf = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss");
            sb.append("[").append(sdf.format(new Date(time))).append("] ");
        }

        sb.append("step=").append(step);
        sb.append(" ").append(tag).append("=").append(value);

        writer.println(sb.toString());
        lineCount++;
    }

    // ========== Utility Methods ==========

    /**
     * Escape a string for JSON output.
     */
    private String escapeJson(String s) {
        if (s == null) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':
                    sb.append("\\\"");
                    break;
                case '\\':
                    sb.append("\\\\");
                    break;
                case '\n':
                    sb.append("\\n");
                    break;
                case '\r':
                    sb.append("\\r");
                    break;
                case '\t':
                    sb.append("\\t");
                    break;
                default:
                    sb.append(c);
            }
        }
        return sb.toString();
    }

    /**
     * Get the current line count.
     *
     * @return Number of lines written
     */
    public int getLineCount() {
        return lineCount;
    }

    /**
     * Get the file path.
     *
     * @return Output file path
     */
    public String getFilePath() {
        return filePath;
    }

    // ========== Interface Methods ==========

    @Override
    public String getName() {
        return "FileMetricWriter";
    }

    @Override
    public String getDestination() {
        return filePath;
    }

    @Override
    public boolean supportsType(String type) {
        switch (type) {
            case "scalar":
                return true;
            case "histogram":
                return true;  // Via writeHistogramStats
            case "image":
            case "text":
                return false;
            default:
                return false;
        }
    }
}
