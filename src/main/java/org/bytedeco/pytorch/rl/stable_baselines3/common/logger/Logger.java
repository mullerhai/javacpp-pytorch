/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.Map;

/**
 * The logger interface.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:477-640}
 * （{@code class Logger}）。</b></p>
 *
 * <p>Python 的 {@code Logger} 是一个<b>具体类</b>，持有 {@code output_formats}
 * 列表。本 Java 版把接口与实现拆开：</p>
 * <ul>
 *   <li>{@code Logger} —— 接口，声明 Python {@code Logger} 的全部公开能力；</li>
 *   <li>{@link SB3Logger} —— 具体实现，1:1 复刻 Python 的
 *       {@code name_to_value} / {@code name_to_count} / {@code name_to_excluded}
 *       三张表以及 {@code output_formats} 分发逻辑。</li>
 * </ul>
 *
 * <p>日志级别常量与 Python 完全一致：
 * {@code DEBUG=10, INFO=20, WARN=30, ERROR=40, DISABLED=50}。</p>
 */
public interface Logger extends AutoCloseable {

    /** {@code DEBUG = 10} */
    int DEBUG = 10;
    /** {@code INFO = 20} */
    int INFO = 20;
    /** {@code WARN = 30} */
    int WARN = 30;
    /** {@code ERROR = 40} */
    int ERROR = 40;
    /** {@code DISABLED = 50} */
    int DISABLED = 50;

    /**
     * Log a value of some diagnostic.
     * Call this once for each diagnostic quantity, each iteration.
     * If called many times, last value will be used.
     *
     * @param key   save to log this key
     * @param value save to log this value
     */
    void record(String key, Object value);

    /**
     * Log a value of some diagnostic, excluding some output formats.
     *
     * @param key     save to log this key
     * @param value   save to log this value
     * @param exclude outputs to be excluded
     */
    void record(String key, Object value, String[] exclude);

    /**
     * The same as {@link #record(String, Object)}, but if called many times, values averaged.
     *
     * @param key     save to log this key
     * @param value   save to log this value；{@code null} 时直接返回
     * @param exclude outputs to be excluded
     */
    void recordMean(String key, Float value, String[] exclude);

    /**
     * Write all of the diagnostics from the current iteration.
     *
     * @param step the global step
     */
    void dump(long step);

    /**
     * Write the sequence of args, with no separators, to the console and output files.
     *
     * @param args  the arguments to log
     * @param level the logging level
     */
    void log(String[] args, int level);

    /**
     * Write the sequence of args using the DEBUG level.
     *
     * @param args the arguments to log
     */
    default void debug(String[] args) {
        log(args, DEBUG);
    }

    /**
     * Write the sequence of args using the INFO level.
     *
     * @param args the arguments to log
     */
    default void info(String[] args) {
        log(args, INFO);
    }

    /**
     * Write the sequence of args using the WARN level.
     *
     * @param args the arguments to log
     */
    default void warn(String[] args) {
        log(args, WARN);
    }

    /**
     * Write the sequence of args using the ERROR level.
     *
     * @param args the arguments to log
     */
    default void error(String[] args) {
        log(args, ERROR);
    }

    /**
     * Set logging threshold on current logger.
     *
     * @param level the logging level
     */
    void setLevel(int level);

    /**
     * Get directory that log files are being written to.
     *
     * @return the logging directory, or {@code null}
     */
    String getDir();

    /** Close owned resources. */
    @Override
    void close();

    // ── convenience overloads kept for the pre-existing Java API ──────────

    /**
     * @param key   the metric name
     * @param value the metric value
     */
    default void record(String key, float value) {
        record(key, (Object) value);
    }

    /**
     * @param key     the metric name
     * @param value   the metric value
     * @param exclude whether to exclude this value from the output
     */
    default void record(String key, float value, boolean exclude) {
        record(key, (Object) value, exclude ? new String[]{"stdout", "log", "json", "csv", "tensorboard"} : null);
    }

    /**
     * @param text the text message
     */
    default void recordText(String text) {
        log(new String[]{text}, INFO);
    }

    /** Dump at the current step. */
    default void dump() {
        dump(0L);
    }

    /**
     * @param key    the metric name
     * @param values the samples
     */
    void recordHistogram(String key, float[] values);

    /**
     * @param key    the metric name
     * @param values the samples
     */
    void recordDistribution(String key, float[] values);

    /**
     * Helper function to convert str to tuple of str.
     *
     * @param stringOrTuple the value to normalize
     * @return a tuple of strings
     */
    static String[] toTuple(String stringOrTuple) {
        if (stringOrTuple == null) {
            return new String[]{""};
        }
        return new String[]{stringOrTuple};
    }

    /**
     * Helper function to convert str to tuple of str.
     *
     * @param stringOrTuple the value to normalize
     * @return a tuple of strings
     */
    static String[] toTuple(String[] stringOrTuple) {
        if (stringOrTuple == null) {
            return new String[]{""};
        }
        return stringOrTuple;
    }

    /**
     * @return the recorded key/value pairs of the current iteration
     */
    Map<String, Object> getValues();
}
