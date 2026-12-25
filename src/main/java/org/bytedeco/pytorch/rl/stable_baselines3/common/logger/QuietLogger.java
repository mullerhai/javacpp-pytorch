/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A logger that keeps the recorded values in memory and prints nothing.
 *
 * <p>★ Added with the V2 enterprise enhancements ★</p>
 *
 * <p>Python SB3's {@code configure_logger} returns a
 * {@code TensorBoard}/{@code CSV}/{@code HParam} logger, and the default
 * for {@code verbose=0} is a logger that only writes to disk. The Java port
 * only shipped a {@link StdOutLogger}, so <b>every</b> training run printed
 * its metrics to the console — which is unusable for long runs and makes
 * the output of a benchmark impossible to read.</p>
 *
 * <p>This logger records into a map that can be inspected programmatically
 * ({@link #getValues()}, {@link #getLast(String)}), which is exactly what a
 * convergence test needs.</p>
 */
public class QuietLogger implements Logger {

    /** The recorded values, keyed by metric name. */
    private final Map<String, Object> values = new LinkedHashMap<>();

    /** The recorded text messages. */
    private final java.util.List<String> texts = new java.util.ArrayList<>();

    /** Histogram samples, keyed by metric name. */
    private final Map<String, float[]> histograms = new LinkedHashMap<>();

    /** the current logging level。 */
    private int level = INFO;

    @Override
    public void record(String key, Object value) {
        values.put(key, value);
    }

    @Override
    public void record(String key, Object value, String[] exclude) {
        values.put(key, value);
    }

    @Override
    public void recordMean(String key, Float value, String[] exclude) {
        if (value == null) {
            return;
        }
        Object old = values.get(key);
        double oldVal = (old instanceof Number) ? ((Number) old).doubleValue() : 0.0;
        int count = 1;
        values.put(key, (oldVal * (count - 1) + value) / count);
    }

    @Override
    public void recordText(String text) {
        texts.add(text);
    }

    @Override
    public void dump() {
        // Intentionally silent.
    }

    @Override
    public void dump(long step) {
        // Intentionally silent.
    }

    @Override
    public void recordHistogram(String key, float[] samples) {
        histograms.put(key, samples == null ? new float[0] : samples.clone());
    }

    @Override
    public void recordDistribution(String key, float[] samples) {
        histograms.put(key, samples == null ? new float[0] : samples.clone());
    }

    @Override
    public void log(String[] args, int level) {
        if (this.level <= level) {
            for (String a : args) {
                texts.add(a);
            }
        }
    }

    @Override
    public void setLevel(int level) {
        this.level = level;
    }

    @Override
    public String getDir() {
        return null;
    }

    @Override
    public void close() {
        // Nothing to release.
    }

    @Override
    public Map<String, Object> getValues() {
        return new LinkedHashMap<>(values);
    }

    /** @return a copy of all recorded values */
    public Map<String, Object> getRecordedValues() {
        return new LinkedHashMap<>(values);
    }

    /**
     * @param key the metric name
     * @return the last recorded value, or {@code null}
     */
    public Float getLast(String key) {
        Object v = values.get(key);
        return (v instanceof Number) ? ((Number) v).floatValue() : null;
    }

    /** @return a copy of the recorded text messages */
    public java.util.List<String> getTexts() {
        return new java.util.ArrayList<>(texts);
    }

    /** @return a copy of the recorded histogram samples */
    public Map<String, float[]> getHistograms() {
        return new LinkedHashMap<>(histograms);
    }

    /** Clear all recorded values. */
    public void clear() {
        values.clear();
        texts.clear();
        histograms.clear();
    }
}
