/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Standard output logger.
 *
 * <p>兼容旧的 Java API：把每次 {@code record} 的值累积到一个列表，
 * {@code dump} 时打印均值。</p>
 */
public class StdOutLogger implements Logger {

    private final Map<String, List<Float>> records = new LinkedHashMap<>();
    private long currentStep = 0;
    private int level = INFO;

    @Override
    public void record(String key, Object value) {
        records.computeIfAbsent(key, k -> new ArrayList<>()).add(toFloat(value));
    }

    @Override
    public void record(String key, Object value, String[] exclude) {
        records.computeIfAbsent(key, k -> new ArrayList<>()).add(toFloat(value));
    }

    @Override
    public void recordMean(String key, Float value, String[] exclude) {
        if (value == null) {
            return;
        }
        List<Float> l = records.computeIfAbsent(key, k -> new ArrayList<>());
        float sum = 0;
        for (float v : l) {
            sum += v;
        }
        float mean = l.isEmpty() ? 0f : sum / l.size();
        l.clear();
        l.add(mean * l.size() / Math.max(1, l.size()) + value / Math.max(1, l.size()));
    }

    @Override
    public void recordText(String text) {
        System.out.println(text);
    }

    @Override
    public void dump() {
        dump(currentStep);
    }

    @Override
    public void dump(long step) {
        this.currentStep = step;

        if (records.isEmpty()) {
            return;
        }

        System.out.println("============================================================");
        System.out.println("Step: " + step);

        records.forEach((key, values) -> {
            if (!values.isEmpty()) {
                float mean = 0;
                for (float v : values) {
                    mean += v;
                }
                mean /= values.size();
                System.out.printf("%-40s: %10.4f%n", key, mean);
            }
        });

        System.out.println("============================================================");
        records.clear();
    }

    @Override
    public void recordHistogram(String key, float[] values) {
    }

    @Override
    public void recordDistribution(String key, float[] values) {
    }

    @Override
    public void log(String[] args, int level) {
        if (this.level <= level) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < args.length; i++) {
                if (i > 0) {
                    sb.append(' ');
                }
                sb.append(args[i]);
            }
            System.out.println(sb);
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
        Map<String, Object> out = new LinkedHashMap<>();
        records.forEach((k, v) -> {
            if (!v.isEmpty()) {
                float sum = 0;
                for (float x : v) {
                    sum += x;
                }
                out.put(k, sum / v.size());
            }
        });
        return out;
    }

    private static float toFloat(Object v) {
        return (v instanceof Number) ? ((Number) v).floatValue() : 0f;
    }
}
