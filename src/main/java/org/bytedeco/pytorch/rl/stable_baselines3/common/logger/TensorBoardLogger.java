/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * TensorBoard logger for visualization.
 *
 * <p>兼容旧的 Java API，内部复用
 * {@link org.bytedeco.pytorch.plot.tensorboard.SummaryWriter}（原生 TFRecord 输出，
 * 无需 Python 进程）。</p>
 */
public class TensorBoardLogger implements Logger {

    private final String logDir;
    private final String runName;
    private final Map<String, List<Float>> records = new LinkedHashMap<>();
    private long currentStep = 0;
    private int level = INFO;

    /** the underlying TensorBoard writer；创建失败时为 {@code null}。 */
    private org.bytedeco.pytorch.plot.tensorboard.SummaryWriter writer;

    public TensorBoardLogger(String logDir) {
        this(logDir, "run");
    }

    public TensorBoardLogger(String logDir, String runName) {
        this.logDir = logDir;
        this.runName = runName;

        try {
            writer = new org.bytedeco.pytorch.plot.tensorboard.SummaryWriter(logDir + "/" + runName);
        } catch (Exception e) {
            System.out.println("Warning: Could not create TensorBoard writer: " + e.getMessage());
            writer = null;
        }
    }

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
        l.add((mean * l.size() + value) / (l.size() + 1));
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

        if (writer != null) {
            records.forEach((key, values) -> {
                if (!values.isEmpty()) {
                    float mean = 0f;
                    for (Float v : values) {
                        mean += v;
                    }
                    mean /= values.size();
                    try {
                        writer.add_scalar(key, mean, step);
                    } catch (Exception e) {
                        System.out.println("Warning: TensorBoard write failed for '" + key + "': " + e.getMessage());
                    }
                }
            });
            try {
                writer.flush();
            } catch (Exception ignored) {
                // best effort
            }
        } else {
            new StdOutLogger().dump(step);
        }

        records.clear();
    }

    @Override
    public void recordHistogram(String key, float[] values) {
        if (writer != null) {
            try {
                writer.add_histogram(key, values, currentStep);
            } catch (Exception ignored) {
                // best effort
            }
        }
    }

    @Override
    public void recordDistribution(String key, float[] values) {
        if (writer != null) {
            try {
                writer.add_histogram(key, values, currentStep);
            } catch (Exception ignored) {
                // best effort
            }
        }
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
        return logDir;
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

    @Override
    public void close() {
        if (writer != null) {
            try {
                writer.close();
            } catch (Exception ignored) {
                // best effort
            }
        }
    }

    private static float toFloat(Object v) {
        return (v instanceof Number) ? ((Number) v).floatValue() : 0f;
    }
}
