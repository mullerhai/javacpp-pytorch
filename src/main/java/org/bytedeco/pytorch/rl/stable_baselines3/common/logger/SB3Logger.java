/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Concrete 1:1 implementation of Python SB3's {@code Logger} class.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:477-640}
 * （{@code class Logger}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class Logger:
 *     def __init__(self, folder, output_formats):
 *         self.name_to_value = defaultdict(float)
 *         self.name_to_count = defaultdict(int)
 *         self.name_to_excluded = {}
 *         self.level = INFO
 *         self.dir = folder
 *         self.output_formats = output_formats
 *
 *     def record(self, key, value, exclude=None):
 *         self.name_to_value[key] = value
 *         self.name_to_excluded[key] = self.to_tuple(exclude)
 *
 *     def record_mean(self, key, value, exclude=None):
 *         if value is None: return
 *         old_val, count = self.name_to_value[key], self.name_to_count[key]
 *         self.name_to_value[key] = old_val * count / (count + 1) + value / (count + 1)
 *         self.name_to_count[key] = count + 1
 *         self.name_to_excluded[key] = self.to_tuple(exclude)
 *
 *     def dump(self, step=0):
 *         if self.level == DISABLED: return
 *         for _format in self.output_formats:
 *             if isinstance(_format, KVWriter):
 *                 _format.write(self.name_to_value, self.name_to_excluded, step)
 *         self.name_to_value.clear()
 *         self.name_to_count.clear()
 *         self.name_to_excluded.clear()
 * }</pre>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>{@code record_mean} 使用<b>增量均值</b>公式，而非简单累加求均值；</li>
 *   <li>{@code dump} 之后三张表全部清空；</li>
 *   <li>{@code level == DISABLED} 时 {@code dump} 直接返回（不清空）。</li>
 * </ul>
 */
public class SB3Logger implements Logger {

    /** values this iteration。 */
    private final Map<String, Object> nameToValue = new LinkedHashMap<>();

    /** 累加计数（用于 {@code record_mean}）。 */
    private final Map<String, Integer> nameToCount = new LinkedHashMap<>();

    /** 每个 key 被排除的格式列表。 */
    private final Map<String, String[]> nameToExcluded = new LinkedHashMap<>();

    /** the current logging level。 */
    private int level = INFO;

    /** the logging location。 */
    private final String dir;

    /** the list of output formats。 */
    private final List<KVWriter> outputFormats;

    /** 历史直方图样本（Java 侧扩展，Python 用 TensorBoard 直接写）。 */
    private final Map<String, float[]> histograms = new LinkedHashMap<>();

    /**
     * @param folder        the logging location；可为 {@code null}
     * @param outputFormats the list of output formats
     */
    public SB3Logger(String folder, List<KVWriter> outputFormats) {
        this.dir = folder;
        this.outputFormats = outputFormats == null ? new ArrayList<>() : new ArrayList<>(outputFormats);
    }

    /**
     * @param folder        the logging location
     * @param outputFormats the list of output formats
     */
    public SB3Logger(String folder, KVWriter... outputFormats) {
        this(folder, java.util.Arrays.asList(outputFormats));
    }

    @Override
    public void record(String key, Object value) {
        nameToValue.put(key, value);
        nameToExcluded.put(key, new String[]{""});
    }

    @Override
    public void record(String key, Object value, String[] exclude) {
        nameToValue.put(key, value);
        nameToExcluded.put(key, Logger.toTuple(exclude));
    }

    @Override
    public void recordMean(String key, Float value, String[] exclude) {
        if (value == null) {
            return;
        }
        Object old = nameToValue.get(key);
        double oldVal = (old instanceof Number) ? ((Number) old).doubleValue() : 0.0;
        int count = nameToCount.getOrDefault(key, 0);
        // Python: old_val * count / (count + 1) + value / (count + 1)
        double newVal = oldVal * count / (count + 1) + value / (count + 1);
        nameToValue.put(key, newVal);
        nameToCount.put(key, count + 1);
        nameToExcluded.put(key, Logger.toTuple(exclude));
    }

    @Override
    public void dump(long step) {
        if (level == DISABLED) {
            return;
        }
        for (KVWriter format : outputFormats) {
            if (format != null) {
                format.write(nameToValue, nameToExcluded, step);
            }
        }
        nameToValue.clear();
        nameToCount.clear();
        nameToExcluded.clear();
    }

    @Override
    public void log(String[] args, int level) {
        if (this.level <= level) {
            doLog(args);
        }
    }

    @Override
    public void setLevel(int level) {
        this.level = level;
    }

    /** @return the current logging level */
    public int getLevel() {
        return level;
    }

    @Override
    public String getDir() {
        return dir;
    }

    @Override
    public void close() {
        for (KVWriter format : outputFormats) {
            if (format != null) {
                format.close();
            }
        }
    }

    @Override
    public void recordHistogram(String key, float[] values) {
        histograms.put(key, values == null ? new float[0] : values.clone());
    }

    @Override
    public void recordDistribution(String key, float[] values) {
        histograms.put(key, values == null ? new float[0] : values.clone());
    }

    @Override
    public Map<String, Object> getValues() {
        return new LinkedHashMap<>(nameToValue);
    }

    /** @return the recorded histogram samples */
    public Map<String, float[]> getHistograms() {
        return new LinkedHashMap<>(histograms);
    }

    /** @return the list of configured output formats */
    public List<KVWriter> getOutputFormats() {
        return java.util.Collections.unmodifiableList(outputFormats);
    }

    // ── internals ─────────────────────────────────────────────

    /**
     * log to the requested format outputs。
     *
     * @param args the arguments to log
     */
    private void doLog(String[] args) {
        for (KVWriter format : outputFormats) {
            if (format instanceof SeqWriter) {
                List<String> seq = new ArrayList<>();
                if (args != null) {
                    for (Object a : args) {
                        seq.add(String.valueOf(a));
                    }
                }
                ((SeqWriter) format).writeSequence(seq);
            }
        }
    }
}
