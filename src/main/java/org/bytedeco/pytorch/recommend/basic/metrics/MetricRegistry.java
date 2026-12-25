/*
 * Ported from torch-rechub-scala: torchrec/basic/metrics/Metric.scala (MetricRegistry)
 */
package org.bytedeco.pytorch.recommend.basic.metrics;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/** Metric registry for managing multiple metrics. */
public class MetricRegistry {
    /**
     * ★ 修复：HashMap -> LinkedHashMap ★
     *
     * <p>{@code HashMap} 不保证迭代顺序，其顺序取决于 key 的 hash 值与
     * 桶分布——对于字符串 key 而言这意味着<b>输出顺序每次 JVM 启动都可能不同</b>
     * （不同 JDK 版本、不同 hash 实现细节）。</p>
     *
     * <p>后果：</p>
     * <ul>
     *   <li>指标看板 / 报告的<b>列顺序不稳定</b>，无法做 diff 比对；</li>
     *   <li>日志与监控的顺序错乱，排查问题时难以对齐；</li>
     *   <li>任何依赖"按注册顺序输出"的下游代码都会出错。</li>
     * </ul>
     * <p>{@code LinkedHashMap} 保持插入顺序，输出与注册顺序一致，
     * 完全确定。</p>
     */
    private final Map<String, Metric> metrics = new LinkedHashMap<>();

    public MetricRegistry register(String name, Metric metric) {
        metrics.put(name, metric);
        return this;
    }

    public void update(float[] predictions, float[] labels) {
        for (Metric m : metrics.values()) {
            m.update(predictions, labels);
        }
    }

    public Map<String, Float> compute() {
        Map<String, Float> result = new LinkedHashMap<>();
        for (Map.Entry<String, Metric> e : metrics.entrySet()) {
            result.put(e.getKey(), e.getValue().compute());
        }
        return result;
    }

    public void reset() {
        for (Metric m : metrics.values()) {
            m.reset();
        }
    }

    public Metric get(String name) {
        return metrics.get(name);
    }

    public Set<String> names() {
        return metrics.keySet();
    }
}
