/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.quantizer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * 量化配置 —— 描述「哪些模块用什么精度、用哪种观测器、怎么分组」。
 *
 * <p>用 Builder 构造，风格与 PyTorch {@code torch.ao.quantization.QConfig} 一致：
 * 一个 {@code QConfig} 同时描述 <b>权重</b> 与 <b>激活</b> 两条路径。</p>
 *
 * <pre>{@code
 * QuantConfig cfg = QuantConfig.builder()
 *         .weight(QuantDType.INT8, Observer.Granularity.PER_CHANNEL, symmetric=false)
 *         .activation(QuantDType.INT8, Observer.Granularity.PER_TENSOR)
 *         .groupSize(128)
 *         .build();
 * }</pre>
 */
public final class QuantConfig {

    /** 权重路径配置。 */
    public static final class PathConfig {
        public final QuantDType dtype;
        public final Observer.Granularity granularity;
        public final boolean symmetric;
        public final int groupSize;
        public final String observerType;   // minmax / histogram / percentile / moving_average
        public final double percentile;      // percentile observer 的分位数
        public final int histogramBins;

        PathConfig(QuantDType dtype, Observer.Granularity granularity, boolean symmetric,
                   int groupSize, String observerType, double percentile, int histogramBins) {
            this.dtype = dtype;
            this.granularity = granularity;
            this.symmetric = symmetric;
            this.groupSize = groupSize;
            this.observerType = observerType;
            this.percentile = percentile;
            this.histogramBins = histogramBins;
        }

        /** 构造对应的观测器实例。 */
        public Observer createObserver() {
            switch (observerType) {
                case "histogram": return new HistogramObserver(dtype, histogramBins, symmetric);
                case "percentile": return new PercentileObserver(dtype, percentile, symmetric);
                case "moving_average": return new MovingAverageObserver(dtype, 0.01, symmetric);
                case "minmax":
                default: return new MinMaxObserver(dtype, granularity, symmetric);
            }
        }

        @Override
        public String toString() {
            return String.format(Locale.ROOT,
                    "PathConfig{%s, %s, symmetric=%b, group=%d, observer=%s}",
                    dtype, granularity, symmetric, groupSize, observerType);
        }
    }

    private final PathConfig weight;
    private final PathConfig activation;
    private final List<String> qModules;         // 要量化的模块名（正则 / 前缀）
    private final List<String> skippedModules;   // 跳过的模块
    private final boolean foldBatchNorm;         // BN folding
    private final int calibrationBatches;
    private final boolean perChannelDynamic;

    private QuantConfig(Builder b) {
        this.weight = b.weight;
        this.activation = b.activation;
        this.qModules = new ArrayList<>(b.qModules);
        this.skippedModules = new ArrayList<>(b.skippedModules);
        this.foldBatchNorm = b.foldBatchNorm;
        this.calibrationBatches = b.calibrationBatches;
        this.perChannelDynamic = b.perChannelDynamic;
    }

    public PathConfig weight() { return weight; }
    public PathConfig activation() { return activation; }
    public List<String> qModules() { return qModules; }
    public List<String> skippedModules() { return skippedModules; }
    public boolean foldBatchNorm() { return foldBatchNorm; }
    public int calibrationBatches() { return calibrationBatches; }
    public boolean perChannelDynamic() { return perChannelDynamic; }

    /** 判断某个模块名是否需要量化。 */
    public boolean shouldQuantize(String moduleName) {
        if (moduleName == null) return false;
        for (String s : skippedModules) {
            if (moduleName.equals(s) || moduleName.startsWith(s + ".")) return false;
        }
        if (qModules.isEmpty()) return true;
        for (String q : qModules) {
            if (moduleName.equals(q) || moduleName.startsWith(q + ".")) return true;
        }
        return false;
    }

    public static Builder builder() { return new Builder(); }

    /** 便捷：INT8 per-channel 权重量化（LLM 推理最常用配置）。 */
    public static QuantConfig int8WeightOnly() {
        return builder()
                .weight(QuantDType.INT8, Observer.Granularity.PER_CHANNEL, false)
                .activation(QuantDType.INT8, Observer.Granularity.PER_TENSOR)
                .build();
    }

    /** 便捷：W8A8 动态激活量化。 */
    public static QuantConfig w8a8() {
        return builder()
                .weight(QuantDType.INT8, Observer.Granularity.PER_CHANNEL, false)
                .activation(QuantDType.INT8, Observer.Granularity.PER_TENSOR)
                .perChannelDynamic(true)
                .build();
    }

    /** 便捷：INT4 group-wise 权重量化（AWQ / GPTQ 风格）。 */
    public static QuantConfig int4GroupWise(int groupSize) {
        return builder()
                .weight(QuantDType.INT4, Observer.Granularity.PER_GROUP, false, groupSize)
                .activation(QuantDType.INT8, Observer.Granularity.PER_TENSOR)
                .build();
    }

    /** Builder。 */
    public static final class Builder {
        private PathConfig weight = new PathConfig(
                QuantDType.INT8, Observer.Granularity.PER_CHANNEL, false, 128, "minmax", 0.999, 2048);
        private PathConfig activation = new PathConfig(
                QuantDType.INT8, Observer.Granularity.PER_TENSOR, false, 128, "histogram", 0.999, 2048);
        private final List<String> qModules = new ArrayList<>();
        private final List<String> skippedModules = new ArrayList<>();
        private boolean foldBatchNorm = true;
        private int calibrationBatches = 8;
        private boolean perChannelDynamic = false;

        public Builder weight(QuantDType dt, Observer.Granularity g) {
            return weight(dt, g, false);
        }

        public Builder weight(QuantDType dt, Observer.Granularity g, boolean symmetric) {
            this.weight = new PathConfig(dt, g, symmetric, weight.groupSize, weight.observerType,
                    weight.percentile, weight.histogramBins);
            return this;
        }

        public Builder weight(QuantDType dt, Observer.Granularity g, boolean symmetric, int groupSize) {
            this.weight = new PathConfig(dt, g, symmetric, groupSize, weight.observerType,
                    weight.percentile, weight.histogramBins);
            return this;
        }

        public Builder weightObserver(String type) {
            this.weight = new PathConfig(weight.dtype, weight.granularity, weight.symmetric,
                    weight.groupSize, type, weight.percentile, weight.histogramBins);
            return this;
        }

        public Builder weightHistogram(int bins) {
            this.weight = new PathConfig(weight.dtype, weight.granularity, weight.symmetric,
                    weight.groupSize, "histogram", weight.percentile, bins);
            return this;
        }

        public Builder weightPercentile(double pct) {
            this.weight = new PathConfig(weight.dtype, weight.granularity, weight.symmetric,
                    weight.groupSize, "percentile", pct, weight.histogramBins);
            return this;
        }

        public Builder activation(QuantDType dt, Observer.Granularity g) {
            this.activation = new PathConfig(dt, g, false, activation.groupSize,
                    activation.observerType, activation.percentile, activation.histogramBins);
            return this;
        }

        public Builder activationObserver(String type) {
            this.activation = new PathConfig(activation.dtype, activation.granularity,
                    activation.symmetric, activation.groupSize, type,
                    activation.percentile, activation.histogramBins);
            return this;
        }

        public Builder activationHistogram(int bins) {
            this.activation = new PathConfig(activation.dtype, activation.granularity,
                    activation.symmetric, activation.groupSize, "histogram",
                    activation.percentile, bins);
            return this;
        }

        public Builder groupSize(int n) {
            this.weight = new PathConfig(weight.dtype, weight.granularity, weight.symmetric,
                    n, weight.observerType, weight.percentile, weight.histogramBins);
            this.activation = new PathConfig(activation.dtype, activation.granularity,
                    activation.symmetric, n, activation.observerType,
                    activation.percentile, activation.histogramBins);
            return this;
        }

        public Builder qModules(String... names) {
            for (String n : names) qModules.add(n);
            return this;
        }

        public Builder skipModules(String... names) {
            for (String n : names) skippedModules.add(n);
            return this;
        }

        public Builder foldBatchNorm(boolean v) { this.foldBatchNorm = v; return this; }

        public Builder calibrationBatches(int n) { this.calibrationBatches = n; return this; }

        public Builder perChannelDynamic(boolean v) { this.perChannelDynamic = v; return this; }

        public QuantConfig build() { return new QuantConfig(this); }
    }

    /** 导出成 JSON 友好的 Map（便于落盘 / 与 Python 侧对齐）。 */
    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("weight_dtype", weight.dtype.toString());
        m.put("weight_granularity", weight.granularity.toString());
        m.put("weight_symmetric", weight.symmetric);
        m.put("weight_group_size", weight.groupSize);
        m.put("weight_observer", weight.observerType);
        m.put("activation_dtype", activation.dtype.toString());
        m.put("activation_granularity", activation.granularity.toString());
        m.put("activation_symmetric", activation.symmetric);
        m.put("activation_observer", activation.observerType);
        m.put("q_modules", new ArrayList<>(qModules));
        m.put("skipped_modules", new ArrayList<>(skippedModules));
        m.put("fold_batch_norm", foldBatchNorm);
        m.put("calibration_batches", calibrationBatches);
        m.put("per_channel_dynamic", perChannelDynamic);
        return m;
    }

    @Override
    public String toString() {
        return "QuantConfig" + toMap();
    }
}
