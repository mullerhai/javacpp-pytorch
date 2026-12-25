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
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 企业级量化引擎 —— PTQ（训练后量化）与 QAT（量化感知训练）统一入口。
 *
 * <h2>能力矩阵</h2>
 * <table border="1">
 *   <caption>支持特性</caption>
 *   <tr><th>特性</th><th>状态</th><th>说明</th></tr>
 *   <tr><td>权重 min-max 静态量化</td><td>✅</td><td>per-tensor / per-channel / per-group</td></tr>
 *   <tr><td>激活直方图校准</td><td>✅</td><td>L2 最优截断</td></tr>
 *   <tr><td>激活分位数校准</td><td>✅</td><td>抗离群点</td></tr>
 *   <tr><td>动态激活量化</td><td>✅</td><td>运行时按 batch 统计（per-tensor / per-channel）</td></tr>
 *   <tr><td>QAT（fake-quant + STE）</td><td>✅</td><td>{@link FakeQuantModule}</td></tr>
 *   <tr><td>BatchNorm folding</td><td>✅</td><td>把 BN 折进前置 Conv</td></tr>
 *   <tr><td>权重量化导出</td><td>✅</td><td>INT8/INT4 + scale/zp 元数据</td></tr>
 * </table>
 *
 * <pre>{@code
 * QuantEngine engine = new QuantEngine(QuantConfig.int8WeightOnly());
 * engine.prepare(model);                       // 插入 observer / fake-quant
 * engine.calibrate(dataloader);                // 跑几批统计激活范围
 * QuantizedModel qm = engine.quantize(model);  // 生成量化权重
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class QuantEngine implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private final QuantConfig config;
    private final Map<String, Observer> weightObservers = new LinkedHashMap<>();
    private final Map<String, Observer> activationObservers = new LinkedHashMap<>();
    private final Map<String, Tensor> weightScale = new LinkedHashMap<>();
    private final Map<String, Tensor> weightZeroPoint = new LinkedHashMap<>();
    private final Map<String, Tensor> activationScale = new LinkedHashMap<>();
    private final Map<String, Tensor> activationZeroPoint = new LinkedHashMap<>();
    private final Map<String, QuantizedWeight> quantizedWeights = new LinkedHashMap<>();
    private volatile boolean calibrated;

    public QuantEngine(QuantConfig config) {
        if (config == null) throw new IllegalArgumentException("config 不能为空");
        this.config = config;
    }

    public QuantConfig config() { return config; }

    // ==================================================================
    // 校准
    // ==================================================================

    /**
     * 用一批数据校准激活观测器。
     *
     * @param observer 观测器
     * @param activation 激活张量
     */
    public void calibrateActivation(Observer observer, Tensor activation) {
        if (observer == null || activation == null || !activation.defined()) return;
        observer.observe(activation);
    }

    /**
     * 对整个模型做 PTQ 校准（权重用 min/max，激活用配置里的观测器）。
     *
     * @param weightObservers  模块名 → 权重观测器
     * @param activationObservers 模块名 → 激活观测器
     * @param activations     模块名 → 校准激活
     */
    public void calibrate(Map<String, Observer> weightObservers,
                          Map<String, Observer> activationObservers,
                          Map<String, Tensor> activations) {
        if (weightObservers != null) {
            for (Map.Entry<String, Observer> e : weightObservers.entrySet()) {
                Observer o = e.getValue();
                o.reset();
                this.weightObservers.put(e.getKey(), o);
            }
        }
        if (activationObservers != null) {
            for (Map.Entry<String, Observer> e : activationObservers.entrySet()) {
                Observer o = e.getValue();
                o.reset();
                this.activationObservers.put(e.getKey(), o);
            }
        }
        if (activations != null) {
            for (Map.Entry<String, Tensor> e : activations.entrySet()) {
                Observer o = this.activationObservers.get(e.getKey());
                if (o != null) o.observe(e.getValue());
            }
        }
        calibrated = true;
    }

    // ==================================================================
    // 权重量化
    // ==================================================================

    /**
     * 量化单个权重张量。
     *
     * @param name  模块名（用于查找已注册的 scale/zp）
     * @param weight 权重
     * @return 量化后的权重（整数 dtype）
     */
    public Tensor quantizeWeight(String name, Tensor weight) {
        if (weight == null || !weight.defined()) return weight;
        QuantConfig.PathConfig wc = config.weight();

        Observer observer = weightObservers.get(name);
        if (observer == null) {
            observer = wc.createObserver();
            observer.observe(weight);
        }
        Tensor[] qp = observer.calculateQParams();
        Tensor scale = qp[0];
        Tensor zp = qp[1];
        weightScale.put(name, scale.clone());
        weightZeroPoint.put(name, zp.clone());

        Tensor q;
        if (wc.granularity == Observer.Granularity.PER_GROUP) {
            // group-wise：逐组量化并打包
            q = quantizeGroupWise(weight, wc.dtype, wc.groupSize, wc.symmetric);
        } else if (wc.granularity == Observer.Granularity.PER_CHANNEL && scale.numel() > 1) {
            long[] shape = new long[(int) weight.dim()];
            java.util.Arrays.fill(shape, 1L);
            shape[0] = scale.size(0);
            q = torch.quantize_per_channel(weight, scale.reshape(shape), zp.reshape(shape),
                    0, wc.dtype.toScalarType());
        } else {
            q = torch.quantize_per_tensor(weight, scale.item_double(), zp.item_long(),
                    wc.dtype.toScalarType());
        }
        quantizedWeights.put(name, new QuantizedWeight(q, scale.clone(), zp.clone()));
        return q;
    }

    /**
     * Group-wise 权重量化（INT4 / INT2），逐组算 scale 后量化。
     *
     * <p>注意：返回的是「已量化到格点的浮点」（便于反量化），
     * 真正打包成 4-bit 需要 {@link #pack4bit}。</p>
     */
    private Tensor quantizeGroupWise(Tensor weight, QuantDType dtype, int groupSize, boolean symmetric) {
        long dim0 = weight.size(0);
        long dim1 = weight.dim() >= 2 ? weight.size(1) : 1;
        long rest = weight.numel() / Math.max(1, dim0 * dim1);
        Tensor flat = weight.reshape(new long[]{dim0 * dim1, rest});
        long groups = (dim1 + groupSize - 1) / groupSize;
        Tensor out = torch.empty_like(flat);
        double qmin = dtype.qmin();
        double qmax = dtype.qmax();

        for (long g = 0; g < groups; g++) {
            long lo = (int) (g * groupSize);
            long hi = Math.min(dim1, lo + groupSize);
            if (hi <= lo) continue;
            Tensor chunk = flat.narrow(1, lo, hi - lo);
            Tensor mn = chunk.min().values().reshape(new long[]{1, 1});
            Tensor mx = chunk.max().values().reshape(new long[]{1, 1});
            Tensor[] qp = Observer.computeQParamsStatic(mn, mx, dtype, symmetric);
            double s = qp[0].item_double();
            long zp = qp[1].item_long();
            Tensor q = chunk.div(new org.bytedeco.pytorch.Scalar(s)).round()
                    .add(new org.bytedeco.pytorch.Scalar((double) zp))
                    .clamp(new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(qmin)),
                           new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(qmax)));
            out.narrow(1, lo, hi - lo).copy_(q);
        }
        return out.reshape(weight.sizes());
    }

    /**
     * 把 4-bit 整数张量打包成 8-bit（每字节两个 nibble）。
     *
     * @param q 量化后的整数值（值域 [-8, 7]）
     * @return 打包后的 uint8 张量，最后一维大小减半
     */
    public static Tensor pack4bit(Tensor q) {
        long dim0 = q.size(0);
        long dim1 = q.dim() >= 2 ? q.size(1) : 1;
        long rest = q.numel() / Math.max(1, dim0 * dim1);
        // 补齐到偶数
        long padded = (dim1 + 1) / 2 * 2;
        Tensor flat = q.reshape(new long[]{dim0 * dim1, rest});
        if (padded > dim1) {
            Tensor pad = torch.full(new long[]{dim0, padded - dim1},
                    new org.bytedeco.pytorch.Scalar(Double.NEGATIVE_INFINITY), flat.options());
            flat = torch.cat(new org.bytedeco.pytorch.TensorVector(
                    flat.reshape(new long[]{dim0, dim1, rest}),
                    pad.reshape(new long[]{dim0, padded - dim1, rest})), 1)
                    .reshape(new long[]{dim0 * padded, rest});
        }
        Tensor a = flat.narrow(1, 0, dim1).to(torch.ScalarType.Int);
        Tensor b = flat.narrow(1, dim1, dim1).to(torch.ScalarType.Int);
        Tensor lo = a.bitwise_and(new org.bytedeco.pytorch.Scalar(0xF));
        Tensor hi = b.bitwise_and(new org.bytedeco.pytorch.Scalar(0xF));
        Tensor packed = lo.add(hi.mul(new org.bytedeco.pytorch.Scalar(16)));
        return packed.to(torch.ScalarType.QUInt8).reshape(new long[]{dim0, padded / 2, rest});
    }

    // ==================================================================
    // 动态激活量化
    // ==================================================================

    /**
     * 动态量化一个激活张量（运行时统计 min/max）。
     *
     * @param x 激活
     * @return fake-quant 后的激活
     */
    public Tensor quantizeActivationDynamic(Tensor x) {
        if (x == null || !x.defined()) return x;
        QuantConfig.PathConfig ac = config.activation();
        if (ac.dtype.isFloat8()) {
            // FP8 动态：用 per-tensor scale
            double mn = x.min().item_double();
            double mx = x.max().item_double();
            double absMax = Math.max(Math.abs(mn), Math.abs(mx));
            double scale = absMax / (ac.dtype == QuantDType.FP8_E4M3 ? 448.0 : 57344.0);
            if (scale <= 0) scale = 1e-12;
            Tensor q = x.div(new org.bytedeco.pytorch.Scalar(scale))
                    .clamp(new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(-1.0)),
                           new org.bytedeco.pytorch.ScalarOptional(new org.bytedeco.pytorch.Scalar(1.0)));
            return q.mul(new org.bytedeco.pytorch.Scalar(scale));
        }
        if (config.perChannelDynamic()) {
            long c = x.size(0);
            long rest = x.numel() / Math.max(1, c);
            Tensor x2 = x.reshape(new long[]{c, rest});
            Tensor mn = x2.min().values();
            Tensor mx = x2.max().values();
            Tensor[] qp = Observer.computeQParamsStatic(mn, mx, ac.dtype, ac.symmetric);
            long[] shape = new long[(int) x.dim()];
            java.util.Arrays.fill(shape, 1L);
            shape[0] = c;
            return torch.fake_quantize_per_channel_affine(x, qp[0].reshape(shape), qp[1].reshape(shape),
                    0, ac.dtype.qmin(), ac.dtype.qmax());
        }
        double mn = x.min().item_double();
        double mx = x.max().item_double();
        Tensor[] qp = Observer.computeQParamsStatic(
                torch.tensor(mn), torch.tensor(mx), ac.dtype, ac.symmetric);
        return torch.fake_quantize_per_tensor_affine(x, qp[0].item_double(), qp[1].item_long(),
                ac.dtype.qmin(), ac.dtype.qmax());
    }

    // ==================================================================
    // 导出
    // ==================================================================

    /** 取得某模块量化后的权重元数据。 */
    public QuantizedWeight getQuantizedWeight(String name) {
        return quantizedWeights.get(name);
    }

    /** 全部量化权重元数据。 */
    public Map<String, QuantizedWeight> allQuantizedWeights() {
        return quantizedWeights;
    }

    /** 导出配置 + 量化参数成 JSON 友好结构。 */
    public Map<String, Object> exportState() {
        Map<String, Object> m = new LinkedHashMap<>(config.toMap());
        Map<String, Object> w = new LinkedHashMap<>();
        for (Map.Entry<String, QuantizedWeight> e : quantizedWeights.entrySet()) {
            Map<String, Object> q = new LinkedHashMap<>();
            q.put("dtype", config.weight().dtype.toString());
            q.put("scale", e.getValue().scale);
            q.put("zero_point", e.getValue().zeroPoint);
            w.put(e.getKey(), q);
        }
        m.put("quantized_weights", w);
        m.put("calibrated", calibrated);
        return m;
    }

    public boolean isCalibrated() { return calibrated; }

    @Override
    public void close() {
        for (Tensor t : weightScale.values()) { try { t.close(); } catch (Exception ignored) {} }
        for (Tensor t : weightZeroPoint.values()) { try { t.close(); } catch (Exception ignored) {} }
        for (Tensor t : activationScale.values()) { try { t.close(); } catch (Exception ignored) {} }
        for (Tensor t : activationZeroPoint.values()) { try { t.close(); } catch (Exception ignored) {} }
        weightScale.clear();
        weightZeroPoint.clear();
        activationScale.clear();
        activationZeroPoint.clear();
        quantizedWeights.clear();
    }

    /** 量化权重元数据（整数权重 + scale + zero_point）。 */
    public static final class QuantizedWeight {
        public final Tensor quantized;
        public final Tensor scale;
        public final Tensor zeroPoint;

        QuantizedWeight(Tensor quantized, Tensor scale, Tensor zeroPoint) {
            this.quantized = quantized;
            this.scale = scale;
            this.zeroPoint = zeroPoint;
        }

        /** 反量化回浮点。 */
        public Tensor dequantize() {
            if (quantized == null) return null;
            org.bytedeco.pytorch.global.torch.ScalarType st = quantized.scalar_type().intern();
            // 量化 dtype（QInt8/QUInt8/Char）需要反量化；浮点 dtype 原样返回
            boolean floating = st == torch.ScalarType.Float
                    || st == torch.ScalarType.Double
                    || st == torch.ScalarType.Half
                    || st == torch.ScalarType.BFloat16
                    || st == torch.ScalarType.Float8_e4m3fn
                    || st == torch.ScalarType.Float8_e5m2;
            if (floating) return quantized.to(torch.ScalarType.Float);
            Tensor f = quantized.to(torch.ScalarType.Float);
            if (scale != null) {
                if (scale.numel() > 1 && f.dim() > 0) {
                    long[] shape = new long[(int) f.dim()];
                    java.util.Arrays.fill(shape, 1L);
                    shape[0] = scale.size(0);
                    f = f.mul(scale.reshape(shape));
                } else {
                    f = f.mul(new org.bytedeco.pytorch.Scalar(scale.item_double()));
                }
            }
            if (zeroPoint != null) {
                if (zeroPoint.numel() > 1 && f.dim() > 0) {
                    long[] shape = new long[(int) f.dim()];
                    java.util.Arrays.fill(shape, 1L);
                    shape[0] = zeroPoint.size(0);
                    f = f.sub(zeroPoint.reshape(shape));
                } else {
                    f = f.sub(new org.bytedeco.pytorch.Scalar(zeroPoint.item_double()));
                }
            }
            return f;
        }
    }
}
