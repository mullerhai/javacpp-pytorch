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

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.util.Locale;

/**
 * 量化观测器（Observer）—— 决定「用什么 scale / zero_point 把浮点映射到整数格点」。
 *
 * <p>对齐 PyTorch {@code torch.ao.quantization.observer} 的核心方法集合，
 * 但用 Java 重写了一遍以便精确控制数值行为：</p>
 *
 * <table border="1">
 *   <caption>观测器家族</caption>
 *   <tr><th>类</th><th>策略</th><th>用途</th></tr>
 *   <tr><td>{@link MinMaxObserver}</td><td>min/max</td><td>权重（PTQ 首选，无激活分布假设）</td></tr>
 *   <tr><td>{@link HistogramObserver}</td><td>直方图 + L2 最优截断</td><td>激活（PTQ / QAT）</td></tr>
 *   <tr><td>{@link PercentileObserver}</td><td>分位数截断</td><td>激活（抗离群点）</td></tr>
 *   <tr><td>{@link MovingAverageObserver}</td><td>指数滑动平均</td><td>训练期动态校准</td></tr>
 * </table>
 *
 * <p><b>数值公式</b>（对称 / 非对称两种）：</p>
 * <pre>
 *   非对称 (affine):
 *     scale      = (max - min) / (qmax - qmin)
 *     zero_point = qmin - round(min / scale)     // clamp 到 [qmin, qmax]
 *     q          = clamp(round(x / scale) + zero_point, qmin, qmax)
 *     x_hat      = (q - zero_point) * scale
 *
 *   对称 (symmetric):
 *     scale      = max(|min|, |max|) / (qmax == qmin ? 1 : qmax)   // 对称 signed
 *     zero_point = 0
 *     q          = clamp(round(x / scale), qmin, qmax)
 *     x_hat      = q * scale
 * </pre>
 */
public abstract class Observer {

    /** 观测粒度。 */
    public enum Granularity {
        /** 整个张量一个 scale。 */
        PER_TENSOR,
        /** 每个输出通道一个 scale（沿 axis 切分）。 */
        PER_CHANNEL,
        /** 每 group 个元素一个 scale（沿 axis 切分）。 */
        PER_GROUP
    }

    protected final QuantDType dtype;
    protected final Granularity granularity;
    protected final boolean symmetric;
    protected final int groupSize;

    // ---- 校准状态 ----
    protected Tensor minValue;
    protected Tensor maxValue;
    protected int numBatches;
    protected boolean calibrated;

    protected Observer(QuantDType dtype, Granularity granularity,
                       boolean symmetric, int groupSize) {
        this.dtype = dtype;
        this.granularity = granularity;
        this.symmetric = symmetric;
        this.groupSize = groupSize;
    }

    // ==================================================================
    // 工厂
    // ==================================================================

    public static MinMaxObserver minMax(QuantDType dtype) {
        return new MinMaxObserver(dtype, Granularity.PER_TENSOR, false);
    }

    public static MinMaxObserver minMax(QuantDType dtype, Granularity g) {
        return new MinMaxObserver(dtype, g, false);
    }

    public static HistogramObserver histogram(QuantDType dtype, int numBins) {
        return new HistogramObserver(dtype, numBins, false);
    }

    public static PercentileObserver percentile(QuantDType dtype, double pct) {
        return new PercentileObserver(dtype, pct, false);
    }

    public static MovingAverageObserver movingAverage(QuantDType dtype, double momentum) {
        return new MovingAverageObserver(dtype, momentum, false);
    }

    // ==================================================================
    // 抽象接口
    // ==================================================================

    /**
     * 用一批数据更新观测状态。
     *
     * @param x 待观测张量
     */
    public abstract void observe(Tensor x);

    /**
     * 算出当前的最优 scale / zero_point。
     *
     * @return {@code {scale, zero_point}}；scale 形状取决于 granularity
     */
    public abstract Tensor[] calculateQParams();

    /** 复位校准状态。 */
    public abstract void reset();

    public QuantDType dtype() { return dtype; }
    public Granularity granularity() { return granularity; }
    public boolean symmetric() { return symmetric; }
    public int groupSize() { return groupSize; }
    public boolean isCalibrated() { return calibrated; }
    public int numBatches() { return numBatches; }

    // ==================================================================
    // 通用工具
    // ==================================================================

    /**
     * 计算 scale / zero_point（数值核心，所有子类共用）。
     *
     * @param minVal 张量最小值（已按 granularity 归约）
     * @param maxVal 张量最大值
     * @return {@code {scale, zero_point}}
     */
    protected Tensor[] computeQParams(Tensor minVal, Tensor maxVal) {
        int qmin = dtype.qmin();
        int qmax = dtype.qmax();

        if (symmetric) {
            // 对称：scale = max(|min|,|max|) / qmax_abs，zero_point = 0
            Tensor absMax = torch.maximum(minVal.abs(), maxVal.abs());
            Tensor scale = absMax.div(new Scalar((double) qmax));
            // 避免除零
            scale = torch.where(scale.eq(new Scalar(0.0)), torch.ones_like(scale), scale);
            Tensor zp = torch.zeros_like(scale);
            return new Tensor[]{scale, zp};
        } else {
            // 非对称（affine）
            Tensor range = maxVal.sub(minVal);
            Tensor scale = range.div(new Scalar((double) (qmax - qmin)));
            scale = torch.where(scale.eq(new Scalar(0.0)), torch.ones_like(scale), scale);
            // zero_point = qmin - round(min / scale)
            Tensor zp = minVal.div(scale).round().neg().add(new Scalar((double) qmin));
            zp = zp.clamp(new ScalarOptional(new Scalar((double) qmin)),
                          new ScalarOptional(new Scalar((double) qmax)));
            return new Tensor[]{scale, zp};
        }
    }

    /**
     * 按 granularity 把 min/max 归约到合适的形状。
     *
     * @param x       原始张量
     * @param amin    沿 axis 归约的最小值（dim=-1）
     * @param amax    沿 axis 归约的最大值（dim=-1）
     * @param axis    归约轴（PER_CHANNEL 用 0，PER_GROUP 用 1）
     */
    protected Tensor[] reduceByGranularity(Tensor x, Tensor amin, Tensor amax, long axis) {
        switch (granularity) {
            case PER_TENSOR: {
                Tensor lo = amin.min();
                Tensor hi = amax.max();
                return new Tensor[]{lo.reshape(new long[]{1}), hi.reshape(new long[]{1})};
            }
            case PER_CHANNEL: {
                // amin/amax 已经是 [C]（沿 axis 0 归约）
                return new Tensor[]{amin.reshape(new long[]{amin.size(0)}),
                        amax.reshape(new long[]{amax.size(0)})};
            }
            case PER_GROUP: {
                // x: [C, G] → 每行一个 scale
                if (x.dim() < 2) {
                    Tensor lo = amin.min().reshape(new long[]{1});
                    Tensor hi = amax.max().reshape(new long[]{1});
                    return new Tensor[]{lo, hi};
                }
                long c = x.size(0);
                long g = x.size(1);
                Tensor lo = amin.reshape(new long[]{c, 1});
                Tensor hi = amax.reshape(new long[]{c, 1});
                // 若 group 内还有更多维度，把它们也归约进来
                if (x.dim() > 2) {
                    long extra = x.numel() / (c * g);
                    lo = lo.expand(new long[]{c, g}).reshape(new long[]{c, g});
                    hi = hi.expand(new long[]{c, g}).reshape(new long[]{c, g});
                }
                return new Tensor[]{lo, hi};
            }
            default:
                return new Tensor[]{amin.min().reshape(new long[]{1}), amax.max().reshape(new long[]{1})};
        }
    }

    /** 计算 axis（沿哪一维归约）。 */
    protected long reduceAxis(Tensor x) {
        if (x == null || !x.defined() || x.numel() == 0) return 0;
        switch (granularity) {
            case PER_CHANNEL: return 0;
            case PER_GROUP: return x.dim() >= 2 ? 1 : 0;
            default: return 0;
        }
    }

    /**
     * 对张量做 fake-quant（QAT 的核心算子）：forward 量化、backward 直通（STE）。
     *
     * @param x         输入
     * @param scale     scale（标量或 per-channel 张量）
     * @param zeroPoint zero point
     * @return 量化再反量化的结果（值落在格点上，但 dtype 仍是浮点）
     */
    public static Tensor fakeQuantize(Tensor x, Tensor scale, Tensor zeroPoint) {
        if (x == null || !x.defined()) return x;
        boolean perChannel = scale.dim() > 0 && scale.numel() > 1;
        if (perChannel) {
            // scale: [C] → 需要 reshape 成可广播的形状
            long c = scale.size(0);
            long[] shape = new long[(int) x.dim()];
            java.util.Arrays.fill(shape, 1L);
            shape[0] = c;
            Tensor s = scale.reshape(shape);
            Tensor zp = zeroPoint.reshape(shape);
            return torch.fake_quantize_per_channel_affine(x, s, zp, 0,
                    0, 255);
        }
        double s = scale.item_double();
        long zp = zeroPoint.item_long();
        return torch.fake_quantize_per_tensor_affine(x, s, zp, -128, 127);
    }

    /** 用给定的 scale / zp 做 fake-quant（可指定量化区间）。 */
    public static Tensor fakeQuantize(Tensor x, Tensor scale, Tensor zeroPoint,
                                      long quantMin, long quantMax) {
        if (x == null || !x.defined()) return x;
        boolean perChannel = scale.dim() > 0 && scale.numel() > 1;
        if (perChannel) {
            long c = scale.size(0);
            long[] shape = new long[(int) x.dim()];
            java.util.Arrays.fill(shape, 1L);
            shape[0] = c;
            return torch.fake_quantize_per_channel_affine(
                    x, scale.reshape(shape), zeroPoint.reshape(shape), 0, quantMin, quantMax);
        }
        return torch.fake_quantize_per_tensor_affine(
                x, scale.item_double(), zeroPoint.item_long(), quantMin, quantMax);
    }

    /**
     * 纯 Python 侧实现（不依赖 native fake_quantize），用于 group-wise INT4。
     *
     * <p>流程：reshape → 每组求 scale → 量化到格点 → 反量化。</p>
     */
    public static Tensor fakeQuantizeGroupWise(Tensor x, QuantDType dtype,
                                               int groupSize, boolean symmetric) {
        if (x == null || !x.defined()) return x;
        long dim0 = x.size(0);
        long dim1 = x.dim() >= 2 ? x.size(1) : 1;
        long rest = x.numel() / (dim0 * dim1);
        Tensor flat = x.reshape(new long[]{dim0 * dim1, rest});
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
            Tensor[] qp = computeQParamsStatic(mn, mx, dtype, symmetric);
            double s = qp[0].item_double();
            long zp = qp[1].item_long();
            Tensor q = chunk.div(new Scalar(s)).round().add(new Scalar((double) zp))
                    .clamp(new ScalarOptional(new Scalar(qmin)),
                           new ScalarOptional(new Scalar(qmax)));
            Tensor deq = q.sub(new Scalar((double) zp)).mul(new Scalar(s));
            out.narrow(1, lo, hi - lo).copy_(deq);
        }
        return out.reshape(x.sizes());
    }

    /** 静态版 computeQParams（不依赖 observer 实例）。 */
    protected static Tensor[] computeQParamsStatic(Tensor minVal, Tensor maxVal,
                                                   QuantDType dtype, boolean symmetric) {
        int qmin = dtype.qmin();
        int qmax = dtype.qmax();
        if (symmetric) {
            Tensor absMax = torch.maximum(minVal.abs(), maxVal.abs());
            Tensor scale = absMax.div(new Scalar((double) qmax));
            scale = torch.where(scale.eq(new Scalar(0.0)), torch.ones_like(scale), scale);
            return new Tensor[]{scale, torch.zeros_like(scale)};
        }
        Tensor range = maxVal.sub(minVal);
        Tensor scale = range.div(new Scalar((double) (qmax - qmin)));
        scale = torch.where(scale.eq(new Scalar(0.0)), torch.ones_like(scale), scale);
        Tensor zp = minVal.div(scale).round().neg().add(new Scalar((double) qmin));
        zp = zp.clamp(new ScalarOptional(new Scalar((double) qmin)),
                      new ScalarOptional(new Scalar((double) qmax)));
        return new Tensor[]{scale, zp};
    }

    /** 统一的 min/max 归约入口。 */
    protected Tensor[] observeMinMax(Tensor x) {
        long axis = reduceAxis(x);
        // 沿 axis 之外的所有维归约 → 得到 [C]（PER_CHANNEL）或 [C,G]（PER_GROUP）
        if (granularity == Granularity.PER_TENSOR) {
            // 注意：x.min()/x.max() 返回的是带 values 索引的 named tensor，
            // 对 Strided 布局调用 .values() 会抛 "expected sparse tensor layout"。
            // 直接用 amin/amax 的值输出即可。
            Tensor lo = torch.amin(x).reshape(new long[]{1});
            Tensor hi = torch.amax(x).reshape(new long[]{1});
            return new Tensor[]{lo, hi};
        }
        // 把 [d0, d1, ...] 变成 [d0, rest]，rest = d1*d2*...
        long d0 = x.size(0);
        long rest = x.numel() / Math.max(1, d0);
        Tensor x2 = x.reshape(new long[]{d0, rest});
        Tensor amin = torch.amin(x2, new long[]{1}, false);   // [d0]
        Tensor amax = torch.amax(x2, new long[]{1}, false);   // [d0]
        if (granularity == Granularity.PER_CHANNEL) {
            return new Tensor[]{amin, amax};
        }
        // PER_GROUP：把 rest 按 groupSize 分组
        int g = Math.max(1, groupSize);
        long numGroups = (rest + g - 1) / g;
        Tensor padded = x2;
        long pad = numGroups * g - rest;
        if (pad > 0) {
            Tensor padT = torch.full(new long[]{d0, pad},
                    new Scalar(Double.NEGATIVE_INFINITY), x2.options());
            padded = torch.cat(new org.bytedeco.pytorch.TensorVector(x2, padT), 1);
        }
        Tensor g3 = padded.reshape(new long[]{d0, numGroups, g});
        return new Tensor[]{g3.min().values(), g3.max().values()};  // [d0, numGroups]
    }

    /** 把 float 范围夹到目标 dtype 的可表示范围。 */
    protected static double clampToDTypeRange(double v, QuantDType dt) {
        if (dt == QuantDType.FP8_E4M3) return Math.max(-448, Math.min(447, v));
        if (dt == QuantDType.FP8_E5M2) return Math.max(-57344, Math.min(57344, v));
        return v;
    }

    @Override
    public String toString() {
        return String.format(Locale.ROOT,
                "%s{dtype=%s, granularity=%s, symmetric=%b, calibrated=%b}",
                getClass().getSimpleName(), dtype, granularity, symmetric, calibrated);
    }
}
