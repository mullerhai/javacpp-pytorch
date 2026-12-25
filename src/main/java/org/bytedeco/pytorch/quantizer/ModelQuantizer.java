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

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 模型级量化器 —— 把一个 eager {@link Module} 的权重按配置量化，
 * 产出可以写进任意模型格式的「量化权重表 + 量化元数据」。
 *
 * <p><b>为什么单独一层？</b>量化是「数值变换」，而格式是「序列化布局」。
 * 把两者解耦后，同一份量化结果可以无损地落到六种格式里：</p>
 *
 * <pre>
 *   QuantizedModel qm = ModelQuantizer.quantize(model, QuantConfig.int4GroupWise(128));
 *   // qm.weights()   → Map&lt;String, Tensor&gt;   量化后的权重（可反量化）
 *   // qm.qparams()   → Map&lt;String, QParams&gt;   scale / zero_point 元数据
 *   // qm.packed()    → Map&lt;String, PackedTensor&gt; 位流形式（真正省空间）
 * </pre>
 *
 * <h2>压缩比（70B 模型参考）</h2>
 * <table border="1">
 *   <caption>位宽 → 70B 参数模型理论体积</caption>
 *   <tr><th>方案</th><th>有效位宽</th><th>70B 理论体积</th></tr>
 *   <tr><td>FP16</td><td>16</td><td>140 GB</td></tr>
 *   <tr><td>INT8 per-channel</td><td>8.0</td><td>70 GB</td></tr>
 *   <tr><td>INT4 group-128</td><td>4.13</td><td>~36 GB</td></tr>
 *   <tr><td>INT3 group-128</td><td>3.13</td><td>~27 GB</td></tr>
 *   <tr><td>INT2 group-128</td><td>2.13</td><td>~19 GB</td></tr>
 * </table>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class ModelQuantizer {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** 单个张量的量化参数。 */
    public static final class QParams {
        public final Tensor scale;
        public final Tensor zeroPoint;
        public final QuantDType dtype;
        public final Observer.Granularity granularity;
        public final int groupSize;
        /** 是否对称量化。 */
        public final boolean symmetric;

        QParams(Tensor scale, Tensor zeroPoint, QuantDType dtype,
                Observer.Granularity granularity, int groupSize) {
            this(scale, zeroPoint, dtype, granularity, groupSize, true);
        }

        QParams(Tensor scale, Tensor zeroPoint, QuantDType dtype,
                Observer.Granularity granularity, int groupSize, boolean symmetric) {
            this.scale = scale;
            this.zeroPoint = zeroPoint;
            this.dtype = dtype;
            this.granularity = granularity;
            this.groupSize = groupSize;
            this.symmetric = symmetric;
        }
    }

    /** 量化后的模型。 */
    public static final class QuantizedModel implements AutoCloseable {
        private final Map<String, Tensor> weights = new LinkedHashMap<>();
        private final Map<String, QParams> qparams = new LinkedHashMap<>();
        private final Map<String, GroupWiseQuantizer.Result> packed = new LinkedHashMap<>();
        private final Map<String, Tensor> biases = new LinkedHashMap<>();
        private final Map<String, Double> errors = new LinkedHashMap<>();
        private final QuantConfig config;
        private final long originalBytes;
        private final long quantizedBytes;
        /** 源模块（用于把量化权重写回后导出 ONNX / AOT / TorchScript）。 */
        private final Module source;

        QuantizedModel(QuantConfig config, long originalBytes, long quantizedBytes, Module source) {
            this.config = config;
            this.originalBytes = originalBytes;
            this.quantizedBytes = quantizedBytes;
            this.source = source;
        }

        /** 源模块。 */
        public Module source() { return source; }

        /**
         * 把量化后的权重写回源模块的参数位置。
         *
         * <p>这样 ONNX / AOT / TorchScript 导出出来的图里，权重就是量化后的数值，
         * 推理结果与量化模型一致。</p>
         *
         * @return 实际写入的参数个数
         */
        public int applyTo(Module module) {
            if (module == null || module.isNull()) return 0;
            int n = 0;
            Map<String, Tensor> named =
                    org.bytedeco.pytorch.export.GGUFExporter.collectNamedParameters(module);
            for (Map.Entry<String, Tensor> e : weights.entrySet()) {
                Tensor dst = named.get(e.getKey());
                if (dst == null || !dst.defined()) continue;
                long[] a = dst.sizes().vec().get();
                long[] b = e.getValue().sizes().vec().get();
                if (a.length != b.length) continue;
                boolean sameShape = true;
                for (int i = 0; i < a.length; i++) {
                    if (a[i] != b[i]) { sameShape = false; break; }
                }
                if (!sameShape) continue;
                dst.copy_(e.getValue());
                n++;
            }
            return n;
        }

        /** 量化后的权重（已反量化成浮点，可直接参与计算）。 */
        public Map<String, Tensor> weights() { return weights; }
        /** 量化参数。 */
        public Map<String, QParams> qparams() { return qparams; }
        /** 位流形式（真正省空间的存储）。 */
        public Map<String, GroupWiseQuantizer.Result> packed() { return packed; }
        /** 未量化的 bias 等参数。 */
        public Map<String, Tensor> biases() { return biases; }
        public QuantConfig config() { return config; }

        public long originalBytes() { return originalBytes; }
        public long quantizedBytes() { return quantizedBytes; }

        /** 压缩比（原始 / 量化后）。 */
        public double compressionRatio() {
            return quantizedBytes > 0 ? (double) originalBytes / quantizedBytes : 1.0;
        }

        /** 逐张量的相对误差（Frobenius 范数比）。 */
        public Map<String, Double> errors() { return errors; }

        /**
         * 量化后实际占用的字节数（打包后的 bitstream + scale/zero_point）。
         *
         * <p>用于验证「低比特量化确实省了体积」——例如 INT4 应显著小于 INT8。</p>
         */
        public long packedBytes() {
            long n = 0;
            for (GroupWiseQuantizer.Result r : packed.values()) {
                if (r != null && r.packed != null) n += r.packed.length;
            }
            if (n == 0) {
                // 没有 bitstream（如 per-tensor fake-quant）时按张量估算
                for (Tensor t : weights.values()) {
                    if (t != null) n += t.numel() * 4;
                }
            }
            // scale / zero_point 的开销
            for (QParams q : qparams.values()) {
                if (q.scale != null) n += q.scale.numel() * 4;
                if (q.zeroPoint != null) n += q.zeroPoint.numel() * 8;
            }
            return n;
        }

        /** 整体相对误差（所有张量加权）。 */
        public double overallError() {
            if (errors.isEmpty()) return 0;
            double sum = 0, w = 0;
            for (Map.Entry<String, Double> e : errors.entrySet()) {
                double weight = 1.0;
                Tensor t = weights.get(e.getKey());
                if (t != null) weight = t.numel();
                sum += e.getValue() * weight;
                w += weight;
            }
            return w > 0 ? sum / w : 0;
        }

        @Override
        public void close() {
            for (Tensor t : weights.values()) { try { t.close(); } catch (Exception ignored) {} }
            for (Tensor t : biases.values()) { try { t.close(); } catch (Exception ignored) {} }
            for (QParams q : qparams.values()) {
                if (q.scale != null) { try { q.scale.close(); } catch (Exception ignored) {} }
                if (q.zeroPoint != null) { try { q.zeroPoint.close(); } catch (Exception ignored) {} }
            }
            for (GroupWiseQuantizer.Result r : packed.values()) {
                try { r.close(); } catch (Exception ignored) {}
            }
            weights.clear();
            biases.clear();
            qparams.clear();
            packed.clear();
            errors.clear();
        }
    }

    private ModelQuantizer() { }

    /**
     * 量化一个模块。
     *
     * @param module 模型
     * @param config 量化配置
     * @return 量化结果
     */
    public static QuantizedModel quantize(Module module, QuantConfig config) {
        if (module == null || module.isNull()) throw new IllegalArgumentException("模块不能为空");
        if (config == null) throw new IllegalArgumentException("配置不能为空");

        Map<String, Tensor> params = org.bytedeco.pytorch.export.GGUFExporter.collectNamedParameters(module);
        Map<String, Tensor> buffers = org.bytedeco.pytorch.export.GGUFExporter.collectNamedBuffers(module);

        long originalBytes = 0;
        for (Tensor t : params.values()) originalBytes += t.numel() * t.element_size();
        for (Tensor t : buffers.values()) originalBytes += t.numel() * t.element_size();

        QuantizedModel out = new QuantizedModel(config, originalBytes, 0, module);

        QuantConfig.PathConfig wc = config.weight();
        for (Map.Entry<String, Tensor> e : params.entrySet()) {
            String name = e.getKey();
            Tensor w = e.getValue();
            if (w == null || !w.defined() || w.numel() == 0) continue;

            if (w.dim() < 2) {
                // 1-D 参数（bias / norm 权重）通常不量化，保持精度
                out.biases.put(name, w.clone());
                continue;
            }

            if (wc.granularity == Observer.Granularity.PER_GROUP) {
                // group-wise：位流打包（真正压缩）
                GroupWiseQuantizer gw = new GroupWiseQuantizer(
                        wc.dtype, wc.groupSize, wc.symmetric);
                GroupWiseQuantizer.Result r = gw.quantize(w);
                out.packed.put(name, r);
                // 反量化后的浮点版本，方便直接推理 / 导出到 FP 格式
                out.weights.put(name, r.dequantized.clone());
                out.qparams.put(name, new QParams(r.scales.clone(), r.zeroPoints.clone(),
                        wc.dtype, wc.granularity, wc.groupSize, wc.symmetric));
                out.errors.put(name, relativeError(w, r.dequantized));
            } else {
                // per-tensor / per-channel：标准 fake-quant 语义
                Observer obs = wc.createObserver();
                obs.observe(w);
                Tensor[] qp = obs.calculateQParams();
                Tensor scale = qp[0];
                Tensor zp = qp[1];
                Tensor deq = fakeQuantize(w, scale, zp, wc);
                out.weights.put(name, deq);
                out.qparams.put(name, new QParams(scale.clone(), zp.clone(), wc.dtype,
                        wc.granularity, wc.groupSize, wc.symmetric));
                out.errors.put(name, relativeError(w, deq));
            }
        }

        for (Map.Entry<String, Tensor> e : buffers.entrySet()) {
            out.biases.put(e.getKey(), e.getValue().clone());
        }

        long qBytes = 0;
        for (GroupWiseQuantizer.Result r : out.packed.values()) qBytes += r.packed.length;
        for (Tensor t : out.weights.values()) qBytes += t.numel() * t.element_size();
        for (Tensor t : out.biases.values()) qBytes += t.numel() * t.element_size();

        return new QuantizedModel(config, originalBytes, qBytes, module);
    }

    /** 按配置做 fake-quant（per-tensor / per-channel）。 */
    private static Tensor fakeQuantize(Tensor w, Tensor scale, Tensor zp, QuantConfig.PathConfig wc) {
        if (wc.granularity == Observer.Granularity.PER_CHANNEL && scale.numel() > 1) {
            long[] shape = new long[(int) w.dim()];
            java.util.Arrays.fill(shape, 1L);
            shape[0] = scale.size(0);
            return torch.fake_quantize_per_channel_affine(w, scale.reshape(shape), zp.reshape(shape),
                    0, wc.dtype.qmin(), wc.dtype.qmax());
        }
        return torch.fake_quantize_per_tensor_affine(w, scale.item_double(), zp.item_long(),
                wc.dtype.qmin(), wc.dtype.qmax());
    }

    /** group-wise 位流打包。 */
    private static BitPacker.PackedTensor toPacked(GroupWiseQuantizer.Result r, long[] shape) {
        return null; // 由 out.packed 另行维护，见 QuantizedModel.packed()
    }

    /**
     * 相对误差：{@code ||x - x_hat||_F / ||x||_F}。
     */
    static double relativeError(Tensor a, Tensor b) {
        if (a == null || b == null || !a.defined() || !b.defined()) return 0;
        Tensor diff = a.to(torch.ScalarType.Float).sub(b.to(torch.ScalarType.Float));
        double num = diff.pow(new Scalar(2)).sum().item_double();
        double den = a.to(torch.ScalarType.Float).pow(new Scalar(2)).sum().item_double();
        diff.close();
        return den > 0 ? Math.sqrt(num / den) : 0.0;
    }

    /** float 数组 → Tensor。 */
    static Tensor fromFloats(float[] values, long[] shape,
                              org.bytedeco.pytorch.TensorOptions opts) {
        return GroupWiseQuantizer.fromFloats(values, shape);
    }
}
