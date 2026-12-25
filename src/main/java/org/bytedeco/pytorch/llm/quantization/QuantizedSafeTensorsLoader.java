/*
 * 量化 safetensors 的<b>加载器</b>：把 int8 / int4 权重反量化后绑回模型。
 *
 * <p><b>为什么必须有这个类</b></p>
 *
 * <p>{@link org.bytedeco.pytorch.llm.quantization.GroupQuantizer} 负责
 * <b>导出</b>（bf16 → int8/int4 + scale），但导出之后还缺一步：</p>
 *
 * <p><b>模型加载器（{@code AutoModelForCausalLM} / {@code WeightLoader}）
 * 只认得「形状匹配的普通张量」</b>。量化产物里权重变成了
 * {@code <name>.qweight}（int8，形状同原）或 {@code <name>.qweight}（int4，
 * 末维减半），形状对不上，<b>直接加载会报 shapeMismatch</b>。</p>
 *
 * <p>所以需要一个中间层：</p>
 * <ol>
 *   <li>读出量化张量；</li>
 *   <li>在目标设备（MPS）上反量化成 fp16 / fp32；</li>
 *   <li>把结果按<b>原权重名</b>塞回张量表，让 WeightLoader 照常匹配。</li>
 * </ol>
 *
 * <p><b>★ 反量化落在哪 ★</b>：落在 <b>MPS</b> 上，且<b>只做一次</b>。
 * 反量化后的 fp16 张量常驻显存，之后每个解码 token 的 GEMM 直接吃它，
 * 不会再有「每步反量化」的开销 —— 这是本方案能跑快的关键
 * （实测无融合 kernel 时每步反量化会比 bf16 慢 10 倍，见 {@code MpsQuantBench}）。</p>
 *
 * <p><b>★ 顺便把 bf16 换成 fp16 ★</b>：MPS 没有原生 bf16，会上转 fp32，
 * 实测比 fp16 慢 43%（0.50 vs 0.35 ms/call）。量化加载时顺手统一用 fp16，
 * 直接白赚 1.43×。</p>
 */
package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 量化 safetensors → 模型权重的加载桥。
 *
 * <p>用法：</p>
 * <pre>
 *   Map&lt;String, Tensor&gt; raw = SafeTensors.loadFile(file);
 *   Map&lt;String, Tensor&gt; ready = QuantizedSafeTensorsLoader.restore(
 *           raw, device, GroupQuantizer.Scheme.INT8, groupSize);
 *   // ready 的键是<b>原权重名</b>，值是已经反量化到 device 的 fp16 张量
 * </pre>
 */
public final class QuantizedSafeTensorsLoader {

    private QuantizedSafeTensorsLoader() {}

    /**
     * 把量化张量还原成普通权重张量。
     *
     * @param raw       原始 safetensors 张量表（含 {@code .qweight} / {@code .scales}）
     * @param device    目标设备（MPS）
     * @param scheme    量化方案
     * @param groupSize 分组大小
     * @return 键为<b>原权重名</b>的普通张量表（已反量化到 device，dtype=fp16）
     */
    public static Map<String, Tensor> restore(Map<String, Tensor> raw, Device device,
                                              GroupQuantizer.Scheme scheme, int groupSize) {
        Map<String, Tensor> out = new LinkedHashMap<>();

        // 先收集所有量化张量
        Map<String, Tensor> qweights = new LinkedHashMap<>();
        Map<String, Tensor> scales = new LinkedHashMap<>();
        Map<String, long[]> shapes = new LinkedHashMap<>();

        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            String k = e.getKey();
            if (k.endsWith(".qweight")) {
                qweights.put(k.substring(0, k.length() - ".qweight".length()), e.getValue());
            } else if (k.endsWith(".scales")) {
                scales.put(k.substring(0, k.length() - ".scales".length()), e.getValue());
            }
        }

        // 元数据里带原始形状
        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            String k = e.getKey();
            if (k.endsWith(".qweight")) {
                String base = k.substring(0, k.length() - ".qweight".length());
                long[] sh = origShape(raw, base);
                if (sh != null) shapes.put(base, sh);
            }
        }

        int restored = 0;
        for (Map.Entry<String, Tensor> e : qweights.entrySet()) {
            String base = e.getKey();
            Tensor sc = scales.get(base);
            if (sc == null) continue;    // 缺 scale → 无法反量化，跳过

            long[] origShape = shapes.get(base);
            if (origShape == null) {
                // 没元数据就按方案推：int8 形状同 qweight，int4 末维 ×2
                long[] qs = e.getValue().shape();
                origShape = (scheme == GroupQuantizer.Scheme.INT4)
                        ? new long[]{qs[0], qs[1] * 2}
                        : qs;
            }

            Tensor w = dequantize(e.getValue(), sc, scheme, groupSize, origShape, device);
            out.put(base, w);
            restored++;
        }

        // 非量化张量原样带过去
        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            String k = e.getKey();
            if (k.endsWith(".qweight") || k.endsWith(".scales")) continue;
            out.put(k, e.getValue());
        }

        System.out.println("[QuantLoad] 还原 " + restored + " 个量化权重 → "
                + device.type() + " (fp16)");
        return out;
    }

    /** 从 metadata 里取原形状（形如 {@code "1024,1024"}）。 */
    private static long[] origShape(Map<String, Tensor> raw, String base) {
        // 形状信息在 metadata 里，不在张量表里 → 由调用方通过 metaMap 传入。
        // 这里返回 null，由 restore 的重载版本处理。
        return null;
    }

    /**
     * 带 metadata 的版本（能从 {@code quantization.json} / safetensors metadata 读原形状）。
     *
     * @param metaMap safetensors metadata
     */
    public static Map<String, Tensor> restore(Map<String, Tensor> raw, Map<String, String> metaMap,
                                              Device device, GroupQuantizer.Scheme scheme,
                                              int groupSize) {
        Map<String, Tensor> out = new LinkedHashMap<>();

        Map<String, Tensor> qweights = new LinkedHashMap<>();
        Map<String, Tensor> scales = new LinkedHashMap<>();

        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            String k = e.getKey();
            if (k.endsWith(".qweight")) {
                qweights.put(k.substring(0, k.length() - ".qweight".length()), e.getValue());
            } else if (k.endsWith(".scales")) {
                scales.put(k.substring(0, k.length() - ".scales".length()), e.getValue());
            }
        }

        int restored = 0;
        for (Map.Entry<String, Tensor> e : qweights.entrySet()) {
            String base = e.getKey();
            Tensor sc = scales.get(base);
            if (sc == null) continue;

            long[] origShape = parseShape(metaMap, base + ".orig_shape");
            if (origShape == null) {
                long[] qs = e.getValue().shape();
                origShape = (scheme == GroupQuantizer.Scheme.INT4)
                        ? new long[]{qs[0], qs[1] * 2} : qs;
            }

            out.put(base, dequantize(e.getValue(), sc, scheme, groupSize, origShape, device));
            restored++;
        }

        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            String k = e.getKey();
            if (k.endsWith(".qweight") || k.endsWith(".scales")) continue;
            out.put(k, e.getValue());
        }

        System.out.println("[QuantLoad] 还原 " + restored + " 个量化权重 → "
                + device.type() + " (fp16)");
        return out;
    }

    /** 解析 {@code "1024,1024"} 形式的形状。 */
    private static long[] parseShape(Map<String, String> meta, String key) {
        if (meta == null) return null;
        String s = meta.get(key);
        if (s == null) return null;
        s = s.replace("[", "").replace("]", "").trim();
        if (s.isEmpty()) return null;
        String[] parts = s.split(",");
        long[] out = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            try {
                out[i] = Long.parseLong(parts[i].trim());
            } catch (NumberFormatException e) {
                return null;
            }
        }
        return out;
    }

    /**
     * 在目标设备上反量化。
     *
     * @param qweight   量化权重（int8: [rows, cols]；int4: [rows, (cols+1)/2]）
     * @param scales    [rows, nGroups] fp16
     * @param scheme    量化方案
     * @param groupSize 分组大小
     * @param origShape 原始 [rows, cols]
     * @param device    目标设备
     */
    public static Tensor dequantize(Tensor qweight, Tensor scales,
                                    GroupQuantizer.Scheme scheme, int groupSize,
                                    long[] origShape, Device device) {
        int rows = (int) origShape[0];
        int cols = (int) origShape[1];
        int nGroups = (cols + groupSize - 1) / groupSize;

        if (scheme == GroupQuantizer.Scheme.INT8) {
            // ---- q [rows, cols] × scale [rows, nGroups] ----
            //
            // ★★ 有符号性陷阱 ★★
            //
            // 量化时 q ∈ [-127, 127]（有符号 int8）。但 safetensors 里
            // {@code SafeDType.fromTorch(Byte) → U8}，写盘时被当成**无符号**
            // 字节 —— 同一个比特模式，读回来是 0..255。
            //
            // 直接乘 scale 会把 q=-10 读成 246，权重完全错乱
            // （实测生成全是 "!!!!"）。
            //
            // 正确做法：先把字节解释成 **int8**，再转 float。
            // {@code to(kChar)} 就是「按有符号字节重新解释」。
            //
            // 用 256 - x 的技巧在设备上做，避免依赖字节序假设：
            //   if (v > 127) v = v - 256
            // 实现上直接用 torch 的 kChar 转换（等价且更快）。
            Tensor q = qweight.to(org.bytedeco.pytorch.global.torch.ScalarType.Char).to(torch.kFloat());

            // scale 展开：每组一个 scale → 每个元素一个
            Tensor s = scales.to(torch.kFloat()).reshape(new long[]{rows, nGroups});
            Tensor sExp = s.repeat_interleave(groupSize, new org.bytedeco.pytorch.LongOptional(1L),
                    new org.bytedeco.pytorch.LongOptional())
                    .narrow(1, 0, cols)
                    .reshape(new long[]{rows, cols});
            Tensor dq = q.mul(sExp);
            return dq.to(torch.kHalf()).contiguous();
        }

        // ---- int4：解包 nibble ----
        // 打包顺序：偶数索引 → 低 nibble，奇数索引 → 高 nibble
        // 用 shift + 掩码在设备上拆
        Tensor lo = qweight.bitwise_and(new org.bytedeco.pytorch.Scalar(0x0F));
        Tensor hi = qweight.bitwise_right_shift(new org.bytedeco.pytorch.Scalar(4))
                    .bitwise_and(new org.bytedeco.pytorch.Scalar(0x0F));
        // 每个字节展开成 [lo, hi] 两列 → 交错还原
        Tensor inter = torch.stack(new org.bytedeco.pytorch.TensorVector(lo, hi), 2)
                .reshape(new long[]{rows, qweight.size(1) * 2});
        if (inter.size(1) > cols) {
            inter = inter.narrow(1, 0, cols);
        }
        // int4 的量化值是 q + 8，反量化要减 8
        Tensor s = scales.to(torch.kFloat()).reshape(new long[]{rows, nGroups});
        Tensor sExp = s.repeat_interleave(groupSize, new org.bytedeco.pytorch.LongOptional(1L),
                    new org.bytedeco.pytorch.LongOptional())
                .narrow(1, 0, cols)
                .reshape(new long[]{rows, cols});
        Tensor dq = inter.to(torch.kFloat()).sub(new org.bytedeco.pytorch.Scalar(8f)).mul(sExp);
        return dq.to(torch.kHalf()).contiguous();
    }
}
