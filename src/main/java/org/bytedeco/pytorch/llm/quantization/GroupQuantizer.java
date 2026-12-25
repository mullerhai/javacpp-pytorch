/*
 * safetensors 的 int4 / int8 权重量化器（分组对称量化）。
 *
 * <p><b>为什么用「分组对称量化」而不是 GGUF 的 K-quant</b></p>
 *
 * <p>GGUF 的 Q4_K/Q6_K 布局是为 llama.cpp 的 Metal kernel 设计的，
 * 在 PyTorch MPS 上没有对应的融合算子。而本项目走的是
 * <b>safetensors → torch 张量 → MPS matmul</b> 这条路，
 * 所以量化格式必须能被 MPS 原生算子直接消费。</p>
 *
 * <p>本实现采用 GPTQ/AWQ 同款的<b>分组对称量化</b>：</p>
 * <ul>
 *   <li>权重按行切成 group（默认 128），每组独立算一个 scale；</li>
 *   <li>int8：q = round(w / scale)，scale 存 fp16；</li>
 *   <li>int4：q = round(w / scale) + 8，量化为无符号 4bit（0..15），
 *       再<b>打包成 2 个 4bit 一个字节</b>，省一半空间；</li>
 *   <li>反量化：w = (q - 8) * scale（int4）/ w = q * scale（int8）。</li>
 * </ul>
 *
 * <p><b>关键设计决策：量化后直接存成「int8/fp16 张量」而不是原始 4bit 字节</b>。</p>
 *
 * <p>原因：MPS 上<b>没有 int8 GEMM</b>（本项目已实测确认）。
 * 所以任何量化方案最终都要在 MPS 上反量化回 fp16/fp32 再做 matmul。
 * 如果把 4bit 打包字节直接存进 safetensors，反量化步骤要在
 * MPS 上做 unpack + 移位 + 乘 scale，这一步本身就是一次全量读+写，
 * <b>总流量不降反升</b>。</p>
 *
 * <p>所以本量化器的目标是：</p>
 * <ol>
 *   <li><b>让权重在显存/磁盘里变小</b>（int8 减半，int4 减到 1/4）；</li>
 *   <li><b>反量化开销可控</b>（用 PyTorch 原生算子，不写自定义 kernel）；</li>
 *   <li><b>给出真实可测的 tok/s 数字</b>，让用户判断值不值得继续优化 kernel。</li>
 * </ol>
 *
 * <p><b>诚实说明</b>：在没有融合反量化 kernel 的前提下，
 * int8 量化<b>不会</b>让解码变快（详见 MpsQuantBench 实测）——
 * int8→fp16 反量化+GEMM 是 8.56 ms/call，而 bf16 纯 GEMM 只要 0.55 ms/call。
 * 本量化器仍然有价值，因为它：</li>
 * <ul>
 *   <li>让模型体积降到 1/2（int8）—— 16GB Mac 上能装下更大的模型；</li>
 *   <li>让 KV cache 也能量化；</li>
 *   <li>是「自己写 MPS 融合 kernel」的必要前置工作（量化格式必须先定下来）。</li>
 * </ul>
 */
package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 分组对称量化器：float 权重 → int8 / int4（打包）+ fp16 scale。
 */
public final class GroupQuantizer {

    /** 默认分组大小（GPTQ/AWQ 常用 128）。 */
    public static final int DEFAULT_GROUP = 128;

    public enum Scheme {
        /** 8bit 有符号，q ∈ [-127, 127]，scale 存 fp16。 */
        INT8,
        /** 4bit 无符号，q ∈ [0, 15]（打包成 nibble），scale 存 fp16。 */
        INT4
    }

    /**
     * 一个量化张量的产物。
     *
     * <p>INT8：{@code qweight} 为 int8 张量（形状同原权重），{@code scales} 为 [rows, groups] fp16。</p>
     * <p>INT4：{@code qweight} 为 uint8 张量（末维减半，每字节 2 个 nibble），
     *        {@code scales} 为 [rows, groups] fp16。</p>
     */
    public static final class Quantized {
        public final Scheme scheme;
        public final Tensor qweight;
        public final Tensor scales;
        public final long[] shape;
        public final int groupSize;

        Quantized(Scheme scheme, Tensor qweight, Tensor scales, long[] shape, int groupSize) {
            this.scheme = scheme;
            this.qweight = qweight;
            this.scales = scales;
            this.shape = shape;
            this.groupSize = groupSize;
        }

        /** 每元素平均字节数（不含 scale 开销）。 */
        public double bytesPerElement() {
            return scheme == Scheme.INT8 ? 1.0 : 0.5;
        }
    }

    private GroupQuantizer() {}

    // ==================================================================
    // 入口
    // ==================================================================

    /**
     * 量化一个 2D 权重矩阵。
     *
     * @param weight  2D float 张量（[out, in]）
     * @param scheme  量化方案
     * @param group   分组大小
     * @param device  目标设备（MPS / CPU）
     */
    public static Quantized quantize(Tensor weight, Scheme scheme, int group,
                                     org.bytedeco.pytorch.Device device) {
        if (weight.dim() != 2) {
            throw new IllegalArgumentException("只支持 2D 权重，实际维度=" + weight.dim());
        }
        long[] shape = weight.shape();
        int rows = (int) shape[0];
        int cols = (int) shape[1];
        int g = group > 0 ? group : DEFAULT_GROUP;

        // ---- 取到 CPU 做量化（逐行、逐组，避免大 float[] 堆占用）----
        Tensor cpu = weight.to(torch.kFloat()).cpu().contiguous();
        org.bytedeco.javacpp.FloatPointer fp = cpu.data_ptr_float();

        int nGroups = (cols + g - 1) / g;
        // scale：每行每组一个 fp16
        float[] scaleBuf = new float[rows * nGroups];
        // 量化值：int8 用 byte[]，int4 用打包后的 byte[]
        int qElems = (scheme == Scheme.INT4) ? (rows * cols + 1) / 2 : rows * cols;
        byte[] qBuf = new byte[qElems];

        for (int r = 0; r < rows; r++) {
            for (int gi = 0; gi < nGroups; gi++) {
                int c0 = gi * g;
                int c1 = Math.min(cols, c0 + g);
                int n = c1 - c0;

                // ---- 求该组的 absmax ----
                float amax = 0f;
                for (int i = 0; i < n; i++) {
                    float v = Math.abs(fp.get(r * (long) cols + c0 + i));
                    if (v > amax) amax = v;
                }
                // int8：q = round(w/scale)，scale = amax/127
                // int4：q = round(w/scale)+8，scale = amax/7（4bit 存 0..15，需偏移）
                float scale;
                if (amax == 0f) {
                    scale = 1f;
                } else if (scheme == Scheme.INT8) {
                    scale = amax / 127f;
                } else {
                    scale = amax / 7f;
                }
                scaleBuf[r * nGroups + gi] = scale;
                float inv = 1f / scale;

                // ---- 写量化值 ----
                for (int i = 0; i < n; i++) {
                    float w = fp.get(r * (long) cols + c0 + i);
                    if (scheme == Scheme.INT8) {
                        int q = Math.round(w * inv);
                        if (q < -127) q = -127;
                        if (q > 127) q = 127;
                        qBuf[r * cols + c0 + i] = (byte) q;
                    } else {
                        int q = Math.round(w * inv) + 8;
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                        int idx = r * cols + c0 + i;
                        // 打包：偶数索引放低 nibble，奇数索引放高 nibble
                        int byteIdx = idx / 2;
                        if ((idx & 1) == 0) {
                            qBuf[byteIdx] = (byte) ((qBuf[byteIdx] & 0xF0) | (q & 0x0F));
                        } else {
                            qBuf[byteIdx] = (byte) ((qBuf[byteIdx] & 0x0F) | ((q & 0x0F) << 4));
                        }
                    }
                }
            }
        }

        // ---- 构造成 torch 张量 ----
        org.bytedeco.pytorch.TensorOptions qOpts = new TensorOptions(torch.kByte())
                .device(new org.bytedeco.pytorch.DeviceOptional(device));
        org.bytedeco.pytorch.TensorOptions sOpts = new TensorOptions(torch.kFloat())
                .device(new org.bytedeco.pytorch.DeviceOptional(device));

        long[] qShape = (scheme == Scheme.INT4)
                ? new long[]{rows, (cols + 1) / 2}
                : new long[]{rows, cols};

        org.bytedeco.javacpp.BytePointer qPtr = new org.bytedeco.javacpp.BytePointer(qBuf);
        org.bytedeco.javacpp.FloatPointer sPtr = new org.bytedeco.javacpp.FloatPointer(scaleBuf);

        // ★★ 必须 clone() ★★
        //
        // torch.from_blob 创建的张量**不拥有**它指向的内存 —— 它只是借用
        // qPtr/sPtr 的裸地址。而 qPtr/sPtr 是方法内的局部变量，方法返回后
        // 会被 GC 回收 → 张量变成悬垂指针 → 后续访问直接 SIGSEGV
        // （实测崩在 libjniopenblas_nolapack.dylib 的 BytePointer.get）。
        //
        // clone() 让 ATen 分配并拥有自己的内存，qPtr/sPtr 就可以安全回收。
        //
        // ★★ scale 必须用 kFloat ★★
        //   from_blob 是**按字节重解释**，不做 dtype 转换。
        //   如果声明成 kHalf 而底层是 float32 数据，读出来就是垃圾值
        //   （实测相对误差 402689 —— 因为 half 把 float32 的字节当半精度解析）。
        Tensor qT = torch.from_blob(qPtr, qShape, qOpts).clone();
        Tensor sT = torch.from_blob(sPtr, new long[]{rows, nGroups}, sOpts).clone();

        qPtr.close();
        sPtr.close();
        cpu.close();
        return new Quantized(scheme, qT, sT, shape, g);
    }

    // ==================================================================
    // 反量化（用于把量化权重装回模型）
    // ==================================================================

    /**
     * 反量化回 float32（供 CPU 侧数值验证 / 精度评估用）。
     */
    public static float[] dequantize(Quantized q) {
        int rows = (int) q.shape[0];
        int cols = (int) q.shape[1];
        int nGroups = (cols + q.groupSize - 1) / q.groupSize;

        org.bytedeco.javacpp.BytePointer qp = q.qweight.to(torch.kByte()).cpu()
                .data_ptr_byte();
        org.bytedeco.javacpp.FloatPointer sp = q.scales.to(torch.kFloat()).cpu()
                .data_ptr_float();

        float[] out = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int gi = 0; gi < nGroups; gi++) {
                int c0 = gi * q.groupSize;
                int c1 = Math.min(cols, c0 + q.groupSize);
                float s = sp.get(r * nGroups + gi);
                for (int c = c0; c < c1; c++) {
                    int idx = r * cols + c;
                    float w;
                    if (q.scheme == Scheme.INT8) {
                        w = qp.get(idx) * s;
                    } else {
                        int b = qp.get(idx / 2) & 0xff;
                        int nib = ((idx & 1) == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                        w = (nib - 8) * s;
                    }
                    out[idx] = w;
                }
            }
        }
        return out;
    }

    /**
     * 反量化回 MPS 上的 fp16 张量（可直接 matmul）。
     *
     * <p>这一步是「无融合 kernel」方案的瓶颈所在，代价在 MpsQuantBench 里量化过。</p>
     */
    public static Tensor dequantizeToDevice(Quantized q, org.bytedeco.pytorch.Device device) {
        float[] w = dequantize(q);
        org.bytedeco.pytorch.TensorOptions opts = new TensorOptions(torch.kFloat())
                .device(new org.bytedeco.pytorch.DeviceOptional(device));
        // ★ clone()：from_blob 不拥有内存，wp 是局部变量会被 GC → 悬垂指针 ★
        org.bytedeco.javacpp.FloatPointer wp = new org.bytedeco.javacpp.FloatPointer(w);
        Tensor t = torch.from_blob(wp, q.shape, opts).clone();
        wp.close();
        return t;
    }

    // ==================================================================
    // safetensors 落盘
    // ==================================================================

    /**
     * 把量化结果写成一个 safetensors 文件。
     *
     * <p>约定命名：原权重名保持不变，额外写两个伴随张量：</p>
     * <ul>
     *   <li>{@code <name>.qweight} —— 量化值</li>
     *   <li>{@code <name>.scales} —— fp16 scale</li>
     * </ul>
     * 元数据里写 {@code quantization_scheme} / {@code group_size}，
     * 让加载端能识别并正确还原。</p>
     */
    public static void writeSafetensors(Map<String, Quantized> quantized,
                                        Map<String, long[]> shapes,
                                        java.io.File out,
                                        String schemeName, int groupSize) throws java.io.IOException {
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        for (Map.Entry<String, Quantized> e : quantized.entrySet()) {
            tensors.put(e.getKey() + ".qweight", e.getValue().qweight);
            tensors.put(e.getKey() + ".scales", e.getValue().scales);
        }
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("quantization_scheme", schemeName);
        meta.put("group_size", Integer.toString(groupSize));
        for (Map.Entry<String, long[]> e : shapes.entrySet()) {
            meta.put(e.getKey() + ".orig_shape", shapeStr(e.getValue()));
        }
        org.bytedeco.pytorch.data.safetensors.SafeTensors.save(tensors, out, meta);
    }

    private static String shapeStr(long[] shape) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < shape.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(shape[i]);
        }
        return sb.append(']').toString();
    }
}
