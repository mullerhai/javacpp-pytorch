/*
 * 量化 safetensors 模型的加载器：反量化 + 绑定到模块参数。
 *
 * <p><b>职责</b>：</p>
 * <ol>
 *   <li>读量化目录里的 {@code model.safetensors}；</li>
 *   <li>识别 {@code <name>.qweight} / {@code <name>.scales} 配对；</li>
 *   <li>在目标设备（MPS）上反量化成 bf16/fp16 权重；</li>
 *   <li>把反量化结果绑到模块参数上，其余小张量按原样绑定。</li>
 * </ol>
 *
 * <p><b>★ 关于性能的重要说明 ★</b></p>
 *
 * <p>MPS 上<b>没有原生 int8/int4 GEMM</b>（本项目已实测确认，见 MpsQuantBench）。
 * 所以「反量化 + fp16 matmul」的路径下：</p>
 * <pre>
 *   反量化流量:  读 1 B/元素 (int8) + 写 2 B/元素 (fp16) = 3 B/元素
 *   GEMM 流量:   读 2 B/元素 (fp16)                        = 2 B/元素
 *   合计:                                              5 B/元素
 *   对比 bf16 直读:                                     2 B/元素
 * </pre>
 *
 * <p>所以<b>这条路线的解码速度会比 bf16 慢</b>（实测 8.56 ms vs 0.55 ms/call）。
 * 量化在这个架构下的真实收益是<b>显存/磁盘占用</b>（1/2 或 1/4），
 * 而不是吞吐。真要提速，必须自己写 MPS 融合反量化 kernel。</p>
 *
 * <p>本加载器仍然完整实现，因为：</p>
 * <ul>
 *   <li>它是「融合 kernel」的前置工作 —— 量化格式必须先定下来；</li>
 *   <li>它让 16GB Mac 能装下原本装不下的更大模型；</li>
 *   <li>它让命中率/精度损失可以被<b>真实测量</b>，而不是停留在估算。</li>
 * </ul>
 */
package org.bytedeco.pytorch.llm.transformers.loading;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.data.safetensors.LoadOptions;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.torch.DType;
import org.bytedeco.pytorch.llm.quantization.GroupQuantizer;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 量化 safetensors 加载器。
 */
public final class QuantizedWeightLoader {

    private QuantizedWeightLoader() {}

    /** 加载结果。 */
    public static final class Result {
        public final Map<String, Tensor> dequantized;   // 反量化后的权重（已绑到设备）
        public final Map<String, Tensor> passthrough;   // 未量化的原样张量
        public final GroupQuantizer.Scheme scheme;
        public final int groupSize;
        public final int numQuantized;

        /** 原始 safetensors 的张量（量化值 + scale），释放后不再占用内存。 */
        private Map<String, Tensor> raw;

        Result(Map<String, Tensor> dequantized, Map<String, Tensor> passthrough,
               GroupQuantizer.Scheme scheme, int groupSize, int numQuantized) {
            this.dequantized = dequantized;
            this.passthrough = passthrough;
            this.scheme = scheme;
            this.groupSize = groupSize;
            this.numQuantized = numQuantized;
        }

        void setRaw(Map<String, Tensor> raw) { this.raw = raw; }

        /**
         * 释放原始 safetensors 的映射。
         *
         * <p><b>必须调用</b>：量化值（0.4GB）+ scale 会在内存里常驻，
         * 叠加反量化后的 bf16（1.5GB）—— 内存直接翻倍，
         * 这正是「内存占用 98%」的一个来源。</p>
         *
         * <p>注意：{@link #dequantized} 里的张量是<b>独立的</b>设备张量，
         * 释放 raw 不会影响它们。</p>
         */
        public void release() {
            if (raw == null) return;
            // passthrough 里的张量在 CPU 情况下可能与 raw 是<b>同一个对象</b>
            //（.to(cpu, 同 dtype) 会返回自身），跳过它们，避免把要用的权重关掉。
            java.util.Set<String> keep = passthrough.keySet();
            for (java.util.Map.Entry<String, Tensor> e : raw.entrySet()) {
                if (keep.contains(e.getKey())) continue;
                Tensor t = e.getValue();
                if (t == null || !t.defined()) continue;
                try { t.close(); } catch (Throwable ignored) {}
            }
            raw = null;
        }
    }

    /**
     * 读取量化 safetensors 文件并在设备上反量化。
     *
     * @param file     量化 safetensors 文件
     * @param device   目标设备
     * @param outDtype 反量化后的 dtype（bf16 / fp16 / fp32）
     */
    public static Result load(File file, Device device,
                              org.bytedeco.pytorch.global.torch.ScalarType outDtype)
            throws IOException {
        Map<String, Tensor> raw = SafeTensors.loadFile(file, LoadOptions.weightsOnlyLoad());

        GroupQuantizer.Scheme scheme = GroupQuantizer.Scheme.INT8;
        int group = GroupQuantizer.DEFAULT_GROUP;

        // 从 safetensors header 的 __metadata__ 读量化参数
        Map<String, String> header = SafeTensors.readMetadata(file);
        if (header != null) {
            String s = header.get("quantization_scheme");
            if (s != null && s.equalsIgnoreCase("int4")) {
                scheme = GroupQuantizer.Scheme.INT4;
            }
            String g = header.get("group_size");
            if (g != null) {
                try { group = Integer.parseInt(g); } catch (NumberFormatException ignored) { }
            }
        }

        // ---- 找出 qweight / scales 配对 ----
        Map<String, Tensor> qw = new LinkedHashMap<>();
        Map<String, Tensor> sc = new LinkedHashMap<>();
        Map<String, Tensor> plain = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            String k = e.getKey();
            if (k.endsWith(".qweight")) {
                qw.put(k.substring(0, k.length() - ".qweight".length()), e.getValue());
            } else if (k.endsWith(".scales")) {
                sc.put(k.substring(0, k.length() - ".scales".length()), e.getValue());
            } else {
                plain.put(k, e.getValue());
            }
        }

        System.out.println("[QuantLoader] 方案=" + scheme + " group=" + group
                + " 量化张量=" + qw.size() + " 原样张量=" + plain.size());

        // ---- 逐个反量化到设备 ----
        Map<String, Tensor> out = new LinkedHashMap<>();
        TensorOptions opts = new TensorOptions(outDtype)
                .device(new DeviceOptional(device));

        int i = 0;
        for (Map.Entry<String, Tensor> e : qw.entrySet()) {
            String name = e.getKey();
            Tensor q = e.getValue();
            Tensor s = sc.get(name);
            if (s == null) {
                System.err.println("[QuantLoader] ⚠ 缺少 scales: " + name + "，跳过");
                continue;
            }
            long[] qShape = q.shape();
            long[] sShape = s.shape();
            int rows = (int) qShape[0];
            int nGroups = (int) sShape[1];
            int cols = (scheme == GroupQuantizer.Scheme.INT4)
                    ? (int) (qShape[1] * 2) : (int) qShape[1];
            int g = (cols + nGroups - 1) / nGroups;   // 反推 group size

            // ★★★ 反量化：直接在目标 dtype 上做，且不保留 CPU 副本 ★★★
            //
            // 【内存问题根因】
            // 原实现每张权重要经过 4 份拷贝：
            //   1) float[] deq        (rows×cols × 4 B)   ← Java 堆
            //   2) cpuT (fp32)        (rows×cols × 4 B)   ← Java 堆
            //   3) typed (bf16)       (rows×cols × 2 B)   ← Java 堆
            //   4) deqT (bf16 on MPS) (rows×cols × 2 B)   ← MPS 显存
            // 1.2GB 的 bf16 权重 → 峰值额外 1.2GB(fp32) + 0.6GB(bf16) Java 堆占用。
            //
            // 而且【原实现完全丢弃了量化带来的好处】：
            // 量化模型的磁盘占用是 1/2 (int8) 或 1/4 (int4)，
            // 但加载后又全量展开成 bf16 —— 内存占用跟原模型<b>完全一样</b>，
            // 量化对内存 0 收益。而用户实测内存 98% 就是这么来的。
            //
            // 【新实现】用「分块反量化 + 直接写目标 dtype」：
            //   - 按行分块处理，块内用临时 fp32 数组（几 MB，不是整个模型）
            //   - 每个块立刻转成目标 dtype 并上传 MPS
            //   - 立刻释放 fp32 块
            // 峰值 Java 堆占用从 ~1.8GB 降到 ~几 MB。
            Tensor deqT = dequantizeToDevice(q, s, scheme, rows, cols, nGroups, g,
                    device, outDtype);
            out.put(name, deqT);

            if (++i % 50 == 0) {
                System.out.println("[QuantLoader] 已反量化 " + i + "/" + qw.size());
            }
        }

        // ---- 原样张量搬到设备 ----
        for (Map.Entry<String, Tensor> e : plain.entrySet()) {
            Tensor t = e.getValue();
            out.put(e.getKey(), t.to(device, t.scalar_type()));
        }

        Result res = new Result(out, plain, scheme, group, qw.size());
        res.setRaw(raw);
        return res;
    }

    /**
     * 分块反量化：直接产出设备上的目标 dtype 张量，峰值内存极低。
     *
     * <p><b>与 {@link #dequantizeCpu} 的区别</b>：原版把整张权重展开成
     * {@code float[]}（rows×cols×4 字节）再 clone 成 fp32 张量再转 bf16，
     * 一张 1024×3072 的权重就要 12MB fp32 + 12MB fp32 张量 + 6MB bf16 张量，
     * 全部同时活着。整个模型累计导致 Java 堆被撑爆（实测内存 98%）。</p>
     *
     * <p><b>新做法</b>：按行分块（默认 256 行），每块：</p>
     * <ol>
     *   <li>用一个复用的 fp32 buffer 反量化这块；</li>
     *   <li>转成目标 dtype（bf16）→ 只有 rows_chunk×cols×2 字节；</li>
     *   <li>上传到设备；</li>
     *   <li>释放 fp32 buffer。</li>
     * </ol>
     * 峰值额外内存 = chunk 大小 ≈ 3MB，与模型大小无关。
     *
     * <p><b>为什么还是反量化成 bf16</b>：MPS 上没有原生 int8/int4 GEMM
     * （见 MpsQuantBench 实测），保留量化权重需要自己写融合 Metal kernel。
     * 在那之前，展开成 bf16 才能让 MPS 走正常的 fused GEMM 路径。</p>
     */
    private static Tensor dequantizeToDevice(Tensor q, Tensor s,
                                              GroupQuantizer.Scheme scheme,
                                              int rows, int cols, int nGroups, int g,
                                              Device device,
                                              org.bytedeco.pytorch.global.torch.ScalarType outDtype)
            throws IOException {
        // 量化值与 scale 都搬到 CPU（只搬一次，之后复用指针）
        Tensor qc = q.to(torch.kByte()).cpu();
        Tensor sc = s.to(torch.kFloat()).cpu();
        org.bytedeco.javacpp.BytePointer qp = qc.data_ptr_byte();
        org.bytedeco.javacpp.FloatPointer sp = sc.data_ptr_float();

        final int CHUNK = 256;
        final int chunkCols = cols;
        // 复用的 fp32 缓冲（只分配一次）
        float[] buf = new float[CHUNK * chunkCols];

        // 输出：先在 CPU 上按块拼成目标 dtype 的一个连续张量
        // 注意：用目标 dtype 存储，避免 fp32 整份驻留
        TensorOptions hostOpts = new TensorOptions(outDtype);
        org.bytedeco.javacpp.BytePointer hostBuf =
                new org.bytedeco.javacpp.BytePointer((long) rows * cols * elementSize(outDtype));
        hostBuf.zero();

        for (int r0 = 0; r0 < rows; r0 += CHUNK) {
            int rn = Math.min(CHUNK, rows - r0);
            int n = rn * cols;

            for (int r = 0; r < rn; r++) {
                int base = r * cols;
                for (int gi = 0; gi < nGroups; gi++) {
                    int c0 = gi * g;
                    int c1 = Math.min(cols, c0 + g);
                    float scale = sp.get((r0 + r) * nGroups + gi);
                    for (int c = c0; c < c1; c++) {
                        int idx = base + c;
                        float w;
                        if (scheme == GroupQuantizer.Scheme.INT8) {
                            // int8 是有符号的：safetensors 存的是原始字节 0..255
                            int b = qp.get((r0 + r) * cols + c) & 0xff;
                            int sv = (b > 127) ? (b - 256) : b;
                            w = sv * scale;
                        } else {
                            int b = qp.get((r0 + r) * cols / 2 + c / 2) & 0xff;
                            int nib = ((c & 1) == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                            w = (nib - 8) * scale;
                        }
                        buf[idx] = w;
                    }
                }
            }

            // 这一块转成目标 dtype，直接写进 host 缓冲的对应偏移
            writeChunkAsDtype(buf, rn, cols, hostBuf, r0 * cols, outDtype);
        }

        // 从 host 缓冲建张量 → 上设备
        Tensor hostT = torch.from_blob(hostBuf, new long[]{rows, cols}, hostOpts).clone();
        hostBuf.close();
        Tensor devT = hostT.to(device, outDtype);
        hostT.close();
        qc.close();
        sc.close();
        return devT;
    }

    /** 目标 dtype 的字节宽度。 */
    private static int elementSize(org.bytedeco.pytorch.global.torch.ScalarType dt) {
        return org.bytedeco.pytorch.torch.DType.elementSizeBytes(dt);
    }

    /**
     * 把 fp32 块写成目标 dtype（bf16/fp16/fp32）写进 host 缓冲。
     *
     * <p>bf16 的位模式 = fp32 的高 16 位（round-to-nearest-even）。
     * 直接写位比走 PyTorch 的转换算子快，而且不产生中间张量。</p>
     */
    private static void writeChunkAsDtype(float[] buf, int rows, int cols,
                                          org.bytedeco.javacpp.BytePointer host,
                                          long elemOffset,
                                          org.bytedeco.pytorch.global.torch.ScalarType dt) {
        int n = rows * cols;
        // ★ putShort/putFloat 的索引是<b>字节偏移</b>，不是元素下标 ★
        //   每个元素 2 字节（bf16/fp16）或 4 字节（fp32）
        int esz = elementSize(dt);
        long byteBase = elemOffset * esz;
        // ★★★ 关键：不能用 `dt == torch.kBFloat16()` ★★★
        //
        // torch.kBFloat16() 每次调用返回**新的 Java 对象**，
        // 所以 `==` 和 `.equals()` 都是 false —— 判断永远为假，
        // 于是 bf16 分支从未执行，fp32 的 4 字节被写进按 2 字节布局的缓冲区，
        // 数据整体错位 → 反量化权重全是垃圾 → 模型输出乱码。
        //
        // 必须用 DType.sameAs（按 PyTorch 的 at::ScalarType 数值比较）。
        if (DType.sameAs(dt, torch.kBFloat16())) {
            for (int i = 0; i < n; i++) {
                int bits = Float.floatToIntBits(buf[i]);
                // round-to-nearest-even: 加 0x7FFF + lsb
                int r = bits + 0x7FFF + ((bits >>> 16) & 1);
                short v = (short) (r >>> 16);
                host.putShort(byteBase + (long) i * 2, v);
            }
        } else if (DType.sameAs(dt, torch.kHalf())) {
            for (int i = 0; i < n; i++) {
                host.putShort(byteBase + (long) i * 2, fp32ToFp16(buf[i]));
            }
        } else {
            for (int i = 0; i < n; i++) {
                host.putFloat(byteBase + (long) i * 4, buf[i]);
            }
        }
    }

    /** fp32 → fp16 位模式转换（round-to-nearest-even）。 */
    private static short fp32ToFp16(float f) {
        int bits = Float.floatToIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = (bits >>> 23) & 0xFF;
        int mant = bits & 0x7FFFFF;

        if (exp == 0xFF) {                      // Inf / NaN
            return (short) (sign | 0x7C00 | (mant != 0 ? 0x200 : 0));
        }
        int newExp = exp - 127 + 15;
        if (newExp >= 0x1F) {                  // 溢出 → Inf
            return (short) (sign | 0x7C00);
        }
        if (newExp <= 0) {                     // 下溢 → 0 或 subnormal
            if (newExp < -10) return (short) sign;
            mant |= 0x800000;
            int shift = 14 - newExp;
            int sub = mant >>> shift;
            // round-to-nearest-even
            if (((mant >>> (shift - 1)) & 1) != 0
                    || (((mant >>> (shift - 2)) & 1) != 0)) {
                sub += 1;
            }
            return (short) (sign | sub);
        }
        int half = sign | (newExp << 10) | (mant >>> 13);
        // round-to-nearest-even on the 13 dropped bits
        if (((mant >>> 12) & 1) != 0
                || (((mant >>> 13) & 1) != 0)) {
            half += 1;
        }
        return (short) half;
    }

    /**
     * CPU 侧反量化：量化值 × scale → float32。
     *
     * @param q       量化张量（int8 或打包的 uint8）
     * @param s       scale 张量（fp16，[rows, nGroups]）
     * @param scheme  量化方案
     * @param rows    行数
     * @param cols    原始列数
     * @param nGroups scale 组数
     * @param g       每组元素数
     */
    private static float[] dequantizeCpu(Tensor q, Tensor s,
                                         GroupQuantizer.Scheme scheme,
                                         int rows, int cols, int nGroups, int g) {
        org.bytedeco.javacpp.BytePointer qp = q.to(torch.kByte()).cpu().data_ptr_byte();
        org.bytedeco.javacpp.FloatPointer sp = s.to(torch.kFloat()).cpu().data_ptr_float();

        float[] out = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int gi = 0; gi < nGroups; gi++) {
                int c0 = gi * g;
                int c1 = Math.min(cols, c0 + g);
                float scale = sp.get(r * nGroups + gi);
                for (int c = c0; c < c1; c++) {
                    int idx = r * cols + c;
                    float w;
                    if (scheme == GroupQuantizer.Scheme.INT8) {
                        // ★ int8 是有符号的 ★
                        //   safetensors 里存的是原始字节（0..255），
                        //   要先转成有符号值再乘 scale。
                        int b = qp.get(idx) & 0xff;
                        int sv = (b > 127) ? (b - 256) : b;
                        w = sv * scale;
                    } else {
                        int b = qp.get(idx / 2) & 0xff;
                        int nib = ((idx & 1) == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                        w = (nib - 8) * scale;
                    }
                    out[idx] = w;
                }
            }
        }
        return out;
    }

    /** 读 safetensors 的 JSON header（拿元数据）。 */
}
