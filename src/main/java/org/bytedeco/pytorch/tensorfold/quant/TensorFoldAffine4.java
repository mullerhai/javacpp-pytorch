/*
 * TensorFold 1:1 企业级复刻 —— affine 4-bit 分组量化（q4 / group64）。
 *
 * <p><b>量化约定</b>：每 64 个权重一组，求出该组的 {@code scale} 与
 * {@code bias}，再把每个权重量化成 4 bit 码（{@code 0..15}）：</p>
 * <pre>{@code
 * lower = min(values),  upper = max(values)
 * bias  = lower                          // code 0 ↔ 组内最小值
 * step  = (upper - lower) / 15           // 16 级 → 15 个间隔
 * scale = -step                          // 符号约定：scale 恒为负
 * code  = clamp(round((value - bias) / step), 0, 15)
 * 反量化: value = bias - code * scale     // scale 为负 → 等价于 bias + code*step
 * }</pre>
 *
 * <p><b>为什么 scale 恒为负</b>：这是上游 MLX / Metal 内核的存储约定 ——
 * {@code scale} 用作「有符号步长」，符号位固定为负，从而让
 * {@code value = bias - code * scale} 这一条式子同时覆盖正负区间，
 * 而不必为不同的组切换减法/加法分支。</p>
 *
 * <p><b>为什么 bias = lower</b>：{@code code} 必须随数值<b>单调递增</b>，
 * 这样内核侧才能用无分支的查表 / 线性插值。{@code bias} 是 code 0 对应的值，
 * 因此必须取组内最小值。</p>
 *
 * <p><b>布局</b>：每组 64 个 4bit 码打包进 8 个 {@code u32}
 *（<b>低位优先</b>：第 i 个权重落在 {@code words[g*8 + i/8]} 的
 * {@code [4*(i%8) .. 4*(i%8)+4)} 位），这与 MLX 的 q4 字序一致。</p>
 *
 * <p><b>BF16 元数据</b>：{@code scale} / {@code bias} 都以 BF16 存储
 * （上游 {@code asBf16 = bf16_round.bits}），保证与 Metal kernel 逐位一致。
 * <b>量化时必须用「已舍入成 BF16」的 scale / bias 来算 code</b>，
 * 否则 code 是按未舍入的元数据算的，而反量化用的是舍入后的值，
 * 两者不一致会让误差放大到 0.2 以上。</p>
 */
package org.bytedeco.pytorch.tensorfold.quant;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * TensorFold affine4 量化器（4bit 分组量化，group = 64）。
 *
 * <p>量化约定见类级注释：{@code value = bias - code * scale}，
 * {@code scale} 恒为负、{@code bias} 为组内最小值、{@code code} 随数值单调递增。</p>
 */
public final class TensorFoldAffine4 {

    /** 每组的权重数（上游 group size = 64）。 */
    public static final int GROUP_SIZE = 64;
    /** 每组打包成的 u32 字数（64 × 4bit / 32bit = 8）。 */
    public static final int WORDS_PER_GROUP = GROUP_SIZE / 8;
    /** 量化级数（4 bit → 16 级）。 */
    public static final int LEVELS = 15;

    /** 量化结果（对齐上游 {@code Prepared}）。 */
    public static final class Prepared {
        /** 输出行数 n。 */
        public final int n;
        /** 输入列数 k（必须是 {@link #GROUP_SIZE} 的整数倍）。 */
        public final int k;
        /** 打包后的 4bit 码（长度 = n*k/8）。 */
        public final int[] words;
        /** 每组的 BF16 scale（长度 = n*k/64）。 */
        public final int[] scales;
        /** 每组的 BF16 bias（长度 = n*k/64）。 */
        public final int[] biases;

        Prepared(int n, int k, int[] words, int[] scales, int[] biases) {
            this.n = n;
            this.k = k;
            this.words = words;
            this.scales = scales;
            this.biases = biases;
        }

        /** 组数。 */
        public int numGroups() { return scales.length; }

        /** 打包后的字节数。 */
        public int packedBytes() { return words.length * 4; }

        @Override
        public String toString() {
            return "TensorFoldAffine4.Prepared{n=" + n + ", k=" + k
                    + ", groups=" + numGroups() + ", packedBytes=" + packedBytes() + '}';
        }
    }

    private TensorFoldAffine4() {}

    // ------------------------------------------------------------------
    // BF16 位操作（对齐上游 bf16_round.zig）
    // ------------------------------------------------------------------

    /**
     * float32 → BF16 位模式（round-to-nearest-even）。
     *
     * <p>对齐上游 {@code bf16_round.bits}：保留高 16 位，
     * 用「舍入位 + 粘滞位」做 RNE，避免简单截断带来的系统性偏差。</p>
     */
    public static int toBf16Bits(float value) {
        int bits = Float.floatToIntBits(value);
        if (Float.isNaN(value)) return bits >>> 16;
        int rounding = 0x7FFF + ((bits >>> 16) & 1);
        return ((bits + rounding) >>> 16) & 0xFFFF;
    }

    /** BF16 位模式 → float32。 */
    public static float fromBf16Bits(int bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << 16);
    }

    /**
     * BF16 位模式 → float32（上游 {@code asFloat} 的逆运算）。
     *
     * <p>上游 {@code asFloat(bits) = @bitCast(@as(u32, bits) << 16)} ——
     * 即把 u16 的 16 位直接当作 float32 的高 16 位（不做舍入）。</p>
     */
    public static float bf16BitsToFloatRaw(int bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << 16);
    }

    /**
     * 校验并准备量化（对齐上游 {@code prepare}）。
     *
     * @param weights BF16 位模式的权重（长度必须 = n*k）
     * @param n       输出行数
     * @param k       输入列数（必须是 64 的整数倍）
     * @throws IllegalArgumentException 形状不合法或存在非有限输入
     */
    public static Prepared prepare(int[] weights, int n, int k) {
        if (n <= 0 || k <= 0 || k % GROUP_SIZE != 0 || weights.length != n * k) {
            throw new IllegalArgumentException(
                    "affine4 形状非法: n=" + n + " k=" + k + "（k 必须是 " + GROUP_SIZE
                            + " 的整数倍），weights=" + weights.length + "，期望 " + (n * k));
        }
        int[] words = new int[weights.length / 8];
        int numGroups = weights.length / GROUP_SIZE;
        int[] scales = new int[numGroups];
        int[] biases = new int[numGroups];

        for (int group = 0; group < numGroups; group++) {
            int base = group * GROUP_SIZE;
            float lower = Float.POSITIVE_INFINITY;
            float upper = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < GROUP_SIZE; i++) {
                float v = bf16BitsToFloatRaw(weights[base + i]);
                if (!Float.isFinite(v)) {
                    throw new IllegalArgumentException("affine4 输入含非有限值（group=" + group + "）");
                }
                lower = Math.min(lower, v);
                upper = Math.max(upper, v);
            }

            // ★ 量化约定 ★
            //
            //   反量化:  value = bias - code * scale
            //            （scale 恒为负 → 等价于 bias + code * step）
            //
            //   bias = 组内最小值  → code 0 对应最小值，code 随数值单调递增。
            //   scale = -step       → 符号恒为负（上游存储约定）。
            float bias = lower;
            float step = (upper - lower) / LEVELS;
            if (step == 0f) {
                // 整组同值 → 用一个极小步长避免除零
                step = 1e-7f;
            }
            float scale = -step;

            if (!Float.isFinite(scale) || scale == 0f) {
                throw new IllegalArgumentException("affine4 量化区间非法（group=" + group + "）");
            }
            // ★ 必须用「存进 BF16 之后的」scale / bias 来算 code ★
            //   否则 code 是按未舍入的 scale/bias 算的，
            //   而反量化时用的是舍入后的值 —— 两者不一致，误差会放大到 0.2+。
            int scaleBits = toBf16Bits(scale);
            int biasBits = toBf16Bits(bias);
            scales[group] = scaleBits;
            biases[group] = biasBits;
            float rScale = fromBf16Bits(scaleBits);
            float rBias = fromBf16Bits(biasBits);

            int wordBase = group * WORDS_PER_GROUP;
            Arrays.fill(words, wordBase, wordBase + WORDS_PER_GROUP, 0);
            for (int i = 0; i < GROUP_SIZE; i++) {
                float v = bf16BitsToFloatRaw(weights[base + i]);
                // step = -rScale（rScale 恒为负）→ 直接用正值步长算 code
                int code = Math.round((v - rBias) / (-rScale));
                code = Math.min(LEVELS, Math.max(0, code));
                words[wordBase + i / 8] |= code << (4 * (i % 8));
            }
        }
        return new Prepared(n, k, words, scales, biases);
    }

    /**
     * 反量化（对齐上游 Metal kernel 的 {@code dequant} 语义）。
     *
     * <p>值 = {@code bias - code * scale}（{@code scale} 恒为负）。</p>
     *
     * <p><b>注意</b>：{@link Prepared#numGroups()} 是<b>所有行</b>的组数
     * （{@code n*k/64}），而本方法只反量化<b>一行</b> ——
     * 所以只遍历属于 {@code row} 的那 {@code k/64} 个组。</p>
     *
     * @param p    量化结果。
     * @param row  行号（{@code 0 <= row < n}）。
     * @return 长度 {@code k} 的反量化结果。
     */
    public static float[] dequantize(Prepared p, int row) {
        if (row < 0 || row >= p.n) {
            throw new IndexOutOfBoundsException("row=" + row + " 越界（n=" + p.n + "）");
        }
        int groupsPerRow = p.k / GROUP_SIZE;
        int groupStart = row * groupsPerRow;
        float[] out = new float[p.k];
        for (int g = 0; g < groupsPerRow; g++) {
            int gi = groupStart + g;
            float scale = fromBf16Bits(p.scales[gi]);
            float bias = fromBf16Bits(p.biases[gi]);
            int wordBase = gi * WORDS_PER_GROUP;
            for (int i = 0; i < GROUP_SIZE; i++) {
                int code = (p.words[wordBase + i / 8] >>> (4 * (i % 8))) & 0xF;
                // value = bias - code * scale（scale 恒为负 → 等价于 bias + code*step）
                out[g * GROUP_SIZE + i] = bias - code * scale;
            }
        }
        return out;
    }

    /**
     * 序列化为 little-endian 的二进制块（用于落盘 / 跨语言互通）。
     *
     * <p>布局：{@code [magic(4) | n(4) | k(4) | words(n*k/2 bytes) | scales(n*k/64*2) | biases(n*k/64*2)]}。</p>
     */
    public static byte[] serialize(Prepared p) {
        ByteBuffer buf = ByteBuffer.allocate(12 + p.packedBytes() + p.scales.length * 2 + p.biases.length * 2)
                .order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(0x41464634);      // "AFF4"
        buf.putInt(p.n);
        buf.putInt(p.k);
        for (int w : p.words) buf.putInt(w);
        for (int s : p.scales) buf.putShort((short) s);
        for (int b : p.biases) buf.putShort((short) b);
        return buf.array();
    }

    /** 反序列化（{@link #serialize} 的逆操作）。 */
    public static Prepared deserialize(byte[] data) {
        ByteBuffer buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        int magic = buf.getInt();
        if (magic != 0x41464634) {
            throw new IllegalArgumentException("affine4 数据魔数不匹配: 0x" + Integer.toHexString(magic));
        }
        int n = buf.getInt();
        int k = buf.getInt();
        int numGroups = n * k / GROUP_SIZE;
        int[] words = new int[n * k / 8];
        for (int i = 0; i < words.length; i++) words[i] = buf.getInt();
        int[] scales = new int[numGroups];
        for (int i = 0; i < numGroups; i++) scales[i] = buf.getShort() & 0xFFFF;
        int[] biases = new int[numGroups];
        for (int i = 0; i < numGroups; i++) biases[i] = buf.getShort() & 0xFFFF;
        return new Prepared(n, k, words, scales, biases);
    }
}
