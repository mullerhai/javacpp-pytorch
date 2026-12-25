/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.ScalarType;
import static org.bytedeco.pytorch.global.torch.arange;
import static org.bytedeco.pytorch.global.torch.cat;
import static org.bytedeco.pytorch.global.torch.exp;

/**
 * Rotary Position Embedding helpers (Llama / Qwen2 style).
 *
 * <p>Input layout: {@code [B, n_heads, T, head_dim]}.
 */
public final class ModelingRope {

    private ModelingRope() {}

    /**
     * Apply RoPE in-place style (returns new tensor) to q or k.
     *
     * @param x     [B, H, T, D] with D even
     * @param theta base frequency (e.g. 10000 or 1_000_000 for Qwen2)
     * @param posOffset starting position index (for KV-cache decode steps)
     */
    public static Tensor apply(Tensor x, double theta, long posOffset) {
        long T = x.size(2);
        long D = x.size(3);
        if (D % 2 != 0) return x;
        long half = D / 2;

        // The cos/sin tables must live on the same device as x — otherwise
        // MPS raises "Expected all tensors to be on the same device".
        Device dev = x.device();

        // ★★★ 关键优化：复用缓存的 cos/sin 表 ★★★
        //
        // 原实现每调用一次就重建整张表（arange + mul + div + exp + cos + sin
        // ≈ 15 个张量算子 + 6 次 MPS buffer 分配）。而解码时 forwardCached
        // 会调 28 层 × 2 次 = **56 次/token** —— 光重建 RoPE 表就是
        // 840 个多余算子 + 336 次 MPS buffer 分配 / token！
        //
        // 实测（OpProfile）：单次 RoPE 0.24 ms（含 ~0.16 ms 同步开销），
        // 纯计算 ~0.08 ms。56 次 ≈ 4.5 ms/token，占解码时间的 20%。
        //
        // 缓存后：每步只做 2 次 narrow（view，零拷贝）+ 4 次逐元素算子。
        org.bytedeco.pytorch.global.torch.ScalarType actDt = x.scalar_type().intern();
        boolean fp32 = (actDt == ScalarType.Float || actDt == ScalarType.Double);

        RopeTable tbl = ropeTable(dev, theta, half, fp32 ? ScalarType.Float : actDt);

        // 取 [posOffset, posOffset+T) 这几行 —— narrow 是 view，不拷贝
        Tensor cos = tbl.cos.narrow(0, posOffset, T).unsqueeze(0).unsqueeze(0); // [1,1,T,half]
        Tensor sin = tbl.sin.narrow(0, posOffset, T).unsqueeze(0).unsqueeze(0);

        Tensor x1 = x.slice(3, new LongOptional(0), new LongOptional(half), 1);
        Tensor x2 = x.slice(3, new LongOptional(half), new LongOptional(D), 1);
        Tensor r1 = x1.mul(cos).sub(x2.mul(sin));
        Tensor r2 = x1.mul(sin).add(x2.mul(cos));
        return cat(new TensorVector(r1, r2), 3);
    }

    /**
     * RoPE 表缓存的键。
     *
     * <p>必须区分设备 + dtype + theta：表是在设备上算的，
     * 跨设备使用会触发 MPS 的 "Expected all tensors to be on the same device"。</p>
     */
    private static final class RopeKey {
        final String devType;
        final double theta;
        final long half;
        final int dtypeId;
        final int hash;

        RopeKey(Device dev, double theta, long half, ScalarType dt) {
            this.devType = dev == null ? "cpu" : String.valueOf(dev.type());
            this.theta = theta;
            this.half = half;
            this.dtypeId = dt == null ? -1 : dt.intern().hashCode();
            this.hash = java.util.Objects.hash(devType, theta, half, dtypeId);
        }

        @Override public boolean equals(Object o) {
            if (!(o instanceof RopeKey)) return false;
            RopeKey k = (RopeKey) o;
            return devType.equals(k.devType) && Double.compare(theta, k.theta) == 0
                    && half == k.half && dtypeId == k.dtypeId;
        }

        @Override public int hashCode() { return hash; }
    }

    /** 缓存的 cos/sin 表（[len, half]）。 */
    private static final class RopeTable {
        final Tensor cos;
        final Tensor sin;
        final long length;

        RopeTable(Tensor cos, Tensor sin, long length) {
            this.cos = cos;
            this.sin = sin;
            this.length = length;
        }
    }

    /** 线程安全的 RoPE 表缓存。 */
    private static final java.util.concurrent.ConcurrentHashMap<RopeKey, RopeTable> ROPE_CACHE =
            new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * 对外暴露的 RoPE cos/sin 表（供融合实现复用，避免重复构建）。
     *
     * <p>表长 {@link #ROPE_TABLE_LEN}，覆盖 8192 token 的上下文。</p>
     */
    public static final class RopeTables {
        private final Tensor cos;
        private final Tensor sin;

        RopeTables(Tensor cos, Tensor sin) { this.cos = cos; this.sin = sin; }

        /** cos 表 [len, half]。 */
        public Tensor cos() { return cos; }

        /** sin 表 [len, half]。 */
        public Tensor sin() { return sin; }
    }

    /**
     * 取（或构建）RoPE cos/sin 表。
     *
     * <p>与内部 {@link #ropeTable} 同一个缓存，只是把 RopeTable 包成公开类型。</p>
     */
    public static RopeTables tablesFor(Device dev, double theta, long half, ScalarType dt) {
        RopeTable t = ropeTable(dev, theta, half, dt);
        return new RopeTables(t.cos, t.sin);
    }

    /** 默认表长度（覆盖常见的上下文长度）。 */
    private static final int ROPE_TABLE_LEN = 8192;

    /**
     * 取（或构建）RoPE 表。
     *
     * <p>表长 {@link #ROPE_TABLE_LEN}，足够 8192 token 的上下文。
     * 表在 <b>fp32</b> 下计算以保证精度，最后转成激活 dtype
     * （与原实现的行为完全一致，不引入精度回归）。</p>
     */
    private static RopeTable ropeTable(Device dev, double theta, long half, ScalarType dt) {
        RopeKey key = new RopeKey(dev, theta, half, dt);
        RopeTable cached = ROPE_CACHE.get(key);
        if (cached != null) return cached;

        int len = ROPE_TABLE_LEN;
        // 始终用 fp32 计算（精度），再转成目标 dtype
        TensorOptions calcOpts = new TensorOptions(ScalarType.Float)
                .device(new DeviceOptional(dev));

        Tensor pos = arange(new Scalar(0L), new Scalar(len), new Scalar(1L), calcOpts);
        Tensor idx = arange(new Scalar(0L), new Scalar(half), new Scalar(1L), calcOpts);
        // inv_freq = theta ^ -(2i/D)，D = 2*half
        Tensor freq = idx.mul(new Scalar(2.0)).div(new Scalar((double) (half * 2)));
        Tensor invFreq = exp(freq.neg().mul(new Scalar(Math.log(theta))));
        Tensor angles = pos.unsqueeze(1).mul(invFreq.unsqueeze(0)); // [len, half]
        Tensor cos = angles.cos().contiguous();
        Tensor sin = angles.sin().contiguous();

        if (dt != ScalarType.Float && dt != ScalarType.Double) {
            cos = cos.to(dt);
            sin = sin.to(dt);
        }

        RopeTable tbl = new RopeTable(cos, sin, len);
        RopeTable prev = ROPE_CACHE.putIfAbsent(key, tbl);
        return prev != null ? prev : tbl;
    }

    /**
     * Gather cos/sin tables for explicit per-token {@code position_ids}
     * ([B, T] Long), as used by packed training where positions reset at
     * every document boundary (HF {@code position_ids} / TRL packing).
     *
     * @return {@code {cos, sin}} each [B, 1, T, headDim/2] in dtype {@code dt}
     */
    public static Tensor[] cosSinForPositions(Tensor positionIds, double theta, long headDim,
                                              org.bytedeco.pytorch.global.torch.ScalarType dt) {
        long B = positionIds.size(0);
        long T = positionIds.size(1);
        long half = headDim / 2;
        RopeTable tbl = ropeTable(positionIds.device(), theta, half, dt);
        Tensor flat = positionIds.reshape(-1).to(org.bytedeco.pytorch.global.torch.ScalarType.Long);
        Tensor cos = tbl.cos.index_select(0, flat).view(B, T, half).unsqueeze(1);
        Tensor sin = tbl.sin.index_select(0, flat).view(B, T, half).unsqueeze(1);
        return new Tensor[]{cos, sin};
    }

    public static Tensor apply(Tensor x, double theta) {
        return apply(x, theta, 0L);
    }

    /**
     * <b>批量 RoPE</b> —— 每个 batch 行有独立的起始位置。
     *
     * <p>连续批处理下，批内各序列的历史长度不同，因此 RoPE 的位置偏移
     * 必须<b>逐行</b>给定（而不是一个标量）。这个方法就是为此而生。</p>
     *
     * @param x          [B, H, T, D]
     * @param theta      底数（如 10000 / 1000000）
     * @param rowOffsets 每个 batch 行的起始位置，长度必须为 B。
     *                   第 b 行的第 i 个 token 位置 = rowOffsets[b] + i。
     * @return [B, H, T, D]
     */
    public static Tensor applyBatched(Tensor x, double theta, long[] rowOffsets) {
        long B = x.size(0);
        long H = x.size(1);
        long T = x.size(2);
        long D = x.size(3);
        if (D % 2 != 0) return x;
        if (rowOffsets == null || rowOffsets.length != B) {
            throw new IllegalArgumentException("rowOffsets length must equal batch size");
        }
        long half = D / 2;

        // 行偏移 [B] → [B, 1]
        Device dev = x.device();
        Tensor rowOff = torch.tensor(rowOffsets).to(ScalarType.Float)
                .to(dev, ScalarType.Float).unsqueeze(1);
        // 位置 [B, T] = rowOff + [0..T)
        Tensor tIdx = arange(new Scalar(0L), new Scalar(T), new Scalar(1L),
                new TensorOptions(ScalarType.Float).device(new DeviceOptional(dev))).unsqueeze(0);
        Tensor pos = rowOff.add(tIdx); // [B, T]

        // inv_freq [half]
        Tensor idx = arange(new Scalar(0L), new Scalar(half), new Scalar(1L),
                new TensorOptions(ScalarType.Float).device(new DeviceOptional(dev)));
        Tensor freq = idx.mul(new Scalar(2.0)).div(new Scalar((double) D));
        Tensor invFreq = exp(freq.neg().mul(new Scalar(Math.log(theta))));

        // angles [B, T, half]
        Tensor angles = pos.unsqueeze(2).mul(invFreq.unsqueeze(0).unsqueeze(0));
        Tensor cos = angles.cos().unsqueeze(1); // [B, 1, T, half]
        Tensor sin = angles.sin().unsqueeze(1); // [B, 1, T, half]
        // Match the activation dtype (see apply(Tensor, double, long)).
        org.bytedeco.pytorch.global.torch.ScalarType actDt = x.scalar_type().intern();
        if (actDt != org.bytedeco.pytorch.global.torch.ScalarType.Float
                && actDt != org.bytedeco.pytorch.global.torch.ScalarType.Double) {
            cos = cos.to(actDt);
            sin = sin.to(actDt);
        }

        Tensor x1 = x.slice(3, new LongOptional(0), new LongOptional(half), 1);
        Tensor x2 = x.slice(3, new LongOptional(half), new LongOptional(D), 1);
        Tensor r1 = x1.mul(cos).sub(x2.mul(sin));
        Tensor r2 = x1.mul(sin).add(x2.mul(cos));
        return cat(new TensorVector(r1, r2), 3);
    }

    /**
     * Repeat KV heads for GQA: [B, kv_heads, T, D] → [B, q_heads, T, D]
     * when {@code n_q % n_kv == 0}.
     */
    public static Tensor repeatKv(Tensor x, int nRep) {
        if (nRep <= 1) return x;
        long B = x.size(0);
        long kv = x.size(1);
        long T = x.size(2);
        long D = x.size(3);
        // [B, kv, 1, T, D] → expand → [B, kv, nRep, T, D] → [B, kv*nRep, T, D]
        Tensor t = x.unsqueeze(2).expand(new long[]{B, kv, nRep, T, D}).contiguous();
        return t.reshape(B, kv * nRep, T, D);
    }

    // ========================================================================
    // Pre-computed cos/sin (used by mRoPE / vision RoPE)
    // ========================================================================

    /**
     * Apply RoPE using pre-computed {@code cos}/{@code sin} tables.
     *
     * <p>Mirrors HF {@code apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)}:
     * <pre>{@code
     * q_embed = q * cos + rotate_half(q) * sin
     * }</pre>
     *
     * <p>Unlike {@link #apply(Tensor, double)} this uses the <b>interleaved-half</b>
     * convention ({@code rotate_half}) rather than the split-half convention, and
     * the tables are supplied by the caller so that multimodal (3-D mRoPE) and
     * vision (2-D axial) position encodings can reuse the same attention code.
     *
     * @param q   [B, H, T, D]
     * @param k   [B, Hkv, T, D]
     * @param cos cos table, broadcastable to [B, H, T, D] — typically [B, 1, T, D]
     * @param sin sin table, broadcastable to [B, H, T, D] — typically [B, 1, T, D]
     * @return {@code {q_embed, k_embed}}
     */
    public static Tensor[] applyWithCosSin(Tensor q, Tensor k, Tensor cos, Tensor sin) {
        // cos/sin 表是用 fp32 算的，而 q/k 是模型的 dtype（本项目是 bfloat16）。
        // 直接 q.mul(cos) 会把 q 提升成 fp32，随后
        //   matmul(att(fp32), v(bf16))
        // 在 MPS 后端报 "Expected arguments of same type but got Float and BFloat16"。
        // 所以必须先把 cos/sin 降到 q 的 dtype（dtype 相同�� to() 直接返回自身）。
        Tensor cosq = cos.to(q.scalar_type());
        Tensor sinq = sin.to(q.scalar_type());
        Tensor qe = q.mul(cosq).add(rotateHalf(q).mul(sinq));
        Tensor ke = k.mul(cosq).add(rotateHalf(k).mul(sinq));
        return new Tensor[]{qe, ke};
    }

    /**
     * Apply <b>multimodal</b> (3-D) RoPE — HF {@code apply_multimodal_rotary_pos_emb}.
     *
     * <p>HF splits the head dimension into chunks of {@code 2 * mropeSection[i]}
     * and picks axis {@code chunkIndex % 3} for each chunk, so the six chunks
     * (two per axis) are interleaved as t, h, w, t, h, w.
     *
     * @param q           [B, H, T, D]
     * @param k           [B, Hkv, T, D]
     * @param cos         [3, B, T, D] cos table (before the mrope split)
     * @param sin         [3, B, T, D] sin table (before the mrope split)
     * @param mropeSection per-axis head-dim chunk sizes, e.g. {@code {16, 24, 24}}
     * @return {@code {q_embed, k_embed}}
     */
    public static Tensor[] applyMrope(Tensor q, Tensor k, Tensor cos, Tensor sin, int[] mropeSection) {
        if (mropeSection == null || mropeSection.length != 3) {
            throw new IllegalArgumentException("mropeSection must have 3 entries");
        }
        // HF doubles the section sizes because the cos/sin tables already contain
        // the duplicated (freq, freq) pair — each section covers 2 * section dims.
        int[] sec = new int[]{mropeSection[0] * 2, mropeSection[1] * 2, mropeSection[2] * 2};
        // 统一成 [3, B, T, D]：HF 风格的 [3, B, 1, T, D] 先把中间的广播维压掉。
        if (cos.dim() == 5) cos = cos.squeeze(2);
        if (sin.dim() == 5) sin = sin.squeeze(2);
        Tensor cosMerged = mergeMropeSections(cos, sec);      // [B, T, D]
        Tensor sinMerged = mergeMropeSections(sin, sec);      // [B, T, D]
        // unsqueeze(1) → [B, 1, T, D] so they broadcast against [B, H, T, D].
        return applyWithCosSin(q, k, cosMerged.unsqueeze(1), sinMerged.unsqueeze(1));
    }

    /**
     * Merge the three per-axis frequency tables into one, replicating HF's
     * {@code torch.cat([m[i % 3] for i, m in enumerate(freq.split(section, -1))], -1)}.
     *
     * <p>HF splits the <b>head dimension</b> of the {@code [3, B, T, D]} table into
     * chunks of sizes {@code sec} — that is <b>three</b> chunks of sizes
     * {@code 2*mropeSection[i]}, where chunk {@code i} is taken from
     * <b>axis {@code i % 3}</b>.  The result is a plain {@code [B, T, D]} table
     * whose head-dim slices come from different axes.
     *
     * @param freq [3, B, T, D] where D == sum(sec)
     * @param sec  per-chunk head-dim sizes (already doubled)
     * @return [B, T, D]
     */
    private static Tensor mergeMropeSections(Tensor freq, int[] sec) {
        long B = freq.size(1);
        long T = freq.size(2);
        long total = freq.size(3);
        long offset = 0;
        Tensor[] parts = new Tensor[3];
        for (int i = 0; i < 3; i++) {
            long chunk = sec[i];
            if (offset + chunk > total) {
                throw new IllegalArgumentException("mrope section sizes " + java.util.Arrays.toString(sec)
                        + " exceed the head dimension " + total);
            }
            // Split the head dim, then take axis i of that chunk.
            Tensor piece = freq.narrow(3, offset, chunk);   // [3, B, T, chunk]
            parts[i] = piece.select(0, i);                  // [B, T, chunk]
            offset += chunk;
        }
        return cat(new TensorVector(parts), 2);             // [B, T, D]
    }

    /**
     * HF {@code rotate_half}: {@code x1 = x[..., :D/2]}, {@code x2 = x[..., D/2:]},
     * result {@code cat(-x2, x1)}.
     */
    public static Tensor rotateHalf(Tensor x) {
        long D = x.size(x.dim() - 1);
        long half = D / 2;
        Tensor x1 = x.slice(x.dim() - 1, new LongOptional(0), new LongOptional(half), 1);
        Tensor x2 = x.slice(x.dim() - 1, new LongOptional(half), new LongOptional(D), 1);
        return cat(new TensorVector(x2.neg(), x1), x.dim() - 1);
    }

    /**
     * Build the mRoPE {@code cos}/{@code sin} tables for the given 3-D position ids.
     *
     * <p>Mirrors HF {@code Qwen2_5_VLRotaryEmbedding.forward}: the frequency table
     * is shared across the three axes; each axis uses its own position index.
     *
     * @param positionIds [3, B, T] — axis 0 = temporal, 1 = height, 2 = width
     * @param theta       rope base
     * @param headDim     head dimension (even); the table is built for {@code headDim/2}
     *                    frequencies and duplicated to {@code headDim}
     * @return {@code {cos, sin}} each of shape [3, B, T, headDim]
     */
    public static Tensor[] mropeCosSin(Tensor positionIds, double theta, long headDim) {
        long half = headDim / 2;
        // The frequency table must live on the same device as positionIds.
        Device dev = positionIds.device();
        Tensor idx = arange(new Scalar(0L), new Scalar(half), new Scalar(1L),
                new TensorOptions(ScalarType.Float).device(new DeviceOptional(dev)));
        Tensor freq = idx.mul(new Scalar(2.0)).div(new Scalar((double) headDim));
        Tensor invFreq = exp(freq.neg().mul(new Scalar(Math.log(theta))));   // [half]

        long B = positionIds.size(1);
        long T = positionIds.size(2);
        // angles [3, B, T, half]
        Tensor pos = positionIds.to(ScalarType.Float).unsqueeze(3);        // [3, B, T, 1]
        Tensor angles = pos.mul(invFreq.reshape(1, 1, 1, half));           // [3, B, T, half]
        Tensor emb = cat(new TensorVector(angles, angles), 3);             // [3, B, T, headDim]
        return new Tensor[]{emb.cos(), emb.sin()};
    }
}
