/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.export;
import org.bytedeco.pytorch.data.transforms.*;

import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGUFWriter;
import org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * <b>Inkling2 / Inkling2Loop → GGUF 流式导出器。</b>
 *
 * <p>严格对齐 llama.cpp 的 {@code conversion/inkling2.py}
 * （commit {@code 5c008e0}，Inkling 2 支持）。</p>
 *
 * <h2>★ 量化专家权重的两条路径 ★</h2>
 * <p>源 checkpoint 的专家权重有两种布局，由 {@code hf_quant_config.json}
 * 的 {@code weight_transform} 决定：</p>
 * <ul>
 *   <li><b>NVFP4</b>（{@code nvfp4_nearest}，本模型的 layers 0–19）：
 *       <pre>
 *       w13_weight   U8        [E, 2*inter, hidden/2]   2 个 E2M1 / 字节
 *       w13_weight_scale F8_E4M3 [E, 2*inter, hidden/16]
 *       w13_weight_amax  F32   [E]
 *       w13_weight_outer_scale_denominator F32 [1]
 *       </pre>
 *       真值 = {@code E2M1 * E4M3_scale * (amax / denominator)}。</li>
 *   <li><b>MXFP8</b>（{@code mxfp8_nearest}，本模型的 layers 20–23）：
 *       <pre>
 *       w13_weight   F8_E4M3  [E, 2*inter, hidden]
 *       w13_weight_scale U8    [E, 2*inter, hidden/32]   UE8M0 指数字节
 *       </pre>
 *       真值 = {@code E4M3 * 2^(scale_byte - 127)}。</li>
 * </ul>
 *
 * <h3>NVFP4：为什么必须「无损重打包」而不是「重量化」</h3>
 * <p>GGML 的 {@code block_nvfp4} 是 36 字节：4 字节 UE4M3 scale
 * （每 16 元素一个）+ 32 字节打包的 E2M1 量化值。<b>它没有放外层缩放的位置。</b></p>
 * <p>外层缩放 {@code amax/denominator} 实测约 {@code 4.5e-5}，而 UE4M3
 * 的最小正规数是 {@code 2^-6 ≈ 0.0156} —— 若把外层缩放折进 block scale，
 * <b>整个专家的权重会下溢成 0</b>。</p>
 * <p>llama.cpp 的做法是：把外层缩放从量化值里<b>剥离</b>，只重排字节布局
 * （无损），然后<b>单独写一个 per-expert 的 {@code .scale} 张量</b>
 * （F32，形状 {@code [E]}），由 {@code ggml_mul_mat_id_ext} 在运行时乘上去。
 * 本类完全照此实现。</p>
 *
 * <h3>无损重打包的字节布局</h3>
 * <p>源的 16 元素组：1 个 E4M3 scale + 32 字节 E2M1（低 nibble 在前）。
 * GGML 的 64 元素 block：4 个 UE4M3 scale + 32 字节 E2M1，其中
 * <b>每 16 元素的 8 个量化值被压缩成 8 字节</b>（前 8 个在低 nibble，
 * 后 8 个在高 nibble）。所以：</p>
 * <pre>
 * 源 16 元素: [s0 s1 s2 s3 s4 s5 s6 s7] [s8..s15]   （16 个 nibble = 8 字节）
 * GGML block: d[0..3] = 4 个 UE4M3, qs[0..31] = 32 字节
 *   其中 qs 的 8 字节对应一个 16 元素组: 低 nibble = s0..s7, 高 nibble = s8..s15
 * </pre>
 *
 * <h2>★ 流式 ★</h2>
 * <p>19.6GB 的模型不能整块读进内存：</p>
 * <ul>
 *   <li><b>普通权重</b>（BF16 / F32）：从源分片<b>逐 8MB 块</b>拷到输出通道。</li>
 *   <li><b>量化专家权重</b>：按<b>专家</b>处理（每个专家 w13 是
 *       2304×1152/2 = 1.3MB），读进来重排后写出，堆峰值 ~3MB。</li>
 * </ul>
 */
public final class Inkling2GgufExporter {

    /** 源模型的 hparam（从 config.json 读）。 */
    public static final class HParams {
        public int vocabSize = 201024;
        public int unpaddedVocabSize = 200058;
        public int hiddenSize = 2304;
        public int numHiddenLayers = 24;
        public int numAttentionHeads = 24;
        public int numKeyValueHeads = 8;
        public int headDim = 128;
        public int swaHeadDim = 128;
        public int swaNumAttentionHeads = 24;
        public int swaNumKeyValueHeads = 8;
        public int nRoutedExperts = 128;
        public int numExpertsPerTok = 8;
        public int intermediateSize = 1152;
        public int dRel = 16;
        public int relExtent = 1024;
        public int slidingWindowSize = 1024;
        public int sconvKernelSize = 4;
        public int nLayersPerAttnResBlock = 6;
        public float routeScale = 8.0f;
        public float mlpGateSoftcap = 4.0f;
        public float mlpUpSoftcap = 25.0f;
        public float finalLogitSoftcapping = 30.0f;
        public float qkL2ClipThreshold = 22.627416997969522f;
        public float relL2ClipThreshold = 8.0f;
        public int logScalingNFloor = 8192;
        public float logScalingAlpha = 0.1f;
        public float rmsNormEps = 1e-6f;
        public int eosTokenId = 200006;
        public int contextLength = 1048576;
        /** 哪些层是滑动窗口层（local_layer_ids）。 */
        public boolean[] isSwa = new boolean[0];
        /** Inkling2Loop：core 层区间 / 循环次数 / 门控秩。 */
        public boolean isLoop = false;
        public int loopCoreStart = 0;
        public int loopCoreEnd = 0;
        public int loopNumPasses = 0;
        public int loopGateRank = 0;
        public boolean loopIsVarloop = false;
    }

    /** 导出结果。 */
    public static final class Result {
        public File gguf;
        public int tensorCount;
        public long bytes;
        public int nvfp4Experts;
        public int mxfp8Experts;
        public final List<String> warnings = new ArrayList<>();
    }

    /** 一次导出的上下文（避免闭包里传一堆参数）。 */
    private final class Ctx {
        ChunkedSafeTensors src;
        HParams hp;
        Result res;
    }

    /** tokenizer 所在目录（HF 模型目录）。 */
    private Path tokenizerDir;

    /** 设置 tokenizer 目录（默认与模型同目录）。 */
    public void setTokenizerDir(Path dir) {
        this.tokenizerDir = dir;
    }

    /**
     * 导出 Inkling2 模型到 GGUF。
     *
     * @param src  源权重（分片 safetensors）
     * @param out  输出文件
     * @param hp   hparam
     * @return 导出结果
     */
    public Result export(ChunkedSafeTensors src, File out, HParams hp) throws IOException {
        Result res = new Result();
        GGUFWriter w = new GGUFWriter(out);
        Ctx ctx = new Ctx();
        ctx.src = src;
        ctx.hp = hp;
        ctx.res = res;

        String arch = hp.isLoop ? "inkling2_loop" : "inkling2";

        // ---- 元数据（对齐 conversion/inkling2.py 的 set_gguf_parameters）----
        w.addMetadata("general.architecture", arch);
        w.addMetadata("general.name", "Inkling-2-Mini");
        w.addU32(arch + ".block_count", hp.numHiddenLayers);
        w.addU32(arch + ".context_length", hp.contextLength);
        w.addU32(arch + ".embedding_length", hp.hiddenSize);
        w.addU32(arch + ".feed_forward_length", hp.intermediateSize);
        w.addU32(arch + ".expert_feed_forward_length", hp.intermediateSize);
        w.addU32(arch + ".attention.head_count", hp.numAttentionHeads);
        w.addU32(arch + ".attention.head_count_kv", hp.numKeyValueHeads);
        w.addU32(arch + ".attention.key_length", hp.headDim);
        w.addU32(arch + ".attention.value_length", hp.headDim);
        w.addU32(arch + ".attention.key_length_swa", hp.swaHeadDim);
        w.addU32(arch + ".attention.value_length_swa", hp.swaHeadDim);
        w.addU32(arch + ".attention.head_count_swa", hp.swaNumAttentionHeads);
        w.addU32(arch + ".attention.head_count_kv_swa", hp.swaNumKeyValueHeads);
        w.addU32(arch + ".rope.dimension_count", 0);
        w.addU32(arch + ".attention.relative.length", hp.dRel);
        w.addU32(arch + ".attention.relative.extent", hp.relExtent);
        w.addF32(arch + ".attention.qk_clip", hp.qkL2ClipThreshold);
        w.addF32(arch + ".attention.relative_clip", hp.relL2ClipThreshold);
        w.addU32(arch + ".attention.log_scale_floor", hp.logScalingNFloor);
        w.addF32(arch + ".attention.log_scale_alpha", hp.logScalingAlpha);
        w.addU32(arch + ".shortconv.l_cache", hp.sconvKernelSize);
        w.addU32(arch + ".attn_res.block_size", hp.nLayersPerAttnResBlock);
        w.addF32(arch + ".expert_weights_scale", hp.routeScale);
        w.addF32(arch + ".activation.situ_beta", hp.mlpGateSoftcap);
        w.addF32(arch + ".activation.situ_linear_beta", hp.mlpUpSoftcap);
        w.addF32(arch + ".final_logit_softcapping", hp.finalLogitSoftcapping);
        w.addU32(arch + ".attention.sliding_window", hp.slidingWindowSize);
        w.addU32Array(arch + ".attention.sliding_window_pattern", swaPattern(hp));
        w.addU32(arch + ".vocab_size", hp.vocabSize);
        w.addU32(arch + ".vocab_size_unpadded", hp.unpaddedVocabSize);
        w.addF32(arch + ".attention.layer_norm_rms_epsilon", hp.rmsNormEps);
        if (hp.isLoop) {
            w.addU32(arch + ".loop.start", hp.loopCoreStart);
            w.addU32(arch + ".loop.end", hp.loopCoreEnd);
            w.addU32(arch + ".loop.count", hp.loopNumPasses);
            w.addU32(arch + ".loop.gate_rank", hp.loopGateRank);
            w.addMetadata(arch + ".loop.varying", hp.loopIsVarloop);
        }

        // ---- 普通权重：流式拷贝 ----
        int n = 0;
        for (String name : src.tensorNames()) {
            if (isQuantExpertTensor(name)) continue;      // 专家权重单独处理
            if (isExpertCompanion(name)) continue;         // 伴随张量单独处理
            String target = mapName(name);
            if (target == null) {
                res.warnings.add("跳过: " + name);
                continue;
            }
            ChunkedSafeTensors.TensorInfo info = src.header().get(name);
            int ggml = ggmlTypeFor(info.dtype);
            if (ggml < 0) {
                res.warnings.add("跳过（不支持的 dtype）: " + name);
                continue;
            }
            final String nm = name;
            w.addStreamingTensor(target, transformShape(name, info.shape), ggml, info.nbytes(),
                    (ch, len) -> copyRawTransformed(src, nm, ch, len, info.shape));
            n++;
        }
        // ---- 量化专家权重 ----
        n += exportQuantExperts(ctx, w);

        // ---- 循环（Inkling2Loop）的跨轮消息查询 ----
        n += exportLoopQueries(ctx, w);

        // ---- tokenizer（llama.cpp 必须有它才能加载）----
        writeTokenizer(w, tokenizerDir);

        // ---- 进度回调：长时间导出必须可见，否则无法区分「在跑」和「死了」----
        w.setProgressListener((name, idx, total, done, totalBytes) -> {
            // 每 1% 或每 4 个张量打一次，避免日志刷屏
            int pct = totalBytes > 0 ? (int) (done * 100 / totalBytes) : 0;
            int lastPct = (int) (done == 0 ? 0 : (done - 1) * 100 / Math.max(1, totalBytes));
            if (pct != lastPct || idx == total - 1) {
                System.out.printf("  [gguf] %3d%%  %d/%d  %-52s %s / %s%n",
                        pct, idx + 1, total, name,
                        fmtBytes(done), fmtBytes(totalBytes));
                System.out.flush();
            }
        });

        w.write();
        res.gguf = out;
        res.tensorCount = n;
        res.bytes = out.length();
        return res;
    }

    /** 把字节数格式化成人类可读。 */
    private static String fmtBytes(long b) {
        if (b >= 1_000_000_000L) return String.format("%.2f GB", b / 1e9);
        if (b >= 1_000_000L) return String.format("%.1f MB", b / 1e6);
        return b + " B";
    }

    // ==================================================================
    // 量化专家权重
    // ==================================================================

    /** 是否是量化专家权重（含伴随张量）。 */
    private static boolean isQuantExpertTensor(String name) {
        return name.contains(".mlp.experts.w13_weight")
                || name.contains(".mlp.experts.w2_weight");
    }

    /** 是否是 NVFP4 的伴随张量。 */
    private static boolean isExpertCompanion(String name) {
        return name.endsWith("_weight_scale") || name.endsWith("_weight_amax")
                || name.endsWith("_weight_outer_scale_denominator");
    }

    private int exportQuantExperts(Ctx ctx, GGUFWriter w) throws IOException {
        ChunkedSafeTensors src = ctx.src;
        HParams hp = ctx.hp;
        Result res = ctx.res;
        int count = 0;
        int experts = hp.nRoutedExperts;

        for (int layer = 0; layer < hp.numHiddenLayers; layer++) {
            for (String which : new String[]{"w13", "w2"}) {
                String base = "model.llm.layers." + layer + ".mlp.experts." + which + "_weight";
                if (!src.contains(base)) continue;
                ChunkedSafeTensors.TensorInfo info = src.header().get(base);

                // 逻辑形状：w13 = [2*inter, hidden]，w2 = [hidden, inter]
                int rows = which.equals("w13") ? 2 * hp.intermediateSize : hp.hiddenSize;
                int cols = which.equals("w13") ? hp.hiddenSize : hp.intermediateSize;

                boolean nvfp4 = "U8".equals(info.dtype);
                String target = "blk." + layer
                        + (which.equals("w13") ? ".ffn_gate_up_exps" : ".ffn_down_exps")
                        + ".weight";

                if (nvfp4) {
                    exportNvfp4Expert(ctx, w, layer, which, base, rows, cols, experts);
                    res.nvfp4Experts++;
                } else {
                    exportMxfp8Expert(ctx, w, layer, which, base, rows, cols, experts);
                    res.mxfp8Experts++;
                }
                count++;
            }
        }
        return count;
    }

    /**
     * NVFP4 专家：<b>无损重打包</b> + 单独的 per-expert {@code .scale} 张量。
     *
     * <p>源（modelopt）布局，每 16 元素一组：
     * {@code 1 个 E4M3 scale + 32 字节 E2M1（低 nibble 在前）}。
     * GGML 的 {@code block_nvfp4}（64 元素 = 4 组）：4 个 UE4M3 scale +
     * 32 字节 E2M1，每 16 元素组的 8 字节中低 nibble 是前 8 个值、
     * 高 nibble 是后 8 个值。</p>
     *
     * <p>注意源 scale 是<b>有符号</b> E4M3（bit7 = 符号），GGML 用
     * <b>无符号</b> UE4M3。源值非负，所以直接把 bit7 抹掉即可。</p>
     *
     * <p>外层缩放 {@code amax/denominator} <b>不</b>折进 block scale，
     * 而是写成独立的 F32 张量 {@code <target>.scale}，形状 {@code [E]}。</p>
     */
    private void exportNvfp4Expert(Ctx ctx, GGUFWriter w, int layer, String which,
                                   String base, int rows, int cols, int experts)
            throws IOException {
        ChunkedSafeTensors src = ctx.src;
        HParams hp = ctx.hp;

        String scaleName = base + "_scale";
        String amaxName = base + "_amax";
        String denName = base + "_outer_scale_denominator";

        float[] amax = readF32(src, amaxName, experts);
        float denominator = readF32(src, denName, 1)[0];
        if (!(denominator > 0) || !Float.isFinite(denominator)) {
            throw new IOException(denName + " 非法: " + denominator);
        }
        float[] outer = new float[experts];
        for (int e = 0; e < experts; e++) {
            outer[e] = amax[e] / denominator;
        }

        String target = "blk." + layer
                + (which.equals("w13") ? ".ffn_gate_up_exps" : ".ffn_down_exps") + ".weight";

        // 每个专家的源字节数
        //   packed: rows * (cols/2)
        //   scale : rows * (cols/16)
        int packedRowBytes = cols / 2;
        int scaleRowBytes = cols / 16;
        int expertPackedBytes = rows * packedRowBytes;
        int expertScaleBytes = rows * scaleRowBytes;

        // GGML 输出：每行 cols 个元素 → cols/64 个 block，每 block 36 字节
        long ggmlRowBytes = (cols / 64L) * 36L;
        long totalBytes = ggmlRowBytes * rows * experts;

        // w13 的行是交错的：偶数行 = gate，奇数行 = up；
        // GGUF 要「先全部 gate，再全部 up」。所以逻辑行 r 对应：
        //   r < rows/2 → 源行 2r（gate）
        //   r >= rows/2 → 源行 2(r - rows/2) + 1（up）
        final boolean interleave = which.equals("w13");
        final int halfRows = rows / 2;

        final String bn = base;
        final String sn = scaleName;

        w.addStreamingTensor(target, new long[]{experts, rows, cols},
                GGUFConstants.GGML_TYPE_NVFP4, totalBytes,
                (ch, len) -> writeNvfp4Experts(src, ch, bn, sn, experts, rows, cols,
                        packedRowBytes, scaleRowBytes, expertPackedBytes, expertScaleBytes,
                        interleave, halfRows));

        // ---- per-expert 的外层缩放张量 ----
        w.addRawTensor(stripWeight(target) + ".scale", f32Bytes(outer),
                new long[]{experts}, GGUFConstants.GGML_TYPE_F32);
    }

    /**
     * 把一个 NVFP4 专家的字节流写进 GGUF 通道。
     *
     * <p>峰值内存 = 1 个专家（w13: 1.3MB packed + 0.4MB scale）。</p>
     */
    private void writeNvfp4Experts(ChunkedSafeTensors src, FileChannel ch, String base,
                                   String scaleName, int experts, int rows, int cols,
                                   int packedRowBytes, int scaleRowBytes,
                                   int expertPackedBytes, int expertScaleBytes,
                                   boolean interleave, int halfRows) throws IOException {
        byte[] srcPacked = new byte[expertPackedBytes];
        byte[] srcScale = new byte[expertScaleBytes];
        // 一个专家的 GGML 输出（按行分块写出，避免整个专家的输出缓冲）
        int blocksPerRow = cols / 64;
        byte[] rowOut = new byte[blocksPerRow * 36];

        for (int e = 0; e < experts; e++) {
            byte[] tmp = src.readRawBytes(base, (long) e * expertPackedBytes, expertPackedBytes);
            System.arraycopy(tmp, 0, srcPacked, 0, expertPackedBytes);
            tmp = src.readRawBytes(scaleName, (long) e * expertScaleBytes, expertScaleBytes);
            System.arraycopy(tmp, 0, srcScale, 0, expertScaleBytes);

            // 逻辑行 0..rows-1
            for (int lr = 0; lr < rows; lr++) {
                // 逻辑行 → 源行
                //
                // upstream 的 gate_then_up = reshape(n_row//2, 2, n_col).transpose(1, 2)
                // 展开成行索引：源行 2k → 逻辑行 k（gate 半区）
                //                   源行 2k+1 → 逻辑行 n_row/2 + k（up 半区）
                // 即逻辑行 r（gate 半区）来自源行 2r，
                //    逻辑行 n_row/2 + r（up 半区）来自源行 2r+1。
                int sr = interleave
                        ? (lr < halfRows ? lr * 2 : (lr - halfRows) * 2 + 1)
                        : lr;
                repackNvfp4Row(srcPacked, sr * packedRowBytes, srcScale, sr * scaleRowBytes,
                        cols, rowOut);
                ch.write(ByteBuffer.wrap(rowOut));
            }
        }
    }

    /**
     * 重排一个源行 → 一个 GGML 行（{@code cols/64} 个 block）。
     *
     * <p>源：每 16 元素 1 个 E4M3 scale + 32 字节 E2M1（低 nibble 在前）。
     * GGML：每 64 元素 4 个 UE4M3 scale + 32 字节 E2M1，
     * 其中 16 元素组被压成 8 字节（低 nibble = 前 8 个值，高 nibble = 后 8 个）。</p>
     */
    private static void repackNvfp4Row(byte[] packed, int packedBase, byte[] scale,
                                       int scaleBase, int cols, byte[] out) {
        int blocksPerRow = cols / 64;
        for (int b = 0; b < blocksPerRow; b++) {
            int outBase = b * 36;
            // 4 个 16 元素组
            for (int s = 0; s < 4; s++) {
                int group = b * 4 + s;
                int srcScaleByte = scale[scaleBase + group] & 0xFF;
                // 源是有符号 E4M3，GGML 用无符号 UE4M3：抹掉符号位
                out[outBase + s] = (byte) (srcScaleByte & 0x7F);

                // 该组的 16 个 E2M1 值 → 8 字节
                //   源：字节 k 的低 nibble = 值 2k，高 nibble = 值 2k+1
                //        （16 个值占 8 字节）
                //   GGML：字节 k 的低 nibble = 值 k，高 nibble = 值 k+8
                //
                // 推导（与 upstream 的 nibbles/qs 一致）：
                //   值 k      (k=0..7) ← 源字节 k/2，k 偶取低 nibble、奇取高 nibble
                //   值 k+8    (k=0..7) ← 源字节 4+k/2，k 偶取低 nibble、奇取高 nibble
                int srcByteBase = packedBase + group * 8;
                int dstByteBase = outBase + 4 + s * 8;
                for (int k = 0; k < 8; k++) {
                    int b1 = packed[srcByteBase + k / 2] & 0xFF;
                    int lo = (k % 2 == 0) ? (b1 & 0x0F) : ((b1 >> 4) & 0x0F);
                    int b2 = packed[srcByteBase + 4 + k / 2] & 0xFF;
                    int hi = (k % 2 == 0) ? (b2 & 0x0F) : ((b2 >> 4) & 0x0F);
                    out[dstByteBase + k] = (byte) ((lo & 0x0F) | ((hi & 0x0F) << 4));
                }
            }
        }
    }

    /**
     * MXFP8 专家：F8_E4M3 值 + UE8M0 指数 scale → BF16（保持精度且省空间）。
     *
     * <p>GGML 没有 MXFP8 block 类型，llama.cpp 的转换器在
     * {@code --outtype} 不是 F32 时会把它重量化成 BF16/F16。
     * 这里固定转 BF16：BF16 有 8 位尾数，与 E4M3 的 3 位尾数相比是<b>无损</b>的
     * （前提是指数不溢出），而 F32 会让产物从 23GB 涨到 31GB。</p>
     */
    private void exportMxfp8Expert(Ctx ctx, GGUFWriter w, int layer, String which,
                                   String base, int rows, int cols, int experts)
            throws IOException {
        ChunkedSafeTensors src = ctx.src;
        String scaleName = base + "_scale";

        String target = "blk." + layer
                + (which.equals("w13") ? ".ffn_gate_up_exps" : ".ffn_down_exps") + ".weight";

        int valueRowBytes = cols;              // 每行 cols 个 E4M3 字节
        int scaleRowBytes = cols / 32;         // 每 32 个元素 1 个 UE8M0 字节
        int expertValueBytes = rows * valueRowBytes;
        int expertScaleBytes = rows * scaleRowBytes;

        final boolean interleave = which.equals("w13");
        final int halfRows = rows / 2;

        final String bn = base;
        final String sn = scaleName;

        // BF16 输出：每行 cols * 2 字节
        w.addStreamingTensor(target, new long[]{experts, rows, cols},
                GGUFConstants.GGML_TYPE_BF16, (long) rows * cols * experts * 2,
                (ch, len) -> writeMxfp8Experts(src, ch, bn, sn, experts, rows, cols,
                        valueRowBytes, scaleRowBytes, expertValueBytes, expertScaleBytes,
                        interleave, halfRows));
    }

    private void writeMxfp8Experts(ChunkedSafeTensors src, FileChannel ch, String base,
                                   String scaleName, int experts, int rows, int cols,
                                   int valueRowBytes, int scaleRowBytes,
                                   int expertValueBytes, int expertScaleBytes,
                                   boolean interleave, int halfRows) throws IOException {
        byte[] values = new byte[expertValueBytes];
        byte[] scales = new byte[expertScaleBytes];
        // 一行的 BF16 输出
        byte[] rowOut = new byte[cols * 2];

        for (int e = 0; e < experts; e++) {
            byte[] tmp = src.readRawBytes(base, (long) e * expertValueBytes, expertValueBytes);
            System.arraycopy(tmp, 0, values, 0, expertValueBytes);
            tmp = src.readRawBytes(scaleName, (long) e * expertScaleBytes, expertScaleBytes);
            System.arraycopy(tmp, 0, scales, 0, expertScaleBytes);

            for (int lr = 0; lr < rows; lr++) {
                int sr = interleave
                        ? (lr < halfRows ? lr * 2 : (lr - halfRows) * 2 + 1)
                        : lr;
                int vb = sr * valueRowBytes;
                int sb = sr * scaleRowBytes;
                for (int c = 0; c < cols; c++) {
                    float v = E4M3[values[vb + c] & 0xFF];
                    // UE8M0：2^(byte - 127)
                    int expByte = scales[sb + c / 32] & 0xFF;
                    float sc = (float) Math.pow(2.0, expByte - 127);
                    // BF16：F32 的高 16 位
                    int bits = Float.floatToIntBits(v * sc);
                    rowOut[c * 2] = (byte) ((bits >>> 16) & 0xFF);
                    rowOut[c * 2 + 1] = (byte) ((bits >>> 24) & 0xFF);
                }
                ch.write(ByteBuffer.wrap(rowOut));
            }
        }
    }

    // ==================================================================
    // Inkling2Loop 的跨轮消息查询
    // ==================================================================

    /**
     * 导出 Inkling2Loop 的 {@code loop_msg_query}。
     *
     * <p>源张量：{@code model.llm.middle_cycle_cross_pass_queries}（q）
     * 与 {@code model.llm.middle_cycle_cross_pass_kv_queries}（kv），
     * 形状 {@code [2*(core_end-core_start), hidden]}。
     * GGUF 要的是 {@code blk.{core_start+i}.loop_msg_query.weight}，
     * 每层把 q[2i], kv[2i], kv[2i+1], q[2i+1] 叠成 4×hidden。</p>
     */
    private int exportLoopQueries(Ctx ctx, GGUFWriter w) throws IOException {
        Ctx c = ctx;
        if (!c.hp.isLoop) return 0;
        ChunkedSafeTensors src = c.src;
        String qName = "model.llm.middle_cycle_cross_pass_queries";
        String kvName = "model.llm.middle_cycle_cross_pass_kv_queries";
        if (!src.contains(qName) || !src.contains(kvName)) return 0;

        int hidden = c.hp.hiddenSize;
        int nCore = c.hp.loopCoreEnd - c.hp.loopCoreStart;
        ChunkedSafeTensors.TensorInfo qi = src.header().get(qName);
        if (qi.shape.length != 2 || qi.shape[0] != 2L * nCore || qi.shape[1] != hidden) {
            throw new IOException("跨轮查询形状不匹配: " + Arrays(qi.shape));
        }

        int n = (int) qi.shape[0];
        float[] q = readF32(src, qName, n * hidden);
        float[] kv = readF32(src, kvName, n * hidden);

        for (int i = 0; i < nCore; i++) {
            float[] out = new float[4 * hidden];
            System.arraycopy(q, 2 * i * hidden, out, 0, hidden);
            System.arraycopy(kv, 2 * i * hidden, out, hidden, hidden);
            System.arraycopy(kv, (2 * i + 1) * hidden, out, 2 * hidden, hidden);
            System.arraycopy(q, (2 * i + 1) * hidden, out, 3 * hidden, hidden);
            String name = "blk." + (c.hp.loopCoreStart + i) + ".loop_msg_query.weight";
            w.addRawTensor(name, f32Bytes(out), new long[]{4, hidden},
                    GGUFConstants.GGML_TYPE_F32);
        }
        return nCore;
    }

    // ==================================================================
    // 名字映射
    // ==================================================================

    private static final Pattern LAYER =
            Pattern.compile("^model\\.llm\\.layers\\.(\\d+)\\.(.+)$");

    /**
     * 把源张量名映射成 GGUF 名（{@code blk.N.xxx}）。
     *
     * <p>对齐 llama.cpp 的 {@code conversion/inkling2.py} 的
     * {@code filter_tensors} / {@code modify_tensors}。</p>
     *
     * @return GGUF 名；返回 null 表示<b>不导出</b>
     */
    public static String mapName(String name) {
        // ---- 跳过视觉塔 / MTP / markov head ----
        if (name.startsWith("model.visual.") || name.startsWith("model.vision_tower.")
                || name.startsWith("mtp.") || name.contains("markov_head")
                || name.contains("nextn_predict")) {
            return null;
        }
        // ---- 跳过量化专家权重（单独处理）----
        if (isQuantExpertTensor(name) || isExpertCompanion(name)) {
            return null;
        }

        // ---- 全局张量 ----
        switch (name) {
            case "model.llm.embed.weight": return "token_embd.weight";
            case "model.llm.embed_norm.weight": return "token_embd_norm.weight";
            case "model.llm.unembed.weight": return "output.weight";
            case "model.llm.norm.weight": return "output_norm.weight";
            case "model.llm.attn_res.output_query": return "output_res_query.weight";
            default: break;
        }
        // attn_res.attn_queries.{i} → blk.(i+1).attn_res_query
        Matcher aq = Pattern.compile(
                "^model\\.llm\\.attn_res\\.attn_queries\\.(\\d+)$").matcher(name);
        if (aq.matches()) {
            return "blk." + (Integer.parseInt(aq.group(1)) + 1) + ".attn_res_query.weight";
        }
        // attn_res.mlp_queries.{i} → blk.i.ffn_res_query
        Matcher mq = Pattern.compile(
                "^model\\.llm\\.attn_res\\.mlp_queries\\.(\\d+)$").matcher(name);
        if (mq.matches()) {
            return "blk." + mq.group(1) + ".ffn_res_query.weight";
        }

        // ---- 每层张量 ----
        Matcher m = LAYER.matcher(name);
        if (!m.matches()) return null;
        int bid = Integer.parseInt(m.group(1));
        String rest = m.group(2);
        String blk = "blk." + bid + ".";

        switch (rest) {
            case "attn_norm.weight": return blk + "attn_norm.weight";
            case "mlp_norm.weight": return blk + "ffn_norm.weight";
            case "attn.wq_du.weight": return blk + "attn_q.weight";
            case "attn.wk_dv.weight": return blk + "attn_k.weight";
            case "attn.wv_dv.weight": return blk + "attn_v.weight";
            case "attn.wo_ud.weight": return blk + "attn_output.weight";
            case "attn.gate_attn.weight": return blk + "attn_gate.weight";
            case "attn.wr_du.weight": return blk + "attn_rel.weight";
            case "attn.rel_logits_proj.proj": return blk + "attn_rel_bias.weight";
            case "attn.q_l2_clip.scale": return blk + "attn_q_clip.weight";
            case "attn.rel_l2_clip.scale": return blk + "attn_rel_clip.weight";
            case "attn.attn_sink_proj.weight": return blk + "attn_sink_proj.weight";
            case "attn.k_sconv.weight": return blk + "attn_k_conv.weight";
            case "attn.v_sconv.weight": return blk + "attn_v_conv.weight";
            // ★ 动态短卷积（仅全注意力层）★
            // upstream llama.cpp 的 INKLING2 张量表里有
            //   blk.{bid}.attn_k_conv_proj / blk.{bid}.attn_v_conv_proj
            // 对应 HF 的 sconv.weight_proj。
            case "attn.k_sconv.weight_proj": return blk + "attn_k_conv_proj.weight";
            case "attn.v_sconv.weight_proj": return blk + "attn_v_conv_proj.weight";
            // ★ 动态短卷积的「静态抽头」★
            // HF: attn.{k,v}_sconv.static_w  [kernel=4, n_channels=1024]
            // GGUF: 与静态卷积同名的 conv 权重槽位。
            // upstream llama.cpp 的 modify_tensors 会把它改名成
            //   ".static_w" → ".weight"  再做 flip(0).T
            // 所以 GGUF 侧落到的就是 blk.{bid}.attn_{k,v}_conv.weight。
            // ★ 全注意力层（SWA=false）才有 static_w；滑动窗口层没有。★
            case "attn.k_sconv.static_w": return blk + "attn_k_conv.weight";
            case "attn.v_sconv.static_w": return blk + "attn_v_conv.weight";
            case "attn_sconv.weight": return blk + "attn_post_conv.weight";
            case "mlp_sconv.weight": return blk + "ffn_post_conv.weight";
            case "q_input_norm.weight": return blk + "attn_q_inp_norm.weight";
            case "k_input_norm.weight": return blk + "attn_k_inp_norm.weight";
            case "v_input_norm.weight": return blk + "attn_v_inp_norm.weight";
            case "mlp.gate.weight": return blk + "ffn_gate_inp.weight";
            // ★ upstream llama.cpp 对「裸参数」加 <b>.bias</b> 后缀 ★
            //
            // conversion/inkling2.py 的 modify_tensors:
            //   suffix = ".bias" if name.endswith(".e_score_correction_bias") else ".weight"
            // 而 filter_tensors 把 HF 的 "mlp.gate.bias" 改写成
            // "mlp.gate.e_score_correction_bias"。
            // 所以 GGUF 侧必须是 <b>blk.N.exp_probs_b.bias</b>，
            // 写成 ".weight" 会让 llama.cpp 找不到这个张量。
            case "mlp.gate.bias": return blk + "exp_probs_b.bias";
            // ★ Inkling2Loop 的跨轮消息门控 ★
            //   HF 侧：layers.N.controllers.{attn,k,v,mlp}.{down,forget,gain}_weight
            //   GGUF 侧：必须与 upstream llama.cpp 的 INKLING2_LOOP 命名**逐字**一致，
            //   否则 llama.cpp 加载时当作未知张量丢弃（不报错，但推理结果是错的）：
            //     blk.N.loop_q_ctrl_{down,gain,forget}.weight
            //     blk.N.loop_k_ctrl_{down,gain,forget}.weight
            //     blk.N.loop_v_ctrl_{down,gain,forget}.weight
            //     blk.N.loop_ffn_ctrl_{down,gain,forget}.weight
            //   （upstream src/llama-arch.cpp: LLM_TENSOR_LOOP_{Q,K,V,FFN}_CTRL_{DOWN,GAIN,FORGET}）
            case "controllers.attn.down_weight":   return blk + "loop_q_ctrl_down.weight";
            case "controllers.attn.forget_weight": return blk + "loop_q_ctrl_forget.weight";
            case "controllers.attn.gain_weight":   return blk + "loop_q_ctrl_gain.weight";
            case "controllers.k.down_weight":      return blk + "loop_k_ctrl_down.weight";
            case "controllers.k.forget_weight":    return blk + "loop_k_ctrl_forget.weight";
            case "controllers.k.gain_weight":      return blk + "loop_k_ctrl_gain.weight";
            case "controllers.v.down_weight":      return blk + "loop_v_ctrl_down.weight";
            case "controllers.v.forget_weight":    return blk + "loop_v_ctrl_forget.weight";
            case "controllers.v.gain_weight":      return blk + "loop_v_ctrl_gain.weight";
            case "controllers.mlp.down_weight":    return blk + "loop_ffn_ctrl_down.weight";
            case "controllers.mlp.forget_weight":  return blk + "loop_ffn_ctrl_forget.weight";
            case "controllers.mlp.gain_weight":    return blk + "loop_ffn_ctrl_gain.weight";
            default: break;
        }
        if (rest.equals("attention_input.query")) {
            return blk + "attn_res_query.weight";
        }
        return null;
    }

    /** 滑动窗口层的模式数组。 */
    private static int[] swaPattern(HParams hp) {
        if (hp.isSwa.length == 0) return new int[0];
        int[] out = new int[hp.isSwa.length];
        for (int i = 0; i < hp.isSwa.length; i++) out[i] = hp.isSwa[i] ? 1 : 0;
        return out;
    }

    // ==================================================================
    // 数据布局变换
    // ==================================================================

    /**
     * 这个张量在写 GGUF 前需要做<b>数据布局变换</b>吗？
     *
     * <p>对齐 upstream llama.cpp {@code conversion/inkling2.py} 的
     * {@code modify_tensors}：</p>
     * <pre>
     *   for static, conv in ((".static_weight", ".conv1d.weight"), (".static_w", ".weight")):
     *       if name.endswith(static):
     *           data_torch = data_torch.flip(0).T.contiguous()
     *           name = name.removesuffix(static) + conv
     *   if name.endswith((".conv1d.weight", "sconv.weight")):
     *       data_torch = data_torch.squeeze(1) if data_torch.ndim == 3 else data_torch
     *   elif name.endswith(".rel_logits_proj.proj"):
     *       data_torch = data_torch.T.contiguous()
     * </pre>
     *
     * <p><b>注意</b>：upstream 的 {@code .static_w} 分支是
     * <b>动态卷积</b>的静态抽头（{@code [kernel, n_channels]}），
     * 而静态卷积走的是 {@code attn_sconv.weight}（{@code [C, 1, K]}）
     * —— 后者 upstream 里叫 {@code .conv1d.weight}，由
     * {@code (convolution|sconv)\.weight(?!_)} 的重命名规则产生，
     * 本项目的源名直接就是 {@code attn_sconv.weight}。</p>
     */
    public enum Transform {
        /** 无需变换，原样拷贝。 */
        NONE,
        /** 动态卷积静态抽头：{@code flip(0).T}（{@code [K,C]} → {@code [C,K]}）。 */
        STATIC_W_FLIP_T,
        /** 静态卷积权重：{@code squeeze(1)}（{@code [C,1,K]} → {@code [C,K]}）。 */
        CONV_SQUEEZE,
        /** 相对位置偏置投影：{@code .T}（{@code [d_rel, extent]} → {@code [extent, d_rel]}）。 */
        REL_BIAS_TRANSPOSE
    }

    /** 判断某个源张量需要哪种数据变换。 */
    public static Transform transformOf(String name) {
        if (name.endsWith(".k_sconv.static_w") || name.endsWith(".v_sconv.static_w")) {
            return Transform.STATIC_W_FLIP_T;
        }
        if (name.endsWith("attn_sconv.weight") || name.endsWith("mlp_sconv.weight")) {
            return Transform.CONV_SQUEEZE;
        }
        if (name.endsWith(".rel_logits_proj.proj")) {
            return Transform.REL_BIAS_TRANSPOSE;
        }
        return Transform.NONE;
    }

    /** 变换后的形状（None 时原样返回）。 */
    public static long[] transformShape(String name, long[] shape) {
        switch (transformOf(name)) {
            case STATIC_W_FLIP_T:
                // [K, C] → [C, K]
                return new long[]{shape[1], shape[0]};
            case CONV_SQUEEZE:
                // [C, 1, K] → [C, K]
                return new long[]{shape[0], shape[2]};
            case REL_BIAS_TRANSPOSE:
                // [d_rel, extent] → [extent, d_rel]
                return new long[]{shape[1], shape[0]};
            default:
                return shape;
        }
    }

    // ==================================================================
    // tokenizer
    // ==================================================================

    /**
     * 写入 tokenizer 元数据。
     *
     * <p>llama.cpp 靠 {@code tokenizer.ggml.*} 建立词表，没有它会直接
     * 拒绝加载（"vocab not found"）。Inkling2 用的是 GPT-2 风格的
     * byte-level BPE，所以 {@code tokenizer.ggml.model = "gpt2"}。</p>
     *
     * <p>词表长度必须等于 {@code vocab_size}（201024）：llama.cpp 用
     * {@code vocab_size} 分配 token 槽位，多出来的槽位用
     * {@code <|extra_N|>} 占位。</p>
     */
    private void writeTokenizer(GGUFWriter w, Path modelDir) throws IOException {
        if (modelDir == null) {
            throw new IOException("未设置 tokenizer 目录");
        }
        Path tokFile = modelDir.resolve("tokenizer.json");
        if (!Files.isReadable(tokFile)) {
            throw new IOException("找不到 tokenizer.json: " + tokFile);
        }
        com.fasterxml.jackson.databind.JsonNode tok =
                new com.fasterxml.jackson.databind.ObjectMapper()
                        .readTree(Files.readString(tokFile));

        com.fasterxml.jackson.databind.JsonNode vocab = tok.path("model").path("vocab");

        // ---- token 列表（按 id 索引）----
        java.util.Map<String, Integer> vocabFields = new java.util.LinkedHashMap<>();
        java.util.Iterator<java.util.Map.Entry<String,
                com.fasterxml.jackson.databind.JsonNode>> vit = vocab.fields();
        while (vit.hasNext()) {
            java.util.Map.Entry<String, com.fasterxml.jackson.databind.JsonNode> e = vit.next();
            vocabFields.put(e.getKey(), e.getValue().asInt());
        }
        int maxId = -1;
        for (int id : vocabFields.values()) maxId = Math.max(maxId, id);
        int total = Math.max(ctxVocabSize, maxId + 1);

        String[] tokens = new String[total];
        for (java.util.Map.Entry<String, Integer> e : vocabFields.entrySet()) {
            int id = e.getValue();
            if (id >= 0 && id < total) tokens[id] = e.getKey();
        }

        // ---- token 类型 ----
        // 1 = NORMAL, 2 = UNKNOWN, 3 = CONTROL, 4 = USER_DEFINED
        int[] tokenTypes = new int[total];
        java.util.Set<Integer> specialIds = new java.util.HashSet<>();
        java.util.Set<Integer> userDefinedIds = new java.util.HashSet<>();
        for (com.fasterxml.jackson.databind.JsonNode at : tok.path("added_tokens")) {
            int id = at.path("id").asInt(-1);
            String content = at.path("content").asText(null);
            if (id < 0 || content == null || id >= total) continue;
            tokens[id] = content;
            if (at.path("special").asBoolean(false)) specialIds.add(id);
            else userDefinedIds.add(id);
        }
        for (int i = 0; i < total; i++) {
            if (specialIds.contains(i)) tokenTypes[i] = 3;
            else if (userDefinedIds.contains(i)) tokenTypes[i] = 4;
            else if (tokens[i] == null) tokenTypes[i] = 2;
            else tokenTypes[i] = 1;
        }
        for (int i = 0; i < total; i++) {
            if (tokens[i] == null) {
                tokens[i] = "<|extra_" + i + "|>";
                tokenTypes[i] = 2;
            }
        }

        // ---- merges ----
        List<String> merges = new ArrayList<>();
        for (com.fasterxml.jackson.databind.JsonNode m : tok.path("model").path("merges")) {
            if (m.isTextual()) {
                merges.add(m.asText());
            } else if (m.isArray() && m.size() >= 2) {
                merges.add(m.get(0).asText() + " " + m.get(1).asText());
            }
        }

        w.addMetadata("tokenizer.ggml.model", "gpt2");
        w.addMetadata("tokenizer.ggml.tokens", tokens);
        w.addMetadata("tokenizer.ggml.token_type", tokenTypes);
        w.addMetadata("tokenizer.ggml.merges", merges.toArray(new String[0]));
        w.addU32("tokenizer.ggml.bos_token_id", ctxBosId);
        w.addU32("tokenizer.ggml.eos_token_id", ctxEosId);
        w.addMetadata("tokenizer.ggml.add_bos_token", false);
        w.addMetadata("tokenizer.ggml.add_eos_token", false);

        // ---- chat template ----
        String chatTemplate = readChatTemplate(modelDir);
        if (chatTemplate != null && !chatTemplate.isBlank()) {
            w.addMetadata("tokenizer.chat_template", chatTemplate);
        }
    }

    /** 词表长度（写 tokenizer 时用）。 */
    private int ctxVocabSize = 201024;
    private int ctxBosId = 200006;
    private int ctxEosId = 200006;

    /** 设置词表 / bos / eos。 */
    public void setTokenizerIds(int vocabSize, int bosId, int eosId) {
        this.ctxVocabSize = vocabSize;
        this.ctxBosId = bosId;
        this.ctxEosId = eosId;
    }

    /** 读取 chat template（优先 tokenizer_config.json，其次 chat_template.jinja）。 */
    private static String readChatTemplate(Path modelDir) {
        try {
            Path cfg = modelDir.resolve("tokenizer_config.json");
            if (Files.isReadable(cfg)) {
                com.fasterxml.jackson.databind.JsonNode n =
                        new com.fasterxml.jackson.databind.ObjectMapper()
                                .readTree(Files.readString(cfg)).path("chat_template");
                if (n.isTextual() && !n.asText().isBlank()) return n.asText();
                if (n.isArray() && n.size() > 0) {
                    com.fasterxml.jackson.databind.JsonNode f = n.get(0);
                    if (f.isTextual()) return f.asText();
                    if (f.has("template")) return f.path("template").asText();
                }
            }
            Path jinja = modelDir.resolve("chat_template.jinja");
            if (Files.isReadable(jinja)) {
                return Files.readString(jinja);
            }
        } catch (Exception e) {
            // 忽略：没有 chat template 只是不能 /api/chat，不影响加载
        }
        return null;
    }

    // ==================================================================
    // 工具
    // ==================================================================

    private static int ggmlTypeFor(String dtype) {
        switch (dtype) {
            case "BF16": return GGUFConstants.GGML_TYPE_BF16;
            case "F16": return GGUFConstants.GGML_TYPE_F16;
            case "F32": return GGUFConstants.GGML_TYPE_F32;
            case "F64": return GGUFConstants.GGML_TYPE_F64;
            case "I64": return GGUFConstants.GGML_TYPE_I64;
            case "I32": return GGUFConstants.GGML_TYPE_I32;
            case "I16": return GGUFConstants.GGML_TYPE_I16;
            case "I8": case "U8": case "BOOL": return GGUFConstants.GGML_TYPE_I8;
            // ---- FP8 ----
            // safetensors 的 F8_E4M3 / F8_E5M2 与 GGML 的 F8_E4M3 / F8_E5M2
            // 都是「1 字节/元素的位模式」，布局完全一致 → 可以直接原样拷贝。
            case "F8_E4M3": return GGUFConstants.GGML_TYPE_F8_E4M3;
            case "F8_E5M2": return GGUFConstants.GGML_TYPE_F8_E5M2;
            default: return -1;
        }
    }

    /** 源的有符号 E4M3 查表。 */
    private static final float[] E4M3 = new float[256];

    static {
        for (int c = 0; c < 256; c++) {
            int exp = (c & 0x7F) >> 3;
            int man = c & 7;
            float v;
            if (exp == 0) v = (float) (man * Math.pow(2, -9));
            else v = (float) ((1.0 + man / 8.0) * Math.pow(2, exp - 7));
            if ((c & 0x80) != 0) v = -v;
            E4M3[c] = v;
        }
    }

    private static float[] readF32(ChunkedSafeTensors src, String name, int count)
            throws IOException {
        byte[] raw = src.readRawBytes(name);
        float[] out = new float[count];
        ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count && i * 4 + 4 <= raw.length; i++) {
            out[i] = bb.getFloat(i * 4);
        }
        return out;
    }

    /**
     * GGML 的 {@code quantize_row_nvfp4_ref}：F32 → block_nvfp4。
     *
     * <p>这是<b>重量化</b>通路：把 F32 权重量化成 NVFP4（每 64 元素一个 block，
     * 36 字节）。与本类的「无损重打包」通路（{@link #repackNvfp4Row}）不同 ——
     * 无损重打包直接搬运源 checkpoint 里已经量化好的 E2M1 值和 block scale，
     * 数值完全不变；本方法则会重新做一次最近邻舍入。</p>
     *
     * <p>用途：把<b>未量化</b>的 fp32 / fp16 / bf16 权重转成 NVFP4
     * （对应「int4 / fp4 精度支持」这条需求）。</p>
     *
     * @param src F32 值（长度必须是 64 的倍数）
     * @param out 输出（36 字节 / 64 元素，长度 = {@code src.length/64*36}）
     */
    public static void quantizeNvfp4(float[] src, byte[] out) {
        int nb = src.length / 64;
        for (int i = 0; i < nb; i++) {
            int base = i * 36;
            for (int s = 0; s < 4; s++) {
                int off = i * 64 + s * 16;
                float amax = 0f;
                for (int j = 0; j < 16; j++) {
                    float a = Math.abs(src[off + j]);
                    if (a > amax) amax = a;
                }
                // UE4M3 scale：amax / 6.0 把 E2M1 的最大值（6.0）映射到 amax
                int ue = org.bytedeco.pytorch.data.gguf.NvFp4GgufConverter.floatToUe4m3(amax / 6.0f);
                out[base + s] = (byte) ue;
                float d = org.bytedeco.pytorch.data.gguf.NvFp4GgufConverter.ue4m3ToFloat(ue);
                for (int j = 0; j < 8; j++) {
                    int v0 = bestIndex(src[off + j], d);
                    int v1 = bestIndex(src[off + 8 + j], d);
                    out[base + 4 + s * 8 + j] = (byte) ((v0 & 0x0F) | ((v1 & 0x0F) << 4));
                }
            }
        }
    }

    /** GGML 的 E2M1 ×2 查表（{@code kvalues_mxfp4}）。 */
    private static final float[] KVALUES = {
        0f, 1f, 2f, 3f, 4f, 6f, 8f, 12f,
        0f, -1f, -2f, -3f, -4f, -6f, -8f, -12f
    };

    /** 在 16 个 E2M1 候选里找最接近 {@code x / e} 的那个。 */
    private static int bestIndex(float x, float e) {
        int best = 0;
        float bestErr = Math.abs(KVALUES[0] * e - x);
        for (int i = 1; i < 16; i++) {
            float err = Math.abs(KVALUES[i] * e - x);
            if (err < bestErr) {
                best = i;
                bestErr = err;
            }
        }
        return best;
    }

    private static byte[] f32Bytes(float[] v) {
        ByteBuffer bb = ByteBuffer.allocate(v.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float x : v) bb.putFloat(x);
        return bb.array();
    }

    private static String stripWeight(String name) {
        return name.endsWith(".weight") ? name.substring(0, name.length() - 7) : name;
    }

    private static String Arrays(long[] a) {
        return java.util.Arrays.toString(a);
    }

    private static void copyRaw(ChunkedSafeTensors src, String name, FileChannel out, long len)
            throws IOException {
        byte[] buf = new byte[8 * 1024 * 1024];
        long done = 0;
        ChunkedSafeTensors.TensorInfo info = src.header().get(name);
        List<Path> parts = src.parts();
        long[] partLens = src.partPayloadLengths();
        long cursor = info.startOffset;
        int idx = 0;
        while (done < len) {
            if (idx >= parts.size()) throw new IOException("源分片提前结束: " + name);
            long partPayload = partLens[idx];
            if (cursor >= partPayload) {
                cursor -= partPayload;
                idx++;
                continue;
            }
            int n = (int) Math.min(Math.min(len - done, partPayload - cursor), buf.length);
            long fileOffset = (idx == 0) ? src.firstHeaderLength() + 8L + cursor : cursor;
            try (java.io.RandomAccessFile raf =
                         new java.io.RandomAccessFile(parts.get(idx).toFile(), "r")) {
                raf.seek(fileOffset);
                int got = 0;
                while (got < n) {
                    int r = raf.read(buf, got, n - got);
                    if (r < 0) throw new IOException("读 " + name + " 提前结束");
                    got += r;
                }
            }
            out.write(ByteBuffer.wrap(buf, 0, n));
            done += n;
            cursor += n;
        }
    }

    // ==================================================================
    // 带布局变换的拷贝
    // ==================================================================

    /**
     * 读取源张量、应用数据布局变换、写进 GGUF 数据流。
     *
     * <p><b>为什么不能直接拷贝</b>：upstream llama.cpp 的
     * {@code conversion/inkling2.py} 对几类张量做了<b>非平凡</b>的
     * 布局变换（见 {@link Transform}）。如果 Java 侧原样拷贝，
     * llama.cpp 加载后卷积和相对位置偏置的数值就全错了 ——
     * 而且<b>不会报错</b>，只是输出乱码，非常难查。</p>
     *
     * <p>实现方式：把整个张量读进堆（小张量，最大 2304×2304×2B ≈ 10MB），
     * 用 torch 做变换，再写回去。这些张量都是<small>很小</small>的
     * （conv 权重 2304×4，rel_logits 1024×16），不会 OOM。</p>
     */
    private static void copyRawTransformed(ChunkedSafeTensors src, String name,
                                           FileChannel out, long len, long[] srcShape)
            throws IOException {
        Transform tf = transformOf(name);
        if (tf == Transform.NONE) {
            copyRaw(src, name, out, len);
            return;
        }
        // 这些张量都很小：卷积权重 2304×4，rel_logits 1024×16
        if (len > 64L * 1024 * 1024) {
            throw new IOException("需要变换的张量过大，不应发生: " + name + " (" + len + " B)");
        }
        byte[] raw = readWhole(src, name, (int) len);
        byte[] outBytes = applyTransform(raw, tf, srcShape);
        out.write(ByteBuffer.wrap(outBytes));
    }

    /** 读整个张量的原始字节（小张量专用）。 */
    private static byte[] readWhole(ChunkedSafeTensors src, String name, int len)
            throws IOException {
        byte[] buf = new byte[len];
        long done = 0;
        while (done < len) {
            int n = (int) Math.min(8 * 1024 * 1024, len - done);
            byte[] tmp = src.readRawBytes(name, done, n);
            System.arraycopy(tmp, 0, buf, (int) done, n);
            done += n;
        }
        return buf;
    }

    /**
     * 对 2 字节元素（BF16 / F16）的原始字节应用布局变换。
     *
     * <p>三种变换都是<b>纯重排</b>，不改变数值，只改变元素位置，
     * 所以可以直接在字节层面做（BF16 = 高 2 字节，低 2 字节补 0；
     * F16 就是 IEEE half）。</p>
     */
    private static byte[] applyTransform(byte[] raw, Transform tf, long[] srcShape) {
        final int es = 2;   // BF16 / F16 都是 2 字节
        int n = raw.length / es;
        switch (tf) {
            case STATIC_W_FLIP_T: {
                // 源 [K, C] 行主序 → 目标 [C, K]
                // flip(0).T 等价于: out[c][k] = in[K-1-k][c]
                int K = (int) srcShape[0];
                int C = (int) srcShape[1];
                byte[] out = new byte[raw.length];
                for (int k = 0; k < K; k++) {
                    int srcBase = (K - 1 - k) * C * es;   // flip(0)
                    for (int c = 0; c < C; c++) {
                        int s = srcBase + c * es;
                        int d = (c * K + k) * es;         // .T
                        System.arraycopy(raw, s, out, d, es);
                    }
                }
                return out;
            }
            case CONV_SQUEEZE: {
                // 源 [C, 1, K] → 目标 [C, K]：squeeze(1) 只去掉中间维，
                // 内存布局完全不变！只需改 shape。
                return raw;
            }
            case REL_BIAS_TRANSPOSE: {
                // 源 [d_rel, extent] → 目标 [extent, d_rel]：纯转置
                int R = (int) srcShape[0];
                int E = (int) srcShape[1];
                byte[] out = new byte[raw.length];
                for (int r = 0; r < R; r++) {
                    for (int e = 0; e < E; e++) {
                        int s = (r * E + e) * es;
                        int d = (e * R + r) * es;
                        System.arraycopy(raw, s, out, d, es);
                    }
                }
                return out;
            }
            default:
                return raw;
        }
    }
}
