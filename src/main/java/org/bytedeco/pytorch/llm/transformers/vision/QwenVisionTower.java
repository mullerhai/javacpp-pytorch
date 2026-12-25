/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10|    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided by the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.vision;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope;
import org.bytedeco.pytorch.llm.transformers.modeling.RMSNorm;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.Conv2dImpl;
import org.bytedeco.pytorch.nn.modules.Conv3dImpl;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.Conv2dOptions;
import org.bytedeco.pytorch.nn.options.Conv3dOptions;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.cat;
import static org.bytedeco.pytorch.global.torch.gelu;
import static org.bytedeco.pytorch.global.torch.matmul;
import static org.bytedeco.pytorch.global.torch.silu;
import static org.bytedeco.pytorch.global.torch.softmax;

/**
 * Enterprise-grade Qwen-VL / Qwen2-VL / Qwen2.5-VL / Qwen3-VL vision tower.
 *
 * <p>Implements the HF parameter layout exactly so checkpoints load without
 * renaming.  Two generations are supported:
 *
 * <p><b>Qwen2-VL / Qwen2.5-VL</b> (checkpoint {@code Qwen/Qwen2.5-VL-3B-Instruct}):
 * <pre>
 *   visual.patch_embed.proj.weight              (Conv3d, no bias)
 *   visual.blocks.{i}.norm1.weight              (RMSNorm — no bias)
 *   visual.blocks.{i}.attn.qkv.{weight,bias}
 *   visual.blocks.{i}.attn.proj.{weight,bias}
 *   visual.blocks.{i}.norm2.weight              (RMSNorm — no bias)
 *   visual.blocks.{i}.mlp.gate_proj.{weight,bias}
 *   visual.blocks.{i}.mlp.up_proj.{weight,bias}
 *   visual.blocks.{i}.mlp.down_proj.{weight,bias}
 *   visual.merger.ln_q.weight                   (RMSNorm — no bias)
 *   visual.merger.mlp.0.{weight,bias}
 *   visual.merger.mlp.2.{weight,bias}
 * </pre>
 *
 * <p><b>Qwen3-VL</b> (checkpoint {@code Qwen/Qwen3-VL-*}) keeps the
 * {@code merger.norm} + {@code merger.linear_fc1/2} layout and the
 * {@code mlp.linear_fc1/2} GELU block MLP.
 *
 * <p>Forward pipeline (mirrors HF {@code Qwen2_5_VisionTransformerPretrainedModel}):
 * <ol>
 *   <li>3-D patch embedding (Conv3d over {@code [N, C, tPatch, p, p]})</li>
 *   <li>axial 2-D RoPE (H/W coordinates, merge-block-major ordering)</li>
 *   <li>windowed attention with per-window attention boundaries
 *       ({@code fullatt_block_indexes} use full attention instead)</li>
 *   <li>spatial merge ({@code mergeSize × mergeSize} patches → 1 token) inside
 *       the merger</li>
 *   <li>merger MLP → LM hidden size</li>
 * </ol>
 *
 * <p>Note: Qwen2.5-VL has <b>no</b> learned {@code pos_embed} parameter — the
 * position information is fully carried by the axial RoPE.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class QwenVisionTower extends Module {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** Patch-embed flavour. */
    public enum PatchEmbed {
        /** Conv3d {@code patch_embed.proj} — Qwen2-VL / Qwen2.5-VL / Qwen3-VL. */
        CONV3D_PROJ,
        /** Conv2d {@code patch_embed.projection} — legacy Qwen-VL. */
        CONV2D_PROJECTION
    }

    /** Merger flavour (the projector layout differs across Qwen-VL generations). */
    public enum Merger {
        /** {@code merger.ln_q} + {@code merger.mlp.0/2} — Qwen2-VL / Qwen2.5-VL. */
        QWEN2,
        /** {@code merger.norm} + {@code merger.linear_fc1/2} — Qwen3-VL. */
        QWEN3
    }

    /** Block-MLP flavour (Qwen2.5-VL uses SwiGLU, Qwen3-VL uses GELU fc1/fc2). */
    public enum BlockMlp {
        /** {@code gate_proj/up_proj/down_proj} (SwiGLU) — Qwen2-VL / Qwen2.5-VL. */
        SWIGLU,
        /** {@code linear_fc1/linear_fc2} (GELU) — Qwen3-VL. */
        GELU_FC
    }

    private final PatchEmbed patchEmbedKind;
    private final Merger mergerKind;
    private final BlockMlp blockMlpKind;
    private final int hiddenSize;
    private final int numHeads;
    private final int depth;
    private final int patchSize;
    private final int temporalPatchSize;
    private final int spatialMergeSize;
    private final int outputHiddenSize;
    private final int intermediateSize;
    private final int windowSize;
    private final int[] fullattBlockIndexes;
    private final double ropeTheta;

    private final Module patchEmbed;
    private final EmbeddingImpl posEmbed;
    private final List<VisionBlock> blocks = new ArrayList<>();
    private final Module merger;

    // ========================================================================
    // Construction
    // ========================================================================

    public QwenVisionTower(PatchEmbed patchEmbedKind, Merger mergerKind,
                            int hiddenSize, int numHeads, int depth,
                            int patchSize, int temporalPatchSize,
                            int spatialMergeSize, int outputHiddenSize,
                            int intermediateSize, int numPositionEmbeddings,
                            double layerNormEps) {
        this(patchEmbedKind, mergerKind, BlockMlp.SWIGLU, hiddenSize, numHeads, depth,
                patchSize, temporalPatchSize, spatialMergeSize, outputHiddenSize,
                intermediateSize, numPositionEmbeddings, layerNormEps, 0, new int[0], 10000.0);
    }

    /**
     * Full constructor.
     *
     * @param blockMlpKind        block MLP flavour (SwiGLU for Qwen2.x-VL)
     * @param windowSize          vision attention window in pixels (0 → no windowing)
     * @param fullattBlockIndexes block indices using full (non-windowed) attention
     * @param ropeTheta           vision axial-RoPE base (HF default 10000)
     */
    public QwenVisionTower(PatchEmbed patchEmbedKind, Merger mergerKind, BlockMlp blockMlpKind,
                            int hiddenSize, int numHeads, int depth,
                            int patchSize, int temporalPatchSize,
                            int spatialMergeSize, int outputHiddenSize,
                            int intermediateSize, int numPositionEmbeddings,
                            double layerNormEps, int windowSize, int[] fullattBlockIndexes,
                            double ropeTheta) {
        super("visual");
        this.patchEmbedKind = patchEmbedKind;
        this.mergerKind = mergerKind;
        this.blockMlpKind = blockMlpKind == null ? BlockMlp.SWIGLU : blockMlpKind;
        this.hiddenSize = hiddenSize;
        this.numHeads = numHeads > 0 ? numHeads : 16;
        this.depth = Math.max(1, depth);
        this.patchSize = patchSize > 0 ? patchSize : 14;
        this.temporalPatchSize = temporalPatchSize > 0 ? temporalPatchSize : 2;
        this.spatialMergeSize = spatialMergeSize > 0 ? spatialMergeSize : 2;
        this.outputHiddenSize = outputHiddenSize > 0 ? outputHiddenSize : hiddenSize;
        this.intermediateSize = intermediateSize > 0 ? intermediateSize : hiddenSize * 4;
        this.windowSize = windowSize;
        this.fullattBlockIndexes = fullattBlockIndexes == null ? new int[0] : fullattBlockIndexes.clone();
        this.ropeTheta = ropeTheta > 0 ? ropeTheta : 10000.0;

        this.patchEmbed = register_module("patch_embed", buildPatchEmbed());
        // Qwen-VL legacy and Qwen2/2.5/3-VL all ship a learned absolute
        // pos_embed table (Qwen3-VL interpolates it over the vision grid).
        this.posEmbed = register_module("pos_embed",
                new EmbeddingImpl(numPositionEmbeddings > 0 ? numPositionEmbeddings : 2304, hiddenSize));

        for (int i = 0; i < this.depth; i++) {
            blocks.add(register_module("blocks/" + i,
                    new VisionBlock(hiddenSize, this.numHeads, this.intermediateSize,
                            layerNormEps, this.blockMlpKind)));
        }

        int mergedHidden = hiddenSize * this.spatialMergeSize * this.spatialMergeSize;
        this.merger = register_module("merger", buildMerger(mergedHidden, layerNormEps));
    }

    private Module buildPatchEmbed() {
        if (patchEmbedKind == PatchEmbed.CONV2D_PROJECTION) {
            LongPointer k = new LongPointer(new long[]{patchSize, patchSize});
            Conv2dOptions o = new Conv2dOptions(3, hiddenSize, k);
            o.kernel_size(k);
            o.stride(k);
            o.bias(false);
            PatchEmbedImpl pe = new PatchEmbedImpl("patch_embed");
            pe.proj = pe.register_module("projection", new Conv2dImpl(o));
            return pe;
        }
        // Qwen2-VL / Qwen2.5-VL use a Conv3d patch embedding with kernel
        // (temporal, p, p) and stride (temporal, p, p).
        //
        // The MPS backend has **no conv3d kernel** — at::conv3d falls through to
        // the CPU composite implementation and raises "MPS backend is
        // unavailable".  Because the kernel covers the *entire* patch (stride ==
        // kernel), the convolution is exactly a matrix multiplication:
        //
        //     out[n, o] = sum_{c,t,i,j} in[n, c, t, i, j] * w[o, c, t, i, j]
        //
        // We therefore implement the projection as a matmul over the flattened
        // patch, which runs natively on MPS (and on CUDA) and is numerically
        // identical to the convolution.
        //
        // The parameter is still registered as {@code proj.weight} with the
        // convolution's shape [hidden, C, t, p, p] so the HF checkpoint binds
        // without any key or shape change.
        MatmulProjImpl proj = new MatmulProjImpl("proj", 3, hiddenSize,
                temporalPatchSize, patchSize);
        PatchEmbedImpl pe = new PatchEmbedImpl("patch_embed");
        pe.proj = pe.register_module("proj", proj);
        return pe;
    }

    /**
     * Patch projection implemented as a matrix multiplication.
     *
     * <p>Reproduces {@code Conv3d(C, D, kernel=(t, p, p), stride=(t, p, p),
     * bias=false)} exactly — the kernel spans the whole patch, so each output
     * element is a dot product over the flattened patch.
     *
     * <p>Used instead of {@link Conv3dImpl} because the MPS backend has no
     * conv3d kernel (it raises {@code mps_error_fallback}), and because the
     * matmul form is faster on every accelerator.
     */
    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class MatmulProjImpl extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        private final int inChannels;
        private final int outChannels;
        private final int temporalPatchSize;
        private final int patchSize;
        private final Tensor weight;   // [out, C, t, p, p]
        private final Tensor bias;     // [out]

        public MatmulProjImpl(String name, int inChannels, int outChannels,
                              int temporalPatchSize, int patchSize) {
            super(name);
            this.inChannels = inChannels;
            this.outChannels = outChannels;
            this.temporalPatchSize = temporalPatchSize;
            this.patchSize = patchSize;
            long[] shape = new long[]{outChannels, inChannels, temporalPatchSize, patchSize, patchSize};
            // NOTE: the tensor returned by `register_parameter` is a dangling
            // reference (the by-value copy it points to is destroyed when the
            // call returns). The parameter must be kept from the ORIGINAL
            // tensor, not from the return value.
            Tensor w = org.bytedeco.pytorch.global.torch.zeros(shape);
            register_parameter("weight", w, /*requires_grad=*/true);
            this.weight = w;
            Tensor b = org.bytedeco.pytorch.global.torch.zeros(outChannels);
            register_parameter("bias", b, /*requires_grad=*/true);
            this.bias = b;
        }

        public Tensor weight() { return weight; }
        public Tensor bias() { return bias; }

        @Override
        public Tensor forward(Tensor x) {
            // x: [N, C, t, p, p] → [N, C*t*p*p] @ [C*t*p*p, D] → [N, D]
            long feat = (long) inChannels * temporalPatchSize * patchSize * patchSize;
            Tensor flat = x.reshape(x.size(0), feat);
            // weight [D, C, t, p, p] → [D, feat] → transposed to [feat, D]
            Tensor w = weight.reshape(outChannels, feat).transpose(0, 1);
            // The image processor produces fp32 pixel values while the
            // checkpoint is bf16/fp16 — matmul requires matching dtypes.
            if (flat.scalar_type().intern() != w.scalar_type().intern()) {
                flat = flat.to(w.scalar_type());
            }
            return flat.matmul(w).add(bias.to(w.scalar_type()));
        }
    }

    private Module buildMerger(int mergedHidden, double eps) {
        if (mergerKind == Merger.QWEN3) {
            MergerImpl m = new MergerImpl("merger");
            m.norm = m.register_module("norm", new RMSNorm(hiddenSize, eps));
            m.fc1 = m.register_module("linear_fc1",
                    new LinearImpl(new LinearOptions(mergedHidden, mergedHidden).bias(true)));
            m.fc2 = m.register_module("linear_fc2",
                    new LinearImpl(new LinearOptions(mergedHidden, outputHiddenSize).bias(true)));
            m.mlp0 = null;
            m.mlp2 = null;
            m.lnQ = null;
            return m;
        }
        // Qwen2-VL / Qwen2.5-VL layout: merger.ln_q + merger.mlp.0 / merger.mlp.2.
        // The children are registered with a slash before the index so that the
        // torch parameter names ("merger.mlp/0.weight") line up with the HF
        // checkpoint keys after the dot→slash conversion.
        MergerImpl m = new MergerImpl("merger");
        m.lnQ = m.register_module("ln_q", new RMSNorm(hiddenSize, eps));
        m.mlp0 = m.register_module("mlp/0",
                new LinearImpl(new LinearOptions(mergedHidden, mergedHidden).bias(true)));
        m.mlp2 = m.register_module("mlp/2",
                new LinearImpl(new LinearOptions(mergedHidden, outputHiddenSize).bias(true)));
        m.norm = null;
        m.fc1 = null;
        m.fc2 = null;
        return m;
    }

    public PatchEmbed patchEmbedKind() { return patchEmbedKind; }
    public Merger mergerKind() { return mergerKind; }
    public BlockMlp blockMlpKind() { return blockMlpKind; }
    public int hiddenSize() { return hiddenSize; }
    public int outputHiddenSize() { return outputHiddenSize; }
    public int spatialMergeSize() { return spatialMergeSize; }
    public int depth() { return depth; }
    public int patchSize() { return patchSize; }
    public int temporalPatchSize() { return temporalPatchSize; }
    public int windowSize() { return windowSize; }
    public int[] fullattBlockIndexes() { return fullattBlockIndexes.clone(); }
    public double ropeTheta() { return ropeTheta; }

    /**
     * The ViT blocks (the transformer stack of the vision tower).
     *
     * <p>Exposed so the freeze policy can put the whole tower into eval mode
     * and turn off its gradients without reaching into private state.</p>
     */
    public List<VisionBlock> visionBlocks() { return java.util.Collections.unmodifiableList(blocks); }

    /**
     * The patch merger (the projector from the ViT space to the LM space).
     *
     * <p>The merger is the <i>projector</i> in LLaMA-Factory's
     * {@code freeze_multi_modal_projector} sense: it maps the visual features
     * into the language model's embedding space, so it must be trainable when
     * the task distribution differs from the pre-training one.</p>
     */
    public Module mergerModule() { return merger; }

    /**
     * The patch-embed convolution (the ViT's stem).
     */
    public Module patchEmbedModule() { return patchEmbed; }

    /**
     * The device this tower's parameters live on (or {@code null}).
     *
     * <p>Derived from the first parameter so the tower follows the model when
     * it is moved to an accelerator.
     */
    public org.bytedeco.pytorch.Device deviceOf() {
        try {
            org.bytedeco.pytorch.Tensor w = patchEmbedParameters();
            if (w != null && w.defined()) return w.device();
        } catch (Throwable ignored) {
        }
        return null;
    }

    /** First parameter of the patch-embed sub-module (used to detect the device). */
    private org.bytedeco.pytorch.Tensor patchEmbedParameters() {
        try {
            if (patchEmbed instanceof MatmulProjImpl mp) return mp.weight();
            if (patchEmbed instanceof PatchEmbedImpl pe) {
                org.bytedeco.pytorch.TensorVector ps = pe.proj.parameters(true);
                if (ps != null && ps.size() > 0) return ps.get(0);
            }
        } catch (Throwable ignored) {
        }
        return null;
    }

    // ========================================================================
    // Forward
    // ========================================================================

    /**
     * Vision tower forward.
     *
     * <p>Accepts the two HF pixel-value layouts:
     * <ul>
     *   <li>{@code [numPatches, C * tPatch * p * p]} — the flattened layout
     *       produced by {@code Qwen2VLImageProcessor} (Qwen2-VL / Qwen2.5-VL)</li>
     *   <li>{@code [numPatches, C, tPatch, p, p]} — the explicit layout
     *       (Qwen3-VL)</li>
     * </ul>
     *
     * <p>Each image is processed independently so that variable-size grids are
     * handled correctly; the resulting visual tokens are concatenated in the
     * order the images were supplied.
     *
     * @param gridTHW per-image {@code [t, h, w]} grid in patch units, or
     *                {@code null} for a single square image
     * @return {@code [numVisualTokens, outputHiddenSize]}
     */
    public Tensor forward(Tensor pixelValues, Tensor gridTHW) {
        // ★ autograd 必须关闭：视觉塔有 32 层 transformer block，开启 grad
        //   会让 libtorch 保留整条激活图（每层数 MB），在 16GB 统一内存的
        //   Mac 上直接把进程顶爆 —— 而且推理根本不需要这张图。
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            return forwardImpl(pixelValues, gridTHW);
        }
    }

    private Tensor forwardImpl(Tensor pixelValues, Tensor gridTHW) {
        if (pixelValues == null || !pixelValues.defined()) {
            throw new IllegalArgumentException("pixelValues must be defined");
        }

        // The pixel values come from the (CPU) image processor — move them onto
        // the tower's own device so the whole vision path runs on the
        // accelerator.  The MPS backend rejects mixed CPU/device operands.
        org.bytedeco.pytorch.Device dev = deviceOf();
        if (dev != null && !dev.equals(pixelValues.device())) {
            pixelValues = org.bytedeco.pytorch.llm.transformers.utils.T.to(pixelValues, dev);
        }

        // --- normalise the input layout to [numPatches, C, tPatch, p, p] ---
        Tensor patchified = toPatchified(pixelValues);

        // --- split into per-image patch blocks ---
        List<long[]> grids = readGrids(gridTHW);
        long totalPatches = patchified.size(0);
        List<Tensor> perImage = new ArrayList<>();
        long offset = 0;
        for (long[] g : grids) {
            long t = g[0], h = g[1], w = g[2];
            long count = t * h * w;
            if (offset + count > totalPatches) {
                throw new IllegalStateException("pixel_values has " + totalPatches
                        + " patches but the grid requires at least " + (offset + count));
            }
            Tensor slice = patchified.slice(0, new LongOptional(offset),
                    new LongOptional(offset + count), 1);
            perImage.add(forwardImage(slice, (int) t, (int) h, (int) w));
            offset += count;
        }
        if (perImage.isEmpty()) {
            throw new IllegalStateException("No image grid available for the vision tower");
        }
        if (perImage.size() == 1) return perImage.get(0);
        Tensor[] arr = perImage.toArray(new Tensor[0]);
        return cat(new TensorVector(arr), 0);
    }

    /** Convenience overload without a grid (single square image). */
    public Tensor forwardPixels(Tensor pixelValues) {
        return forward(pixelValues, (Tensor) null);
    }

    /**
     * Convert the incoming pixel values into {@code [numPatches, C, tPatch, p, p]}.
     */
    private Tensor toPatchified(Tensor pixelValues) {
        long C = 3;
        long t = temporalPatchSize;
        long p = patchSize;
        if (pixelValues.dim() == 5) {
            // already [N, C, t, p, p]
            return pixelValues;
        }
        if (pixelValues.dim() == 4) {
            // [N, C, H, W] raw image → replicate the frame along time
            Tensor frame = pixelValues.unsqueeze(2);          // [N, C, 1, H, W]
            Tensor[] frames = new Tensor[(int) t];
            for (int i = 0; i < t; i++) frames[i] = frame;
            Tensor vol = cat(new TensorVector(frames), 2);
            // crop/pad to the patch size
            long H = vol.size(3), W = vol.size(4);
            long hp = (long) Math.ceil(H / (double) p) * p;
            long wp = (long) Math.ceil(W / (double) p) * p;
            if (hp != H || wp != W) {
                vol = org.bytedeco.pytorch.global.torch.pad(vol,
                        new long[]{0, 0, 0, wp - W, 0, hp - H});
            }
            // unfold into patches: [N, C, t, gh, p, gw, p] → [N*gh*gw, C, t, p, p]
            long gh = hp / p, gw = wp / p;
            Tensor u = vol.unfold(3, p, p).unfold(4, p, p);   // [N,C,t,gh,gw,p,p]
            u = u.permute(0, 3, 4, 1, 2, 5, 6).contiguous();  // [N,gh,gw,C,t,p,p]
            u = u.reshape(u.size(0), gh * gw, C, t, p, p);
            return u.reshape(gh * gw, C, t, p, p);
        }
        // [N, C*t*p*p] flattened — the HF Qwen2-VL layout.
        if (pixelValues.dim() == 1) {
            long feat = C * t * p * p;
            if (pixelValues.numel() % feat != 0) {
                throw new IllegalArgumentException("pixel_values numel " + pixelValues.numel()
                        + " is not a multiple of " + feat);
            }
            return pixelValues.reshape(pixelValues.numel() / feat, C, t, p, p);
        }
        long feat = pixelValues.size(1);
        long expected = C * t * p * p;
        if (feat != expected) {
            throw new IllegalArgumentException("pixel_values feature dim " + feat
                    + " != expected " + expected + " (C=" + C + ", t=" + t + ", p=" + p + ")");
        }
        return pixelValues.reshape(pixelValues.size(0), C, t, p, p);
    }

    /**
     * Read the per-image {@code [t, h, w]} grids from the grid tensor.
     */
    private List<long[]> readGrids(Tensor gridTHW) {
        List<long[]> grids = new ArrayList<>();
        if (gridTHW != null && gridTHW.defined() && gridTHW.numel() >= 3) {
            Tensor flat = gridTHW.reshape(-1);
            long n = flat.numel() / 3;
            for (long i = 0; i < n; i++) {
                grids.add(new long[]{
                        flat.get(i * 3).item_long(),
                        flat.get(i * 3 + 1).item_long(),
                        flat.get(i * 3 + 2).item_long()});
            }
        }
        return grids;
    }

    /**
     * Process a single image: patch embed → axial RoPE → window reorder →
     * blocks → merger → window restore.
     *
     * <p>The window reordering operates on <b>merge units</b> (groups of
     * {@code m²} patches), exactly like HF: the sequence is first reshaped to
     * {@code [seq/m², m², D]} and the merge units are permuted, so the spatial
     * merge inside the merger still groups the right patches together.
     */
    private Tensor forwardImage(Tensor patches, int t, int h, int w) {
        // 1. patch embed → [numPatches, D]
        Tensor x = patchEmbed.forward(patches);
        long D = x.size(1);
        x = x.reshape(x.size(0), D);

        long seq = (long) t * h * w;
        if (x.size(0) != seq) {
            throw new IllegalStateException("Image patch count " + x.size(0)
                    + " does not match the grid " + t + "×" + h + "×" + w);
        }
        int unit = spatialMergeSize * spatialMergeSize;

        // 2. axial 2-D RoPE frequency table (H/W coordinates, merge-block-major)
        Tensor rope = rotaryPositionEmbedding(t, h, w, (int) D);

        // 3. windowed attention: reorder the merge units into windows
        int[] windowIndex = null;
        long[] cuWindowSeqlens = null;
        long[] cuFullSeqlens = null;
        if (windowSize > 0) {
            WindowPlan plan = buildWindowPlan(t, h, w);
            windowIndex = plan.index;
            cuWindowSeqlens = plan.cuSeqlens;
            x = reorderByWindow(x, windowIndex, unit);
            rope = reorderByWindow(rope, windowIndex, unit);
        }
        // The full-attention boundaries: one window per image, covering the
        // whole sequence (HF {@code cu_seqlens}).
        cuFullSeqlens = new long[]{0L, seq};

        // 4. transformer blocks
        // The rope table holds head_dim/2 columns (HF duplicates it into
        // head_dim inside the attention).
        long ropeCols = rope.size(1);
        Tensor seqT = x.reshape(1, seq, D);
        Tensor ropeT = rope.reshape(1, seq, ropeCols);
        for (int i = 0; i < blocks.size(); i++) {
            VisionBlock b = blocks.get(i);
            long[] cu = isFullAttn(i) ? cuFullSeqlens : cuWindowSeqlens;
            seqT = b.forwardWithRope(seqT, ropeT, cu);
        }
        x = seqT.reshape(seq, D);

        // 5. merger → LM hidden size (the spatial merge happens inside)
        Tensor merged = merger.forward(x);

        // 6. restore the original order (HF: argsort(window_index))
        if (windowIndex != null) {
            merged = restoreWindowOrder(merged, windowIndex);
        }
        return merged;
    }

    private boolean isFullAttn(int layerIdx) {
        for (int idx : fullattBlockIndexes) {
            if (idx == layerIdx) return true;
        }
        return false;
    }

    // ========================================================================
    // Axial RoPE (vision)
    // ========================================================================

    /**
     * Build the axial 2-D RoPE table for one image.
     *
     * <p>Mirrors HF {@code Qwen2_5_VisionTransformerPretrainedModel.rot_pos_emb}:
     * <pre>{@code
     *   hpos_ids = arange(h).unsqueeze(1).expand(-1, w)
     *   hpos_ids = hpos_ids.reshape(h//m, m, w//m, m).permute(0, 2, 1, 3).flatten()
     *   wpos_ids = arange(w).unsqueeze(0).expand(h, -1)
     *   wpos_ids = wpos_ids.reshape(h//m, m, w//m, m).permute(0, 2, 1, 3).flatten()
     *   pos_ids  = stack([hpos_ids, wpos_ids], -1).repeat(t, 1)
     *   rotary_pos_emb = self.rotary_pos_emb(max_grid)[pos_ids].flatten(1)
     * }</pre>
     *
     * <p>So the table has {@code 2 * (headDim/2 / 2)} = {@code headDim/2}
     * columns: the H coordinate frequencies followed by the W coordinate
     * frequencies.  The attention then duplicates the table to reach
     * {@code headDim}.
     *
     * @return {@code [seqLen, headDim/2]} — the raw frequency table
     */
    private Tensor rotaryPositionEmbedding(int t, int h, int w, int D) {
        int m = spatialMergeSize;
        int lmh = h / m;         // merged-grid height
        int lmw = w / m;         // merged-grid width
        long seq = (long) t * h * w;

        // Per-patch (h, w) coordinates in merge-block-major order.
        int[] hPos = new int[h * w];
        int[] wPos = new int[h * w];
        for (int bh = 0; bh < lmh; bh++) {
            for (int bw = 0; bw < lmw; bw++) {
                for (int ih = 0; ih < m; ih++) {
                    for (int iw = 0; iw < m; iw++) {
                        int idx = (bh * lmw + bw) * m * m + ih * m + iw;
                        hPos[idx] = bh * m + ih;
                        wPos[idx] = bw * m + iw;
                    }
                }
            }
        }

        // HF: Qwen2_5_VisionRotaryEmbedding(head_dim // 2)
        //   inv_freq = 1 / (theta ** (arange(0, dim, 2) / dim)),  dim = head_dim // 2
        // → head_dim/4 frequencies per axis.
        int headDim = D / numHeads;
        int dim = headDim / 2;
        int perAxis = (dim + 1) / 2;      // ceil(dim/2) = headDim/4
        double[] invFreq = new double[perAxis];
        for (int i = 0; i < perAxis; i++) {
            invFreq[i] = 1.0 / Math.pow(ropeTheta, (2.0 * i) / (double) dim);
        }

        // table[i] = [ hPos[i]*invFreq (perAxis) , wPos[i]*invFreq (perAxis) ]
        int tableCols = perAxis * 2;
        double[] table = new double[(int) seq * tableCols];
        for (int i = 0; i < seq; i++) {
            int p = i % (h * w);
            for (int j = 0; j < perAxis; j++) {
                table[i * tableCols + j] = hPos[p] * invFreq[j];
                table[i * tableCols + perAxis + j] = wPos[p] * invFreq[j];
            }
        }
        // The table must live on the same device as the activations — the MPS
        // backend rejects binary ops between a CPU and a device tensor.
        org.bytedeco.pytorch.Device dev = deviceOf();
        Tensor out = org.bytedeco.pytorch.global.torch.tensor(table,
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float))
                .reshape(seq, tableCols);
        if (dev != null) {
            out = org.bytedeco.pytorch.llm.transformers.utils.T.to(out, dev);
        }
        return out;
    }

    // ========================================================================
    // Window attention
    // ========================================================================

    /** Result of the window partitioning. */
    private static final class WindowPlan {
        /** Reordering permutation over <b>merged</b> tokens (length = numMerged). */
        final int[] index;
        /** Cumulative sequence lengths of the windows, in patch units. */
        final long[] cuSeqlens;
        WindowPlan(int[] index, long[] cuSeqlens) {
            this.index = index;
            this.cuSeqlens = cuSeqlens;
        }
    }

    /**
     * Build the window partition for one image.
     *
     * <p>Mirrors HF {@code get_window_index}: the merged grid is padded to a
     * multiple of the window size, split into {@code vitWindow × vitWindow}
     * windows, and the merge units are reordered so that each window forms a
     * contiguous block.
     *
     * <p>Note the HF quirk: {@code pad = vitWindow - grid % vitWindow} always
     * adds a full window when the grid is an exact multiple — this is
     * reproduced faithfully because it changes the window boundaries.
     */
    private WindowPlan buildWindowPlan(int t, int h, int w) {
        int m = spatialMergeSize;
        int unit = m * m;
        int lmh = h / m;
        int lmw = w / m;
        int vitWindow = Math.max(1, windowSize / m / patchSize);

        int padH = vitWindow - lmh % vitWindow;
        int padW = vitWindow - lmw % vitWindow;
        int numWindowsH = (lmh + padH) / vitWindow;
        int numWindowsW = (lmw + padW) / vitWindow;

        int numMerged = t * lmh * lmw;
        int[] index = new int[numMerged];
        long[] raw = new long[numWindowsH * numWindowsW * t + 1];
        int cursor = 0;
        int windowId = 0;
        for (int f = 0; f < t; f++) {
            for (int wh = 0; wh < numWindowsH; wh++) {
                for (int ww = 0; ww < numWindowsW; ww++) {
                    long count = 0;
                    for (int ih = 0; ih < vitWindow; ih++) {
                        int bh = wh * vitWindow + ih;
                        if (bh >= lmh) break;
                        for (int iw = 0; iw < vitWindow; iw++) {
                            int bw = ww * vitWindow + iw;
                            if (bw >= lmw) break;
                            int mergedIdx = f * lmh * lmw + bh * lmw + bw;
                            index[cursor++] = mergedIdx;
                            count += unit;
                        }
                    }
                    raw[windowId + 1] = raw[windowId] + count;
                    windowId++;
                }
            }
        }
        // HF applies torch.unique_consecutive to the cumulative sequence lengths.
        List<Long> cu = new ArrayList<>();
        cu.add(0L);
        for (int i = 1; i <= windowId; i++) {
            if (raw[i] != cu.get(cu.size() - 1)) cu.add(raw[i]);
        }
        long[] cuSeqlens = new long[cu.size()];
        for (int i = 0; i < cu.size(); i++) cuSeqlens[i] = cu.get(i);
        return new WindowPlan(index, cuSeqlens);
    }

    /**
     * Reorder the rows of {@code x} according to {@code windowIndex}.
     *
     * <p>{@code x} is {@code [seqLen, D]} in merge-block-major patch order and
     * {@code windowIndex} permutes the <b>merge units</b>.  Each merge unit
     * covers {@code unit} consecutive patches, so the permutation is expanded to
     * patch granularity.
     */
    private static Tensor reorderByWindow(Tensor x, int[] windowIndex, int unit) {
        long seq = x.size(0);
        long[] idx = new long[(int) seq];
        int k = 0;
        for (int mergedIdx : windowIndex) {
            for (int u = 0; u < unit && k < idx.length; u++) {
                idx[k++] = (long) mergedIdx * unit + u;
            }
        }
        while (k < idx.length) idx[k++] = k;
        // The index tensor must live on the same device as the data — the MPS
        // backend raises "Passed CPU tensor to MPS op" otherwise.
        Tensor indexT = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                org.bytedeco.pytorch.global.torch.tensor(idx), x.device());
        return org.bytedeco.pytorch.global.torch.index_select(x, 0, indexT);
    }

    /**
     * Restore the original order after the merger — HF
     * {@code hidden_states[torch.argsort(window_index), :]}.
     *
     * <p>At this point the sequence holds <b>merged</b> tokens, so the
     * permutation is applied at merge-unit granularity.
     */
    private static Tensor restoreWindowOrder(Tensor merged, int[] windowIndex) {
        long n = merged.size(0);
        long[] inverse = new long[(int) n];
        for (int i = 0; i < windowIndex.length && i < n; i++) {
            inverse[windowIndex[i]] = i;
        }
        for (int i = windowIndex.length; i < n; i++) inverse[i] = i;
        // Same-device index tensor (see reorderByWindow).
        Tensor indexT = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                org.bytedeco.pytorch.global.torch.tensor(inverse), merged.device());
        return org.bytedeco.pytorch.global.torch.index_select(merged, 0, indexT);
    }

    // ========================================================================
    // Merger
    // ========================================================================

    /**
     * Patch-embed container so that the parameter names match HF exactly
     * ({@code visual.patch_embed.proj.weight} / {@code visual.patch_embed.projection.weight}).
     */
    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class PatchEmbedImpl extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public Module proj;

        public PatchEmbedImpl(String name) { super(name); }

        @Override
        public Tensor forward(Tensor x) {
            return proj.forward(x);
        }
    }

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class MergerImpl extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public RMSNorm norm;   // Qwen3-VL
        public RMSNorm lnQ;    // Qwen2-VL / Qwen2.5-VL
        public LinearImpl fc1;       // Qwen3-VL
        public LinearImpl fc2;       // Qwen3-VL
        public LinearImpl mlp0;      // Qwen2-VL "mlp/0"
        public LinearImpl mlp2;      // Qwen2-VL "mlp/2"

        public MergerImpl(String name) { super(name); }

        @Override
        public Tensor forward(Tensor x) {
            if (mergerIsQwen3()) {
                // HF: self.mlp(self.norm(x).view(-1, self.hidden_size))
                Tensor h = norm.forward(x);
                h = h.reshape(-1, fc1.weight().size(1));
                h = gelu(fc1.forward(h));
                return fc2.forward(h);
            }
            // HF (Qwen2_5_VLPatchMerger):
            //   x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
            // where self.hidden_size = context_dim * spatial_merge_size².
            //
            // ln_q is an RMSNorm over the *context* dim (1280), applied to every
            // patch independently; the reshape then groups m² consecutive patches
            // into one merged token.
            Tensor h = lnQ.forward(x);
            h = h.reshape(-1, mlp0.weight().size(1));
            h = gelu(mlp0.forward(h));
            return mlp2.forward(h);
        }

        private boolean mergerIsQwen3() {
            return norm != null && fc1 != null && fc2 != null;
        }
    }

    // ========================================================================
    // Blocks
    // ========================================================================

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class VisionBlock extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final RMSNorm norm1;
        public final Attention attn;
        public final RMSNorm norm2;
        public final VisionMlp mlp;

        public VisionBlock(int hidden, int heads, int intermediate, double eps) {
            this(hidden, heads, intermediate, eps, BlockMlp.SWIGLU);
        }

        public VisionBlock(int hidden, int heads, int intermediate, double eps, BlockMlp mlpKind) {
            super("VisionBlock");
            this.norm1 = register_module("norm1", new RMSNorm(hidden, eps));
            this.attn = register_module("attn", new Attention(hidden, heads));
            this.norm2 = register_module("norm2", new RMSNorm(hidden, eps));
            this.mlp = register_module("mlp",
                    new VisionMlp(hidden, intermediate,
                            mlpKind == null ? BlockMlp.SWIGLU : mlpKind));
        }

        /**
         * Forward.
         *
         * @param x          [1, seqLen, D]
         * @param ropeTable  [1, seqLen, headDim/2] axial-RoPE frequency table
         * @param cuSeqlens  cumulative window boundaries, or {@code null} for full
         *                   attention over the whole sequence
         */
        public Tensor forwardWithRope(Tensor x, Tensor ropeTable, long[] cuSeqlens) {
            Tensor a = attn.forwardWithRope(norm1.forward(x), ropeTable, cuSeqlens);
            x = x.add(a);
            Tensor m = mlp.forward(norm2.forward(x));
            return x.add(m);
        }

        @Override
        public Tensor forward(Tensor x) {
            return forwardWithRope(x, null, null);
        }
    }

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class Attention extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final LinearImpl qkv;
        public final LinearImpl proj;
        private final int heads;
        private final int headDim;

        public Attention(int hidden, int heads) {
            super("Attention");
            this.heads = heads > 0 ? heads : 16;
            this.headDim = hidden / this.heads;
            this.qkv = register_module("qkv",
                    new LinearImpl(new LinearOptions(hidden, 3L * hidden).bias(true)));
            this.proj = register_module("proj",
                    new LinearImpl(new LinearOptions(hidden, hidden).bias(true)));
        }

        /**
         * Vision attention with axial RoPE and optional window partitioning.
         *
         * @param x          [1, seqLen, D]
         * @param ropeTable  [1, seqLen, headDim/2] frequency table, or {@code null}
         * @param cuSeqlens  window boundaries, or {@code null} for full attention
         */
        public Tensor forwardWithRope(Tensor x, Tensor ropeTable, long[] cuSeqlens) {
            long B = x.size(0);
            long N = x.size(1);
            long C = x.size(2);
            Tensor mixed = qkv.forward(x);
            Tensor qkvT = mixed.reshape(B, N, 3, heads, headDim).permute(2, 0, 3, 1, 4);
            Tensor q = qkvT.select(0, 0);
            Tensor k = qkvT.select(0, 1);
            Tensor v = qkvT.select(0, 2);

            if (ropeTable != null && ropeTable.defined()) {
                // HF: emb = cat((rotary_pos_emb, rotary_pos_emb), dim=-1) → [T, headDim]
                Tensor emb = cat(new TensorVector(ropeTable, ropeTable), 2);   // [B,T,headDim]
                Tensor cos = emb.cos().unsqueeze(1);                          // [B,1,T,headDim]
                Tensor sin = emb.sin().unsqueeze(1);
                // HF computes the rotation in fp32 and casts back.
                Tensor qf = q.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
                Tensor kf = k.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
                Tensor[] rot = ModelingRope.applyWithCosSin(qf, kf,
                        cos.to(org.bytedeco.pytorch.global.torch.ScalarType.Float),
                        sin.to(org.bytedeco.pytorch.global.torch.ScalarType.Float));
                q = rot[0].to(q.scalar_type());
                k = rot[1].to(k.scalar_type());
            }

            double scale = 1.0 / Math.sqrt(headDim);
            Tensor out;
            if (cuSeqlens == null || cuSeqlens.length <= 2) {
                out = attentionFull(q, k, v, scale);
            } else {
                out = attentionWindowed(q, k, v, scale, cuSeqlens);
            }
            out = out.transpose(1, 2).contiguous().reshape(B, N, C);
            return proj.forward(out);
        }

        @Override
        public Tensor forward(Tensor x) {
            return forwardWithRope(x, null, null);
        }

        /** Full (non-windowed) attention over the whole sequence. */
        private static Tensor attentionFull(Tensor q, Tensor k, Tensor v, double scale) {
            Tensor attn = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
            attn = softmax(attn, -1L);
            return matmul(attn, v);
        }

        /**
         * Windowed attention: each window only attends to itself.
         *
         * <p>The windows are contiguous slices of the (already reordered) token
         * sequence, so the attention is computed block by block and the results
         * are concatenated back.
         */
        private static Tensor attentionWindowed(Tensor q, Tensor k, Tensor v, double scale, long[] cuSeqlens) {
            List<Tensor> outs = new ArrayList<>();
            for (int w = 0; w < cuSeqlens.length - 1; w++) {
                long start = cuSeqlens[w];
                long end = cuSeqlens[w + 1];
                if (end <= start) continue;
                Tensor qw = q.narrow(2, start, end - start);
                Tensor kw = k.narrow(2, start, end - start);
                Tensor vw = v.narrow(2, start, end - start);
                Tensor attn = matmul(qw, kw.transpose(-2, -1)).mul(new Scalar(scale));
                attn = softmax(attn, -1L);
                outs.add(matmul(attn, vw));
            }
            if (outs.isEmpty()) {
                return org.bytedeco.pytorch.global.torch.zeros_like(q);
            }
            if (outs.size() == 1) return outs.get(0);
            return cat(new TensorVector(outs.toArray(new Tensor[0])), 2);
        }
    }

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class VisionMlp extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        /** SwiGLU variant (Qwen2-VL / Qwen2.5-VL). */
        public final LinearImpl gateProj;
        public final LinearImpl upProj;
        public final LinearImpl downProj;
        /** GELU variant (Qwen3-VL). */
        public final LinearImpl fc1;
        public final LinearImpl fc2;

        public VisionMlp(int hidden, int intermediate, BlockMlp kind) {
            super("VisionMlp");
            if (kind == BlockMlp.GELU_FC) {
                this.gateProj = null;
                this.upProj = null;
                this.downProj = null;
                this.fc1 = register_module("linear_fc1",
                        new LinearImpl(new LinearOptions(hidden, intermediate).bias(true)));
                this.fc2 = register_module("linear_fc2",
                        new LinearImpl(new LinearOptions(intermediate, hidden).bias(true)));
            } else {
                this.gateProj = register_module("gate_proj",
                        new LinearImpl(new LinearOptions(hidden, intermediate).bias(true)));
                this.upProj = register_module("up_proj",
                        new LinearImpl(new LinearOptions(hidden, intermediate).bias(true)));
                this.downProj = register_module("down_proj",
                        new LinearImpl(new LinearOptions(intermediate, hidden).bias(true)));
                this.fc1 = null;
                this.fc2 = null;
            }
        }

        @Override
        public Tensor forward(Tensor x) {
            if (fc1 != null) {
                return fc2.forward(gelu(fc1.forward(x)));
            }
            return downProj.forward(silu(gateProj.forward(x)).mul(upProj.forward(x)));
        }
    }

    // ========================================================================
    // Grid helpers
    // ========================================================================

    /**
     * Compute the HF {@code grid_thw} for a single image of the given pixel size.
     *
     * @return {@code int[]{t, h, w}} in patch units (before the spatial merge)
     */
    public int[] gridFor(int height, int width) {
        int h = (int) Math.ceil(height / (double) patchSize);
        int w = (int) Math.ceil(width / (double) patchSize);
        return new int[]{1, h, w};
    }

    /**
     * Number of <b>merged</b> visual tokens produced for an image of the given
     * pixel size — this is exactly the number of {@code <|image_pad|>} slots
     * the processor must expand the placeholder into.
     */
    public int numVisualTokens(int height, int width) {
        int[] g = gridFor(height, width);
        int m = spatialMergeSize;
        int h = (int) Math.ceil(g[1] / (double) m);
        int w = (int) Math.ceil(g[2] / (double) m);
        return g[0] * h * w;
    }
}
