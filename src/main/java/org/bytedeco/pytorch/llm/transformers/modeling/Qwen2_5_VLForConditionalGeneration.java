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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionConfig;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionTower;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.cat;
import static org.bytedeco.pytorch.global.torch.zeros;
import static org.bytedeco.pytorch.global.torch.zeros_like;

/**
 * Qwen2.5-VL conditional generation: ViT + patch merger + mRoPE Qwen2 LM.
 *
 * <p>Faithful port of HF {@code transformers.models.qwen2_5_vl.modeling_qwen2_5_vl}:
 * <ul>
 *   <li>{@code visual} — {@link QwenVisionTower} (Conv3d patch embed, windowed
 *       axial-RoPE attention, SwiGLU blocks, {@code ln_q + mlp.0/mlp.2} merger);</li>
 *   <li>{@code model} — {@link Qwen2ForCausalLM.Qwen2Model} with 3-D mRoPE
 *       (temporal / height / width position ids);</li>
 *   <li>Vision features are scattered back into the text embedding sequence at
 *       the {@code image_token_id} / {@code video_token_id} positions.</li>
 * </ul>
 *
 * <p>Special-token ids come from the checkpoint config:
 * {@code vision_start=151652}, {@code vision_end=151653},
 * {@code image_token=151655}, {@code video_token=151656}.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class Qwen2_5_VLForConditionalGeneration extends Module {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** HF {@code Qwen2_5_VLConfig.rope_scaling.mrope_section}. */
    public static final int[] MROPE_SECTION = {16, 24, 24};

    private final PretrainedConfig config;
    private final QwenVisionTower visual;
    private final Qwen2ForCausalLM.Qwen2Model languageModel;
    private final Qwen2ForCausalLM lm;

    private final int imageTokenId;
    private final int videoTokenId;
    private final int visionStartTokenId;
    private final int visionEndTokenId;
    private final int spatialMergeSize;
    private final int temporalPatchSize;
    private final int patchSize;
    private final int tokensPerSecond;
    /** The device the model's weights live on (MPS / CUDA / CPU). */
    private Device device;

    public Qwen2_5_VLForConditionalGeneration(PretrainedConfig config) {
        super("Qwen2_5_VLForConditionalGeneration");
        this.config = config;

        Map<String, Object> vision = visionSection(config);
        this.imageTokenId = intOf(config.extra(), "image_token_id", 151655);
        this.videoTokenId = intOf(config.extra(), "video_token_id", 151656);
        this.visionStartTokenId = intOf(config.extra(), "vision_start_token_id", 151652);
        this.visionEndTokenId = intOf(config.extra(), "vision_end_token_id", 151653);
        this.spatialMergeSize = intOf(vision, "spatial_merge_size", 2);
        this.temporalPatchSize = intOf(vision, "temporal_patch_size", 2);
        this.patchSize = intOf(vision, "patch_size", 14);
        this.tokensPerSecond = intOf(vision, "tokens_per_second", 2);

        int vHidden = intOf(vision, "hidden_size", 1280);
        int vDepth = intOf(vision, "depth", 32);
        int vHeads = intOf(vision, "num_heads", 16);
        int vInter = intOf(vision, "intermediate_size", 3420);
        int vOut = intOf(vision, "out_hidden_size", config.hiddenSize());
        int vWindow = intOf(vision, "window_size", 112);
        int[] fullAttn = intArrayOf(vision, "fullatt_block_indexes",
                new int[]{7, 15, 23, 31});
        double eps = config.rmsNormEps();

        this.visual = register_module("visual", new QwenVisionTower(
                QwenVisionTower.PatchEmbed.CONV3D_PROJ,
                QwenVisionTower.Merger.QWEN2,
                QwenVisionTower.BlockMlp.SWIGLU,
                vHidden, vHeads, vDepth,
                patchSize, temporalPatchSize,
                spatialMergeSize, vOut,
                vInter, 0, eps,
                vWindow, fullAttn, 10000.0));

        this.lm = register_module("lm", Qwen2ForCausalLM.fromConfig(config));
        this.languageModel = this.lm.model();

        // ---- mRoPE section (Qwen2.5-VL uses 3-axis mRoPE) ----
        //
        // HF reads `rope_scaling.mrope_section` from the config and hands it
        // to the attention so the head dimension can be split into the
        // temporal / height / width chunks. Without it the attention falls
        // back to plain 1-D RoPE, which silently degrades the spatial
        // grounding of the vision tokens.
        int[] mrope = mropeSection(config);
        for (Qwen2ForCausalLM.Qwen2DecoderLayer layer : languageModel.layers) {
            layer.self_attn.setMropeSection(mrope);
        }
    }

    /**
     * Extract {@code rope_scaling.mrope_section} from the config.
     *
     * @return the three per-axis chunk sizes, or {@code null} for plain RoPE
     */
    @SuppressWarnings("unchecked")
    static int[] mropeSection(PretrainedConfig config) {
        Map<String, Object> scaling = config.ropeScaling();
        if (scaling == null) return null;
        Object type = scaling.get("type");
        if (type != null && !"mrope".equals(String.valueOf(type))) return null;
        Object section = scaling.get("mrope_section");
        if (!(section instanceof List)) return null;
        List<?> l = (List<?>) section;
        if (l.size() != 3) return null;
        int[] out = new int[3];
        for (int i = 0; i < 3; i++) out[i] = ((Number) l.get(i)).intValue();
        return out;
    }

    // =====================================================================
    // Constructors / loaders
    // =====================================================================

    public static Qwen2_5_VLForConditionalGeneration fromConfig(PretrainedConfig config) {
        return new Qwen2_5_VLForConditionalGeneration(config);
    }

    /**
     * Build the model and bind the real safetensors weights from {@code dir},
     * streaming each shard <b>directly onto the accelerator</b>.
     *
     * <p>The checkpoint uses the HF key layout
     * ({@code visual.*}, {@code model.layers.*}, {@code model.embed_tokens.weight}),
     * which matches the module hierarchy declared here, so the binding is
     * identity apart from the tied {@code lm_head.weight}.
     *
     * <p><b>Why device-direct matters.</b>  A 3B bf16 checkpoint is ~7.5 GB.
     * Loading it through the CPU path holds the whole model in host RAM
     * <i>and</i> keeps the module's CPU placeholders alive — a 2x peak that
     * OOMs a 16 GB Mac. The device-direct path frees each shard's CPU
     * staging copy as soon as it is bound, keeping the peak at ~1x model
     * and putting every subsequent forward on the GPU/Metal.
     *
     * @param device target device ({@code null} → CPU)
     */
    public static Qwen2_5_VLForConditionalGeneration load(Path dir,
                                                           org.bytedeco.pytorch.Device device)
            throws IOException {
        // The checkpoint is bf16. The module's *placeholder* parameters are
        // created with torch's default dtype (fp32), which for a 3B model means
        // ~12 GB of CPU placeholders on top of the ~7.5 GB bf16 weights — an
        // instant OOM on a 16 GB machine. Switching the default dtype to bf16
        // before construction makes the placeholders bf16 too, so the peak
        // stays at ~1x model instead of 2x.
        setDefaultDtypeToBf16();
        PretrainedConfig config = PretrainedConfig.fromFile(dir.resolve("config.json"));
        Qwen2_5_VLForConditionalGeneration model = new Qwen2_5_VLForConditionalGeneration(config);
        model.device = device;
        WeightLoader.LoadReport report =
                WeightLoader.loadAndBind(model, dir, WeightMap.identity(),
                        WeightLoader.BindMode.CAST, false, false,
                        // The checkpoint ties lm_head to embed_tokens, so
                        // "lm.lm_head.weight" is legitimately absent.
                        java.util.Set.of("lm.lm_head.weight", "lm_head.weight"),
                        device);
        if (config.tieWordEmbeddings()) {
            model.lm.retieWordEmbeddings();
        }
        System.out.println("[Qwen2_5_VL] matched=" + report.matched.size()
                + " missing=" + report.missing.size()
                + " unexpected=" + report.unexpected.size()
                + " shapeMismatch=" + report.shapeMismatch.size()
                + " device=" + (device == null ? "cpu" : device.toString()));
        if (!report.missing.isEmpty()) {
            System.out.println("[Qwen2_5_VL] missing sample: "
                    + report.missing.subList(0, Math.min(10, report.missing.size())));
        }
        if (!report.shapeMismatch.isEmpty()) {
            System.out.println("[Qwen2_5_VL] shape mismatch: " + report.shapeMismatch);
        }
        return model;
    }

    /** Set torch's default dtype to bfloat16 (the checkpoint's dtype). */
    public static void setDefaultDtypeToBf16() {
        try {
            org.bytedeco.pytorch.global.torch.set_default_dtype(
                    org.bytedeco.pytorch.TypeMeta.fromScalarType(
                            org.bytedeco.pytorch.global.torch.ScalarType.BFloat16));
        } catch (Throwable ignored) {
            // Older builds may lack bfloat16 — fall back to fp16.
            try {
                org.bytedeco.pytorch.global.torch.set_default_dtype(
                        org.bytedeco.pytorch.TypeMeta.fromScalarType(
                                org.bytedeco.pytorch.global.torch.ScalarType.Half));
            } catch (Throwable ignored2) {
                // keep the default
            }
        }
    }

    /**
     * Build the model and bind the weights from {@code dir} on the best
     * available accelerator (CUDA → MPS → CPU).
     */
    public static Qwen2_5_VLForConditionalGeneration load(Path dir) throws IOException {
        return load(dir, bestDevice());
    }

    /**
     * Pick the best available accelerator: CUDA, then MPS, then CPU.
     */
    public static org.bytedeco.pytorch.Device bestDevice() {
        try {
            if (org.bytedeco.pytorch.global.torch.cuda_is_available()) {
                return new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.DeviceType.CUDA);
            }
        } catch (Throwable ignored) {
            // fall through
        }
        try {
            if (org.bytedeco.pytorch.global.torch.hasMPS()) {
                return new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.DeviceType.MPS);
            }
        } catch (Throwable ignored) {
            // fall through
        }
        return new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.DeviceType.CPU);
    }

    // =====================================================================
    // Accessors
    // =====================================================================

    public PretrainedConfig config() { return config; }
    public QwenVisionTower visual() { return visual; }
    public Qwen2ForCausalLM.Qwen2Model languageModel() { return languageModel; }
    public Qwen2ForCausalLM lm() { return lm; }
    public int imageTokenId() { return imageTokenId; }
    public int videoTokenId() { return videoTokenId; }
    public int visionStartTokenId() { return visionStartTokenId; }
    public int visionEndTokenId() { return visionEndTokenId; }
    public int spatialMergeSize() { return spatialMergeSize; }

    /**
     * The named parameters of the whole model.
     *
     * <p>Exposed so the freeze policy can decide per-parameter whether the
     * gradient flows — the vision tower, the projector and the language model
     * live in the same flat namespace here.</p>
     */
    public java.util.Map<String, org.bytedeco.pytorch.Tensor> namedParameterMap() {
        java.util.Map<String, org.bytedeco.pytorch.Tensor> out = new java.util.LinkedHashMap<>();
        try {
            org.bytedeco.pytorch.StringTensorDict named = named_parameters(true);
            if (named == null) return out;
            org.bytedeco.pytorch.StringVector keys = named.keys();
            org.bytedeco.pytorch.TensorVector values = named.values();
            for (long i = 0; i < keys.size(); i++) {
                out.put(keys.get(i).getString(), values.get(i));
            }
        } catch (Throwable ignored) {
            // The binding may not expose named_parameters on every build.
        }
        return out;
    }

    /**
     * Applies the vision freeze policy.
     *
     * <p>This is the Java counterpart of LLaMA-Factory's
     * {@code freeze_vision_tower} / {@code freeze_multi_modal_projector}.
     * Upstream, both flags are consumed by the trainer setup: the ViT is put
     * into eval mode and its parameters get {@code requires_grad=False},
     * while the projector keeps training.</p>
     *
     * <p><b>Why the distinction matters.</b> The projector is the only part of
     * the visual path that is task-specific: it maps the ViT features into the
     * language model's embedding space. Freezing it while training on a new
     * document distribution is the classic "the model sees the image but
     * cannot use it" failure. Freezing the ViT, on the other hand, is a
     * deliberate trade: the ViT's features are already good, and freezing it
     * halves the activation memory of a 3B model on a single card.</p>
     *
     * @param freezeVisionTower        freeze the ViT (blocks + patch embed)
     * @param freezeMultiModalProjector freeze the merger (the projector)
     * @return the number of parameters left trainable
     */
    public int applyVisionFreezePolicy(boolean freezeVisionTower,
                                        boolean freezeMultiModalProjector) {
        java.util.Map<String, org.bytedeco.pytorch.Tensor> named = namedParameterMap();
        if (named.isEmpty()) {
            // Fall back to the structural freeze when the named view is
            // unavailable — better a coarse freeze than a silent no-op.
            if (freezeVisionTower) {
                setRequiresGrad(visual, false);
            }
            if (freezeMultiModalProjector) {
                setRequiresGrad(visual.mergerModule(), false);
            }
            return 0;
        }
        int trainable = 0;
        for (java.util.Map.Entry<String, org.bytedeco.pytorch.Tensor> e : named.entrySet()) {
            String key = e.getKey();
            org.bytedeco.pytorch.Tensor p = e.getValue();
            if (p == null || !p.defined()) continue;
            boolean isVision = key.startsWith("visual.")
                    || key.startsWith("visual/") || key.contains(".visual.");
            boolean isProjector = key.contains("merger")
                    || key.contains("projector") || key.contains("resampler");
            boolean freeze;
            if (isProjector) {
                freeze = freezeMultiModalProjector;
            } else if (isVision) {
                freeze = freezeVisionTower;
            } else {
                freeze = false;
            }
            p.set_requires_grad(!freeze);
            if (!freeze) trainable++;
        }
        if (freezeVisionTower) {
            try {
                visual.eval();
            } catch (Throwable ignored) {
                // eval() is a nicety; the gradient switch is the real effect.
            }
        }
        return trainable;
    }

    private static void setRequiresGrad(org.bytedeco.pytorch.nn.Module m, boolean value) {
        if (m == null) return;
        try {
            org.bytedeco.pytorch.TensorVector ps = m.parameters(true);
            if (ps == null) return;
            for (int i = 0; i < ps.size(); i++) {
                org.bytedeco.pytorch.Tensor p = ps.get(i);
                if (p != null && p.defined()) p.set_requires_grad(value);
            }
        } catch (Throwable ignored) {
        }
    }

    // =====================================================================
    // Forward
    // =====================================================================

    /** Text-only forward (no vision). */
    public Tensor forward(Tensor inputIds) {
        return lm.forward(inputIds);
    }

    /**
     * Multimodal forward.
     *
     * @param inputIds    [B, T] token ids, containing {@code imageTokenId} /
     *                    {@code videoTokenId} placeholders
     * @param pixelValues [numPatches, C, tPatch, p, p] or {@code null}
     * @param gridTHW     [numImages, 3] (t, h, w) patch grid, or {@code null}
     * @param positionIds [3, B, T] mRoPE position ids, or {@code null} (auto)
     */
    public Tensor forward(Tensor inputIds, Tensor pixelValues, Tensor gridTHW, Tensor positionIds) {
        if (pixelValues == null || !pixelValues.defined()) {
            return lm.forward(inputIds);
        }
        // --- vision path ---
        Tensor visionFeatures = visual.forward(pixelValues, gridTHW);   // [nVisTokens, outHidden]
        return forwardWithVision(inputIds, visionFeatures, gridTHW, positionIds);
    }

    /**
     * Multimodal forward with <b>precomputed</b> vision features.
     *
     * <p>This is the path the high-throughput engine uses: the ViT + merger
     * output is computed once per image and cached (keyed by image content),
     * then reused across requests and across decode steps. Running the ViT
     * inside every decode step would multiply the prefill cost by the number
     * of generated tokens — a 10x slowdown on a 10-token answer.</p>
     *
     * @param visionFeatures [nVisTokens, outHidden] — one row per image
     *                        placeholder, in batch-major order
     */
    public Tensor forwardWithVision(Tensor inputIds, Tensor visionFeatures,
                                    Tensor gridTHW, Tensor positionIds) {
        if (visionFeatures == null || !visionFeatures.defined()) {
            return lm.forward(inputIds);
        }
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        Tensor merged = embedAndScatter(ids, visionFeatures);
        Tensor pos = positionIdsFor(ids, gridTHW, merged.device(), 0L);
        Tensor[] cs = ModelingRope.mropeCosSin(pos, config.ropeTheta(),
                config.hiddenSize() / config.numAttentionHeads());
        Tensor hidden = languageModel.forwardEmbeddings(merged, cs[0], cs[1]);
        return applyHead(hidden);
    }

    /**
     * <b>mRoPE + KV cache</b> 的多模态前向 —— 高吞吐推理的核心路径。
     *
     * <p>与 {@link #forwardWithVision} 的区别：本方法<b>复用历史 K/V</b>，
     * 所以解码步只算 1 个 token 而不是整条序列。这是把多模态请求从
     * O(T²) 降到 O(T) 的关键。</p>
     *
     * @param inputIds      [B, T] 本步的 token ids（prefill 时是完整 prompt，
     *                      decode 时只有新生成的 token）
     * @param visionFeatures [nVisTokens, hidden] 视觉特征，可为 null（纯文本解码）
     * @param gridTHW       [numImages, 3]，可为 null
     * @param positionIds   [3, B, T]，可为 null（自动生成）
     * @param pastKs        每层历史 K，可为 null
     * @param pastVs        每层历史 V，可为 null
     * @return {logits [B,T,V], newKs[], newVs[]}
     */
    public Object[] forwardWithVisionCached(Tensor inputIds, Tensor visionFeatures,
                                            Tensor gridTHW, Tensor positionIds,
                                            Tensor[] pastKs, Tensor[] pastVs,
                                            long textOffset) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;

        Tensor embeds;
        if (visionFeatures != null && visionFeatures.defined()) {
            embeds = embedAndScatter(ids, visionFeatures);
        } else {
            embeds = languageModel.embed_tokens.forward(ids);
        }

        Tensor pos = positionIdsFor(ids, gridTHW, embeds.device(), textOffset);
        Tensor[] cs = ModelingRope.mropeCosSin(pos, config.ropeTheta(),
                config.hiddenSize() / config.numAttentionHeads());

        CachedForwardResult res =
                languageModel.forwardCachedWithMrope(embeds, cs[0], cs[1], pastKs, pastVs);
        Tensor logits = applyHead(res.hidden());
        return new Object[]{logits, res.newKs, res.newVs};
    }

    /**
     * <b>连续批处理</b> 的批量多模态前向。
     *
     * <p>一次前向处理 batch 内所有在途请求 —— prefill 行与 decode 行混合，
     * 每行有自己的 token 数、自己的 RoPE 起始位置、自己的历史 KV 长度。</p>
     *
     * <p>变长 mask 与逐行 RoPE 由 {@code PagedAttention} / {@code applyMrope}
     * 负责：</p>
     * <ul>
     *   <li>历史 KV 已按 {@code maxPast} 右padding，padding 部分被 mask 屏蔽；</li>
     *   <li>每行的 position ids 由 {@code buildPositionIds} 按行生成，
     *       所以 prefill 行（可能含视觉 token）与 decode 行（纯文本）
     *       可以共存于同一个 batch。</li>
     * </ul>
     *
     * @param inputIds      [B, T] 每行的 token（左对齐，右边是 padding）
     * @param visionFeatures 视觉特征，可为 null
     * @param gridTHW       [numImages, 3]，可为 null
     * @param rowOffsets    每行的 RoPE 起始位置（= 已缓存的 token 数）
     * @param pastKs        每层的历史 K [B, H, maxPast, D]，可为 null
     * @param pastVs        每层的历史 V
     * @return {logits [B,T,V], newKs[], newVs[]}
     */
    public Object[] forwardBatchWithVision(Tensor inputIds, Tensor visionFeatures,
                                           Tensor gridTHW, long[] rowOffsets,
                                           Tensor[] pastKs, Tensor[] pastVs) {
        return forwardBatchWithVision(inputIds, visionFeatures, gridTHW, rowOffsets,
                pastKs, pastVs, null);
    }

    /**
     * 连续批处理的批量多模态前向（带变长历史）。
     *
     * <p>与 6 参版本相比，这个重载只计算<b>每行最后一个位置</b>的 logits ——
     * 因为采样只需要那一行（prefill 行的最后一个 prompt token，或 decode 行的
     * 唯一 token）。</p>
     *
     * <p>这一步的收益很大：logits 的形状是 {@code [B, V]} 而不是
     * {@code [B, T, V]}。词表有 151 936 项，B=8、T=64 时前者是 4.8 MB，
     * 后者是 311 MB。</p>
     *
     * @param pastLens  每行的历史长度（= 该行已缓存的 token 数），可为 null（等长）
     * @param rowLastPos 每行取哪个位置的 logits，长度 B
     * @return {logits [B,V], newKs[], newVs[]}
     */
    public Object[] forwardBatchWithVision(Tensor inputIds, Tensor visionFeatures,
                                           Tensor gridTHW, long[] rowOffsets,
                                           Tensor[] pastKs, Tensor[] pastVs,
                                           long[] pastLens, int[] rowLastPos) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long B = ids.size(0);

        // ---- embeddings ----
        Tensor embeds;
        if (visionFeatures != null && visionFeatures.defined()) {
            embeds = embedAndScatter(ids, visionFeatures);
        } else {
            embeds = languageModel.embed_tokens.forward(moveIdsToWeightDevice(ids));
        }

        // ---- per-row mRoPE position ids ----
        Tensor pos = batchPositionIds(ids, gridTHW, rowOffsets, embeds.device());

        Tensor[] cs = ModelingRope.mropeCosSin(pos, config.ropeTheta(),
                config.hiddenSize() / config.numAttentionHeads());

        // The per-row valid token counts are needed to mask the right padding.
        int[] rowLens = rowLastPos != null ? new int[(int) B] : null;
        if (rowLens != null) {
            for (int b = 0; b < B; b++) rowLens[b] = rowLastPos[b] + 1;
        }

        CachedForwardResult res =
                languageModel.forwardCachedWithMrope(embeds, cs[0], cs[1], pastKs, pastVs,
                        pastLens, rowLens);

        // ---- only the last position of each row goes through lm_head ----
        Tensor hidden = res.hidden();          // [B, T, C]
        Tensor[] rows = new Tensor[(int) B];
        for (int b = 0; b < B; b++) {
            int p = rowLastPos != null && rowLastPos.length > b ? rowLastPos[b] : 0;
            rows[b] = hidden.select(0, b).select(0, Math.max(0, p));
        }
        Tensor gathered = (Tensor) org.bytedeco.pytorch.global.torch.stack(
                new org.bytedeco.pytorch.TensorVector(rows), 0);   // [B, C]
        Tensor logits = applyHead(gathered);                       // [B, V]
        return new Object[]{logits, res.newKs, res.newVs};
    }

    /**
     * 连续批处理的批量多模态前向（带变长历史）。
     *
     * @param pastLens 每行的历史长度（= 该行已缓存的 token 数），可为 null（等长）
     */
    public Object[] forwardBatchWithVision(Tensor inputIds, Tensor visionFeatures,
                                           Tensor gridTHW, long[] rowOffsets,
                                           Tensor[] pastKs, Tensor[] pastVs,
                                           long[] pastLens) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long B = ids.size(0);
        long T = ids.size(1);

        // ---- embeddings ----
        Tensor embeds;
        if (visionFeatures != null && visionFeatures.defined()) {
            embeds = embedAndScatter(ids, visionFeatures);
        } else {
            embeds = languageModel.embed_tokens.forward(moveIdsToWeightDevice(ids));
        }

        // ---- per-row mRoPE position ids ----
        //
        // Each row has its own position offset, so the table is built row by
        // row and stacked into [3, B, T].
        Tensor pos = batchPositionIds(ids, gridTHW, rowOffsets, embeds.device());

        Tensor[] cs = ModelingRope.mropeCosSin(pos, config.ropeTheta(),
                config.hiddenSize() / config.numAttentionHeads());

        CachedForwardResult res =
                languageModel.forwardCachedWithMrope(embeds, cs[0], cs[1], pastKs, pastVs,
                        pastLens, null);
        Tensor logits = applyHead(res.hidden());
        return new Object[]{logits, res.newKs, res.newVs};
    }

    /**
     * Build the per-row mRoPE position ids for a batch.
     *
     * <p>Each row may have a different starting position (its own KV length),
     * so the table cannot be built with a single offset — it is built row by
     * row and stacked.</p>
     *
     * @return [3, B, T]
     */
    private Tensor batchPositionIds(Tensor ids, Tensor gridTHW, long[] rowOffsets, Device target) {
        long B = ids.size(0);
        long T = ids.size(1);

        java.util.List<Tensor> perRow = new java.util.ArrayList<>();
        for (int b = 0; b < B; b++) {
            Tensor row = ids.select(0, b).unsqueeze(0);          // [1, T]
            long off = rowOffsets != null && rowOffsets.length > b ? rowOffsets[b] : 0L;
            Tensor p = buildPositionIds(row, gridTHW, off);       // [3, 1, T]
            perRow.add(p);
        }
        Tensor stacked = (Tensor) org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(perRow.toArray(new Tensor[0])), 1);
        // cat along dim 1 → [3, B, T]
        Tensor out = stacked;
        if (!out.device().equals(target)) {
            out = org.bytedeco.pytorch.llm.transformers.utils.T.to(out, target);
        }
        return out;
    }

    /**
     * Embed the tokens and splice the vision features into the placeholder rows.
     *
     * @return the merged embeddings [B, T, hidden]
     */
    private Tensor embedAndScatter(Tensor ids, Tensor visionFeatures) {
        // ★ R1 红线：ids 必须和权重在同一个 device 上。调用方经常在 CPU 上
        //   构造 token ids（torch.tensor(long[]) 默认 CPU），而权重在 MPS/CUDA，
        //   混用会让 embedding 前向抛 "Expected all tensors to be on the same
        //   device"，在 MPS 上表现为进程直接被杀。
        Tensor idsOnDevice = moveIdsToWeightDevice(ids);
        Tensor embeds = languageModel.embed_tokens.forward(idsOnDevice); // [B, T, hidden]
        Tensor merged = scatterVision(embeds, idsOnDevice, visionFeatures);
        if (merged == null) {
            // No placeholder found — refuse to silently drop the vision signal.
            throw new IllegalStateException("Vision features produced but no image/video "
                    + "placeholder token found in input_ids");
        }
        return merged;
    }

    /**
     * Moves the token ids onto the embedding weight's device when needed.
     *
     * <p>No-op when the ids already live on the right device, so the common
     * case costs nothing.</p>
     */
    private Tensor moveIdsToWeightDevice(Tensor ids) {
        try {
            Tensor w = languageModel.embed_tokens.weight();
            if (w == null || !w.defined()) return ids;
            org.bytedeco.pytorch.Device dev = w.device();
            if (dev == null || ids.device() == null) return ids;
            if (dev.equals(ids.device())) return ids;
            return T.to(ids, dev);
        } catch (Throwable t) {
            return ids;
        }
    }

    /**
     * Resolve the mRoPE position ids and move them onto the model device.
     *
     * <p>The position ids must live on the same device as the embeddings,
     * otherwise the cos/sin table is built on the CPU and the attention
     * fails with "Expected all tensors to be on the same device".</p>
     */
    private Tensor positionIdsFor(Tensor ids, Tensor gridTHW, Device dev, long textOffset) {
        Tensor pos = buildPositionIds(ids, gridTHW, textOffset);
        if (!pos.device().equals(dev)) {
            pos = T.to(pos, dev);
        }
        return pos;
    }

    /**
     * Build the mRoPE position ids for the given token ids.
     *
     * <p>Public so that the SSD draft model can reuse the exact same position
     * logic as the target model — if the draft used different positions, its
     * distribution would not be comparable with the target's and the
     * acceptance rate would collapse.</p>
     *
     * @param ids      [B, T] token ids
     * @param gridTHW  [numImages, 3] or null
     * @return [3, B, T]
     */
    public Tensor positionIdsForTokens(Tensor ids, Tensor gridTHW) {
        return positionIdsForTokens(ids, gridTHW, 0L);
    }

    /**
     * Build the mRoPE position ids with an explicit text position offset.
     *
     * @param ids       [B, T] token ids
     * @param gridTHW   [numImages, 3] or null
     * @param textOffset the position of the first text token (the number of
     *                   tokens already in the KV cache)
     * @return [3, B, T]
     */
    public Tensor positionIdsForTokens(Tensor ids, Tensor gridTHW, long textOffset) {
        Tensor pos = buildPositionIds(ids, gridTHW, textOffset);
        // The position ids are built on the CPU (they are indexed in Java), but
        // the cos/sin table derived from them must live on the model's device —
        // otherwise the attention fails with "Expected all tensors to be on the
        // same device, but found at least two devices, mps:0 and cpu!".
        return T.to(pos, device());
    }

    /** The device the model runs on. */
    public Device device() {
        if (device == null) {
            // Fall back to the device of the first parameter we can find.
            try {
                Tensor w = languageModel.embed_tokens.weight();
                if (w != null && w.defined()) device = w.device();
            } catch (Throwable ignored) { }
        }
        return device;
    }

    /** Multimodal forward with automatic mRoPE position ids. */
    public Tensor forward(Tensor inputIds, Tensor pixelValues, Tensor gridTHW) {
        return forward(inputIds, pixelValues, gridTHW, null);
    }

    private Tensor applyHead(Tensor hidden) {
        return lm.lmHead().forward(hidden);
    }

    /**
     * Replace the embedding rows at vision placeholder positions with the
     * projected vision features.
     *
     * <p>HF does this with {@code masked_scatter}: the vision features are laid
     * out in row-major order over the placeholder positions of the batch.
     * We reproduce that semantics with an index-based gather.
     *
     * @return the merged embeddings, or {@code null} when no placeholder exists
     */
    private Tensor scatterVision(Tensor embeds, Tensor ids, Tensor visionFeatures) {
        long B = embeds.size(0);
        long seqLen = embeds.size(1);
        long hidden = embeds.size(2);

        // Collect the flat positions of the placeholders, batch-major.
        //
        // NOTE: the ids live on the accelerator (MPS/CUDA). Reading them via
        // data_ptr on a device tensor yields garbage, so pull them to the host
        // first. The array is tiny (B*T ints) compared to the model forward.
        int[] flatIds = T.toIntArray(
                ids.reshape(new long[]{B * seqLen}).to(org.bytedeco.pytorch.global.torch.ScalarType.Int).cpu());
        int nSlots = 0;
        for (int id : flatIds) {
            if (id == imageTokenId || id == videoTokenId) nSlots++;
        }
        if (nSlots == 0) return null;
        if (nSlots != visionFeatures.size(0)) {
            throw new IllegalStateException("Placeholder count " + nSlots
                    + " != vision feature count " + visionFeatures.size(0));
        }

        long[] slotPos = new long[nSlots];
        int k = 0;
        for (int i = 0; i < flatIds.length; i++) {
            long id = flatIds[i];
            if (id == imageTokenId || id == videoTokenId) slotPos[k++] = i;
        }

        // Flatten the embedding to [B*T, H] and write the vision features into
        // the placeholder rows with index_copy — the HF masked_scatter semantics
        // expressed as an explicit scatter.
        //
        // The index tensor must live on the same device as the destination,
        // otherwise index_copy raises "expected it to be on GPU".
        Tensor flat = embeds.reshape(new long[]{B * seqLen, hidden});
        Tensor index = T.to(T.tensor(slotPos), flat.device());
        Tensor source = visionFeatures.to(flat.dtype());
        if (!source.device().equals(flat.device())) {
            source = T.to(source, flat.device());
        }
        Tensor out = org.bytedeco.pytorch.global.torch.index_copy(flat, 0, index, source);
        return out.reshape(new long[]{B, seqLen, hidden});
    }

    /**
     * Build the 3-D mRoPE position ids.
     *
     * <p>Text tokens advance all three axes together. Vision tokens advance
     * the temporal axis fastest (per frame) and the spatial axes per patch
     * position inside the grid.
     */
    private Tensor buildPositionIds(Tensor ids, Tensor gridTHW, long textOffset) {
        // Accept a 1-D tensor ([T]) and promote it to [1, T]. The SSD draft
        // model feeds a single token at a time, so it passes a 1-D tensor.
        if (ids.dim() == 1) {
            ids = ids.unsqueeze(0);
        }
        long B = ids.size(0);
        long Tlen = ids.size(1);

        // Placeholder positions, in the same batch-major order used above.
        java.util.List<int[]> visionSlots = new java.util.ArrayList<>();
        int[] flatIds = T.toIntArray(
                ids.reshape(new long[]{B * Tlen}).to(org.bytedeco.pytorch.global.torch.ScalarType.Int).cpu());
        for (int i = 0; i < flatIds.length; i++) {
            int id = flatIds[i];
            if (id == imageTokenId || id == videoTokenId) {
                visionSlots.add(new int[]{(int) (i / Tlen), (int) (i % Tlen)});
            }
        }

        long[] t = new long[(int) (B * Tlen)];
        long[] h = new long[(int) (B * Tlen)];
        long[] w = new long[(int) (B * Tlen)];

        // Vision position assignment per grid image.
        int vi = 0;
        boolean gridApplied = false;
        if (gridTHW != null && gridTHW.defined() && gridTHW.dim() == 2) {
            gridApplied = true;
            long nImg = gridTHW.size(0);
            int[] gh = T.toIntArray(gridTHW.to(org.bytedeco.pytorch.global.torch.ScalarType.Int).cpu());
            for (long img = 0; img < nImg; img++) {
                int gt = gh[(int) img * 3];
                int ghh = gh[(int) img * 3 + 1];
                int gww = gh[(int) img * 3 + 2];
                long merge = spatialMergeSize;
                // One merged token covers merge×merge patches.
                long mergedH = ghh / merge;
                long mergedW = gww / merge;
                long tokensThis = gt * mergedH * mergedW;
                for (long k = 0; k < tokensThis && vi < visionSlots.size(); k++, vi++) {
                    int[] s = visionSlots.get(vi);
                    int idx = s[0] * (int) Tlen + s[1];
                    long frame = k / (mergedH * mergedW);
                    long rem = k % (mergedH * mergedW);
                    long mr = rem / mergedW;
                    long mc = rem % mergedW;
                    // HF: t_index = frame * (tokens_per_second / temporal_patch_size)
                    int st = (int) (frame * (tokensPerSecond / (double) Math.max(1, temporalPatchSize)));
                    t[idx] = st;
                    h[idx] = mr;
                    w[idx] = mc;
                }
            }
        }

        // Text positions: the cursor advances ONLY over text tokens.
        //
        // HF's `get_rope_index` assigns each text token `st_idx =
        // previous_st_idx + 1` where `previous_st_idx` counts *text* tokens
        // only. The vision tokens live in a completely separate (t, h, w)
        // coordinate frame and do NOT perturb the text axis.
        //
        // This is the single most common source of "the model sees the image
        // but answers as if it didn't": advancing the cursor over the vision
        // slots shifts every subsequent text position, which misaligns the
        // text RoPE against the visual RoPE.
        boolean[] isVision = new boolean[(int) (B * Tlen)];
        for (int[] s : visionSlots) isVision[s[0] * (int) Tlen + s[1]] = true;
        for (int b = 0; b < B; b++) {
            // The cursor starts at the number of tokens already in the KV cache.
            // During decode this is the sequence length; starting at 0 would
            // make every decode step reuse position 0, which degenerates the
            // model into repeating the same token.
            long pos = textOffset;
            for (int c = 0; c < Tlen; c++) {
                int idx = b * (int) Tlen + c;
                if (isVision[idx]) continue;   // does NOT advance the cursor
                t[idx] = pos;
                h[idx] = pos;
                w[idx] = pos;
                pos++;
            }
        }

        // When no grid was supplied, fall back to a uniform spatial layout so
        // the vision tokens still get distinct (h, w) positions rather than
        // all collapsing to 0.
        if (!gridApplied) {
            int vj = 0;
            int side = (int) Math.max(1, Math.round(Math.sqrt(visionSlots.size())));
            for (int[] s : visionSlots) {
                int idx = s[0] * (int) Tlen + s[1];
                t[idx] = 0;
                h[idx] = vj / side;
                w[idx] = vj % side;
                vj++;
            }
        }

        // Shape [3, B, T]
        Tensor tt = T.tensor(t).reshape(new long[]{B, Tlen});
        Tensor hh = T.tensor(h).reshape(new long[]{B, Tlen});
        Tensor ww = T.tensor(w).reshape(new long[]{B, Tlen});
        return cat(new TensorVector(tt.unsqueeze(0), hh.unsqueeze(0), ww.unsqueeze(0)), 0);
    }

    // =====================================================================
    // Config helpers
    // =====================================================================

    @SuppressWarnings("unchecked")
    private static Map<String, Object> visionSection(PretrainedConfig config) {
        Object v = config.extra().get("vision_config");
        if (v instanceof Map) return (Map<String, Object>) v;
        return Map.of();
    }

    private static int intOf(Map<String, Object> m, String key, int fallback) {
        Object o = m.get(key);
        if (o instanceof Number) return ((Number) o).intValue();
        return fallback;
    }

    private static int[] intArrayOf(Map<String, Object> m, String key, int[] fallback) {
        Object o = m.get(key);
        if (o instanceof List) {
            List<?> l = (List<?>) o;
            int[] out = new int[l.size()];
            for (int i = 0; i < l.size(); i++) out[i] = ((Number) l.get(i)).intValue();
            return out;
        }
        return fallback;
    }
}
