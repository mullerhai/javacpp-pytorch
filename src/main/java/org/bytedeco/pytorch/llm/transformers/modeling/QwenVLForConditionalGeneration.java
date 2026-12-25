/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided by the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptional;
import org.bytedeco.pytorch.TensorOptionalList;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionTower;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.ArrayList;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.TensorVector;
import java.util.List;
import java.util.Objects;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Collections;
import java.util.ArrayList;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.TensorVector;

import static org.bytedeco.pytorch.global.torch.eq;

/**
 * Qwen-VL family conditional generation (vision tower + language model) with
 * <b>real vision-feature merging</b>.
 *
 * <p>Unlike the previous stub, this module implements the full HF pipeline:
 * <ol>
 *   <li>the vision tower produces {@code [numVisualTokens, outHidden]}</li>
 *   <li>the LM embedding lookup produces {@code [B, T, hidden]}</li>
 *   <li>vision features are <b>scattered into the positions whose token id
 *       equals the image placeholder token</b> ({@code <|image_pad|>})</li>
 *   <li>the merged embeddings are fed to the decoder stack</li>
 * </ol>
 *
 * <p>Module layout matches HF checkpoints exactly (so no renaming is needed):
 * <pre>
 *   model.language_model.embed_tokens.weight
 *   model.language_model.layers.{i}.*
 *   model.language_model.norm.weight
 *   model.visual.blocks.{i}.*
 *   model.visual.merger.*
 *   lm_head.weight
 * </pre>
 *
 * <p>Supported flavours: Qwen2-VL / Qwen2.5-VL ({@code merger.ln_q} +
 * {@code merger.mlp.0/2}) and Qwen3-VL ({@code merger.norm} +
 * {@code merger.linear_fc1/2}).
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class QwenVLForConditionalGeneration extends Module {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private final PretrainedConfig config;
    public final QwenVLModel model;
    public final LinearImpl lm_head;
    private final int imageTokenId;
    private final int videoTokenId;

    public QwenVLForConditionalGeneration(PretrainedConfig config) {
        this(config, QwenVisionTower.Merger.QWEN3);
    }

    public QwenVLForConditionalGeneration(PretrainedConfig config, QwenVisionTower.Merger mergerKind) {
        super("QwenVLForConditionalGeneration");
        this.config = Objects.requireNonNull(config, "config");
        this.model = register_module("model", new QwenVLModel(config, mergerKind));
        this.lm_head = register_module("lm_head",
                new LinearImpl(new LinearOptions(config.hiddenSize(), config.vocabSize()).bias(false)));
        this.imageTokenId = config.imageTokenId();
        this.videoTokenId = config.videoTokenId();
        if (config.tieWordEmbeddings()) {
            try {
                lm_head.weight().set_(model.languageModel().embed_tokens.weight());
            } catch (Throwable ignored) {
                // weights are bound later by the loader; re-tie after load
            }
        }
    }

    public static QwenVLForConditionalGeneration fromConfig(PretrainedConfig config) {
        return new QwenVLForConditionalGeneration(config,
                config.visionUsesTemporalPatch() ? QwenVisionTower.Merger.QWEN3
                                                  : QwenVisionTower.Merger.QWEN2);
    }

    public PretrainedConfig config() { return config; }
    public QwenVLModel model() { return model; }
    public QwenVisionTower visual() { return model.visual(); }
    public int imageTokenId() { return imageTokenId; }
    public int videoTokenId() { return videoTokenId; }

    /** Re-tie {@code lm_head} ← {@code embed_tokens} after weight loading. */
    public boolean retieWordEmbeddings() {
        if (!config.tieWordEmbeddings()) return false;
        try {
            Tensor dest = lm_head.weight();
            Tensor src = model.languageModel().embed_tokens.weight();
            if (dest.scalar_type().intern() == src.scalar_type().intern()) dest.set_(src);
            else dest.copy_(src);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }


    // ========================================================================
    // PEFT / LoRA integration (language model projections only, vision frozen)
    // ========================================================================

    private final LinkedHashMap<String, org.bytedeco.pytorch.llm.peft.LoraLinear> loraAdapters =
            new LinkedHashMap<>();

    public Map<String, org.bytedeco.pytorch.llm.peft.LoraLinear> loraAdapters() {
        return Collections.unmodifiableMap(loraAdapters);
    }
    public boolean hasLora() { return !loraAdapters.isEmpty(); }

    /** Language-model linear layers addressable by PEFT injection. */
    public LinkedHashMap<String, LinearImpl> namedLinears() {
        LinkedHashMap<String, LinearImpl> out = new LinkedHashMap<>();
        for (int i = 0; i < model.languageModel().layers.size(); i++) {
            Qwen2ForCausalLM.Qwen2DecoderLayer l = model.languageModel().layers.get(i);
            String p = "model.language_model.layers." + i + ".self_attn.";
            out.put(p + "q_proj", l.self_attn.q_proj);
            out.put(p + "k_proj", l.self_attn.k_proj);
            out.put(p + "v_proj", l.self_attn.v_proj);
            out.put(p + "o_proj", l.self_attn.o_proj);
            String m = "model.language_model.layers." + i + ".mlp.";
            out.put(m + "gate_proj", l.mlp.gate_proj);
            out.put(m + "up_proj", l.mlp.up_proj);
            out.put(m + "down_proj", l.mlp.down_proj);
        }
        return out;
    }

    public List<org.bytedeco.pytorch.llm.peft.LoraLinear> attachLora(
            org.bytedeco.pytorch.llm.peft.LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        List<org.bytedeco.pytorch.llm.peft.LoraLinear> adapters = new ArrayList<>();
        for (Map.Entry<String, LinearImpl> e : namedLinears().entrySet()) {
            String full = e.getKey();
            String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(full);
            if (config.isExcluded(full) || config.isExcluded(leaf)) continue;
            if (!config.shouldTransformLayer(full, -1)) continue;
            if (!config.isAllLinear()
                    && !org.bytedeco.pytorch.llm.peft.PeftModelHelper.matchesTarget(full, config)) continue;
            String[] bits = full.split("\\.");
            int layerIdx = Integer.parseInt(bits[3]);
            Qwen2ForCausalLM.Qwen2DecoderLayer layer = model.languageModel().layers.get(layerIdx);
            org.bytedeco.pytorch.llm.peft.LoraLinear a = org.bytedeco.pytorch.llm.peft.LoraLinear.borrowBase(e.getValue(), config);
            layer.registerLoraAdapter(leaf, a);
            if (a != null) { loraAdapters.put(full, a); adapters.add(a); }
        }
        return adapters;
    }

    /**
     * Rebind C++-side linear weights that are not part of named_parameters()
     * (e.g. Qwen3-VL's unregistered ModelingAttention in Qwen2DecoderLayer)
     * to the device tensors that WeightLoader bound from the checkpoint.
     */
    public void syncLinearWeightsToDevice() {
        Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.SafeNamedParameters.collect(this);
        System.out.println("[QwenVL sync] named_params=" + params.size()
                + " namedLinears=" + namedLinears().size());
        int synced = 0, found = 0, skippedSame = 0;
        for (Map.Entry<String, LinearImpl> e : namedLinears().entrySet()) {
            String key = e.getKey() + ".weight";
            String full = e.getKey();
            String prefix = "model.language_model.";
            String canonical = full.startsWith(prefix)
                    ? full.replaceFirst("^(model\\.language_model\\.layers)\\.(\\d+)\\.", "$1/$2.")
                    : full.replaceFirst("^(model\\.layers)\\.(\\d+)\\.", "$1/$2.");
            canonical += ".weight";
            Tensor dev = params.get(canonical);
            if (dev == null || !dev.defined()) {
                if (canonical.contains("layers/0.self_attn.q_proj")) System.out.println("[QwenVL sync] QPROJ MISS " + canonical);
                continue;
            }
            found++;
            Tensor w = e.getValue().weight();
            if (canonical.contains("layers/0.self_attn.q_proj")) {
                System.out.println("[QwenVL sync] QPROJ " + canonical
                        + " w_dev=" + w.device().type() + " dev_dev=" + dev.device().type());
            }
            if (w == null || !w.defined()) continue;
            if (w.device().type().equals(dev.device().type())
                    && w.device().index() == dev.device().index()) { skippedSame++; continue; }
            try { w.requires_grad_(false); } catch (Throwable ignored) {}
            Tensor local = w;
            local.set_data(dev);
            synced++;
            if (synced == 1) System.out.println("[QwenVL sync] FIRST " + key
                    + " local=" + local.device().type()
                    + " reRead=" + e.getValue().weight().device().type()
                    + " dev=" + dev.device().type());
        }
        System.out.println("[QwenVLForConditionalGeneration] sync found=" + found
                + " synced=" + synced + " skippedSame=" + skippedSame);
    }

    public void freezeBaseModelParameters() {
        TensorVector params = parameters();
        for (long i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            if (p != null && p.defined()) p.set_requires_grad(false);
        }
    }

    /** Parameters of currently attached LoRA adapters (A/B only). */
    public TensorVector loraParameters() {
        TensorVector out = new TensorVector();
        for (org.bytedeco.pytorch.llm.peft.LoraLinear a : loraAdapters.values()) {
            TensorVector ap = a.loraParameters();
            for (long i = 0; i < ap.size(); i++) {
                out.push_back(ap.get(i));
            }
        }
        return out;
    }

    // ========================================================================
    // Forward
    // ========================================================================

    @Override
    public Tensor forward(Tensor inputIds) {
        return forward(inputIds, null, null, null);
    }

    /**
     * Multimodal forward.
     *
     * @param inputIds    {@code [B, T]} token ids (image placeholder tokens mark the slots)
     * @param attentionMask optional {@code [B, T]}
     * @param pixelValues patchified pixels {@code [numPatches, 3, tPatch, p, p]}
     * @param gridTHW     optional per-image grid metadata
     * @return logits {@code [B, T, vocab]}
     */
    public Tensor forward(Tensor inputIds, Tensor attentionMask, Tensor pixelValues, Tensor gridTHW) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;

        // The token ids normally come from the (CPU-side) tokenizer / processor.
        // Move them onto the model's device — the MPS backend rejects a CPU
        // index tensor in the embedding lookup ("Passed CPU tensor to MPS op").
        org.bytedeco.pytorch.Device dev = modelDevice();
        if (dev != null) {
            ids = org.bytedeco.pytorch.llm.transformers.utils.T.to(ids, dev);
            if (attentionMask != null && attentionMask.defined()) {
                attentionMask = org.bytedeco.pytorch.llm.transformers.utils.T.to(attentionMask, dev);
            }
        }

        Tensor embeddings = model.languageModel().embed_tokens.forward(ids);
        if (pixelValues != null && pixelValues.defined()) {
            embeddings = mergeVisionFeatures(embeddings, ids, pixelValues, gridTHW);
        }
        // Multimodal RoPE: the position ids differ per axis (t/h/w) for the
        // vision tokens, so the cos/sin tables are computed once here and
        // threaded through every decoder layer.
        Tensor[] cosSin = computeCosSin(ids, gridTHW, embeddings);
        Tensor hidden = model.languageModel().forwardEmbeddings(embeddings, cosSin[0], cosSin[1]);
        return lm_head.forward(hidden);
    }

    /**
     * The multimodal forward with autograd disabled.
     *
     * <p>★ Why this exists: on a 16 GB unified-memory machine a 3B VL model's
     * weights already occupy ~7.8 GB. With grad enabled, libtorch keeps the
     * activation graph of every decoder layer alive and the peak blows past
     * the remaining headroom — the process is killed by the OS before it can
     * report anything. Inference never needs the graph, so it is switched
     * off here.</p>
     *
     * @param inputIds    {@code [B, T]} token ids
     * @param attentionMask optional {@code [B, T]}
     * @param pixelValues patchified pixels, or {@code null}
     * @param gridTHW     optional per-image grid metadata
     * @return logits {@code [B, T, vocab]}
     */
    public Tensor forwardNoGrad(Tensor inputIds, Tensor attentionMask,
                                Tensor pixelValues, Tensor gridTHW) {
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            return forward(inputIds, attentionMask, pixelValues, gridTHW);
        }
    }

    /**
     * The multimodal forward with a KV cache.
     *
     * <p>★ This is the path that makes VL decoding viable on a 16 GB
     * machine. The alternative — re-running the whole prefix on every step
     * — is O(T²) and its activation peak exceeds the headroom left by the
     * weights, so the OS kills the process.</p>
     *
     * <p>With the cache, a decode step processes <b>one</b> token and
     * reuses the stored K/V of the prefix.</p>
     *
     * @param inputIds      [B, T] the tokens of this step
     * @param pixelValues   the patchified image, or {@code null}
     * @param gridTHW       the patch grid, or {@code null}
     * @param pastKs        the per-layer cached keys, or {@code null}
     * @param pastVs        the per-layer cached values, or {@code null}
     * @param textOffset    the number of tokens already in the cache
     * @return {@code {logits [B,T,V], newKs[], newVs[]}}
     */
    public Object[] forwardCached(Tensor inputIds, Tensor pixelValues, Tensor gridTHW,
                                  Tensor[] pastKs, Tensor[] pastVs, long textOffset) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;

        org.bytedeco.pytorch.Device dev = modelDevice();
        if (dev != null && ids.device() != null && !dev.equals(ids.device())) {
            ids = org.bytedeco.pytorch.llm.transformers.utils.T.to(ids, dev);
        }

        Tensor embeddings = model.languageModel().embed_tokens.forward(ids);
        if (pixelValues != null && pixelValues.defined()) {
            // ★ 参数二有两种语义，必须区分：
            //   - 3 维 [N, C*t*p*p]：原始 patchified 像素 → 需要跑视觉塔
            //   - 2 维 [numTokens, hidden]：<b>已经算好的</b>视觉特征
            // 缓存生成器（Qwen25VlCachedGenerator）会先算一次视觉塔再复用，
            // 若这里再跑一次就会报 "feature dim 2048 != expected 1176"。
            if (pixelValues.dim() == 2) {
                embeddings = mergePrecomputedVisionFeatures(embeddings, ids, pixelValues);
            } else {
                embeddings = mergeVisionFeatures(embeddings, ids, pixelValues, gridTHW);
            }
        }
        Tensor[] cosSin = computeCosSin(ids, gridTHW, embeddings);
        CachedForwardResult res = model.languageModel()
                .forwardCachedWithMrope(embeddings, cosSin[0], cosSin[1], pastKs, pastVs);
        Tensor logits = lm_head.forward(res.hidden());
        return new Object[]{logits, res.newKs, res.newVs};
    }

    /**
     * The device the model's parameters live on (or {@code null}).
     */
    private org.bytedeco.pytorch.Device modelDevice() {
        try {
            Tensor w = model.languageModel().embed_tokens.weight();
            if (w != null && w.defined()) return w.device();
        } catch (Throwable ignored) {
        }
        try {
            Tensor w = lm_head.weight();
            if (w != null && w.defined()) return w.device();
        } catch (Throwable ignored) {
        }
        return null;
    }
    /**
     * Build the RoPE {@code cos}/{@code sin} tables for the sequence.
     *
     * <p>When the config declares mRoPE (Qwen2-VL / Qwen2.5-VL), the 3-D position
     * ids are computed from the image grids (HF {@code get_rope_index}) and the
     * tables have shape {@code [3, B, T, headDim]}.  Otherwise a plain 1-D table
     * is produced.
     *
     * <p>The tables are moved onto the same device as the activations — the
     * MPS backend does not allow mixing CPU and device tensors in a binary
     * operation.
     *
     * @return {@code {cos, sin}}
     */
    private Tensor[] computeCosSin(Tensor ids, Tensor gridTHW, Tensor like) {
        int[] section = config.mropeSection();
        boolean mrope = config.usesMrope() && section != null;
        long B = ids.size(0);
        long seqLen = ids.size(1);
        long headDim = config.hiddenSize() / Math.max(1, config.numAttentionHeads());
        org.bytedeco.pytorch.Device tgt = like.device();

        if (mrope) {
            Tensor positionIds = mropePositionIds(ids, gridTHW);
            Tensor[] cs = ModelingRope.mropeCosSin(positionIds, config.ropeTheta(), headDim);
            return new Tensor[]{
                    org.bytedeco.pytorch.llm.transformers.utils.T.to(cs[0], tgt),
                    org.bytedeco.pytorch.llm.transformers.utils.T.to(cs[1], tgt)};
        }
        // Plain 1-D RoPE: [B, 1, T, headDim]
        long half = headDim / 2;
        Tensor pos = org.bytedeco.pytorch.global.torch.arange(
                new Scalar(0L), new Scalar(seqLen), new Scalar(1L),
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float));
        Tensor idx = org.bytedeco.pytorch.global.torch.arange(
                new Scalar(0L), new Scalar(half), new Scalar(1L),
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float));
        Tensor freq = idx.mul(new Scalar(2.0)).div(new Scalar((double) headDim));
        Tensor invFreq = org.bytedeco.pytorch.global.torch.exp(
                freq.neg().mul(new Scalar(Math.log(config.ropeTheta()))));
        Tensor angles = pos.unsqueeze(1).mul(invFreq.unsqueeze(0));   // [T, half]
        Tensor emb = org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(angles, angles), 1);  // [T, headDim]
        Tensor cos = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                emb.cos().unsqueeze(0).unsqueeze(0), tgt);   // [1,1,T,headDim]
        Tensor sin = org.bytedeco.pytorch.llm.transformers.utils.T.to(
                emb.sin().unsqueeze(0).unsqueeze(0), tgt);
        return new Tensor[]{cos.expand(new long[]{B, 1, seqLen, headDim}).contiguous(),
                            sin.expand(new long[]{B, 1, seqLen, headDim}).contiguous()};
    }

    /**
     * Compute the 3-D (temporal / height / width) position ids — a faithful
     * port of HF {@code Qwen2_5_VLModel.get_rope_index}.
     *
     * <p>The sequence is walked segment by segment.  For every text segment the
     * three axes carry the same increasing counter.  For a vision block the
     * axes carry:
     * <ul>
     *   <li>temporal — {@code frameIndex * secondPerGridT * tokensPerSecond}</li>
     *   <li>height — the row index inside the merged grid</li>
     *   <li>width — the column index inside the merged grid</li>
     * </ul>
     * all offset by the text position at which the block starts.  The text
     * position after a vision block continues from
     * {@code max(all positions so far) + 1}.
     *
     * @return {@code [3, B, T]}
     */
    private Tensor mropePositionIds(Tensor ids, Tensor gridTHW) {
        long B = ids.size(0);
        long T = ids.size(1);
        int merge = Math.max(1, config.visionSpatialMergeSize());
        int tokensPerSecond = Math.max(1, config.visionTokensPerSecond());
        int imageTokenId = config.imageTokenId();
        int videoTokenId = config.videoTokenId();

        // Read the per-image grids.
        List<long[]> grids = new ArrayList<>();
        if (gridTHW != null && gridTHW.defined() && gridTHW.numel() >= 3) {
            Tensor flat = gridTHW.reshape(-1);
            long n = flat.numel() / 3;
            for (long i = 0; i < n; i++) {
                grids.add(new long[]{flat.get(i * 3).item_long(),
                                     flat.get(i * 3 + 1).item_long(),
                                     flat.get(i * 3 + 2).item_long()});
            }
        }

        long[] out = new long[(int) (3 * B * T)];
        int gridIdx = 0;
        // ids 是 [B, T] 的二维张量：get(i) 在二维张量上返回的是「一行」，
        // 不是标量 —— 必须先 flatten 才能逐元素取值。
        Tensor idsFlat = ids.dim() > 1
                ? org.bytedeco.pytorch.global.torch.flatten(ids)
                : ids;
        for (long b = 0; b < B; b++) {
            int[] row = new int[(int) T];
            for (long t = 0; t < T; t++) {
                row[(int) t] = (int) idsFlat.get(b * T + t).item_long();
            }

            // Collect the vision blocks: the position of the first image/video
            // placeholder of each block.
            List<int[]> blocks = new ArrayList<>();   // {start, isVideo}
            int i = 0;
            while (i < row.length) {
                boolean isVideo = videoTokenId >= 0 && row[i] == videoTokenId;
                boolean isImage = imageTokenId >= 0 && row[i] == imageTokenId;
                if (isImage || isVideo) {
                    blocks.add(new int[]{i, isVideo ? 1 : 0});
                    int marker = row[i];
                    while (i < row.length && row[i] == marker) i++;
                } else {
                    i++;
                }
            }

            // llm_pos_ids_list — each entry is a [3, len] block.
            List<long[][]> posList = new ArrayList<>();
            int st = 0;
            long stIdx = 0;
            for (int[] block : blocks) {
                int ed = block[0];
                long[] grid = gridIdx < grids.size() ? grids.get(gridIdx)
                        : new long[]{1, merge, merge};
                gridIdx++;
                int llmT = (int) grid[0];
                int llmH = (int) (grid[1] / merge);
                int llmW = (int) (grid[2] / merge);
                int textLen = ed - st;

                // --- text segment before the vision block ---
                long[][] textBlock = new long[3][Math.max(0, textLen)];
                for (int k = 0; k < textLen; k++) {
                    for (int axis = 0; axis < 3; axis++) textBlock[axis][k] = stIdx + k;
                }
                posList.add(textBlock);

                // --- vision block ---
                int visionLen = llmT * llmH * llmW;
                long[][] visionBlock = new long[3][visionLen];
                for (int f = 0; f < llmT; f++) {
                    for (int hh = 0; hh < llmH; hh++) {
                        for (int ww = 0; ww < llmW; ww++) {
                            int k = (f * llmH + hh) * llmW + ww;
                            // HF: time_tensor = frameIndex * second_per_grid_t * tokens_per_second
                            // (second_per_grid_t = 1.0 for images)
                            visionBlock[0][k] = (long) f * tokensPerSecond + textLen + stIdx;
                            visionBlock[1][k] = hh + textLen + stIdx;
                            visionBlock[2][k] = ww + textLen + stIdx;
                        }
                    }
                }
                posList.add(visionBlock);

                // The next text segment starts after the largest position used so far.
                long maxSoFar = 0;
                for (long[][] blk : posList) {
                    for (int axis = 0; axis < 3; axis++) {
                        for (long v : blk[axis]) maxSoFar = Math.max(maxSoFar, v);
                    }
                }
                stIdx = maxSoFar + 1;
                st = ed + visionLen;
            }

            // --- trailing text ---
            if (st < row.length) {
                int textLen = row.length - st;
                long[][] textBlock = new long[3][textLen];
                for (int k = 0; k < textLen; k++) {
                    for (int axis = 0; axis < 3; axis++) textBlock[axis][k] = stIdx + k;
                }
                posList.add(textBlock);
            }

            // --- flatten the blocks into the [3, B, T] output ---
            int cursor = 0;
            for (long[][] blk : posList) {
                int len = blk[0].length;
                for (int k = 0; k < len && cursor < row.length; k++) {
                    for (int axis = 0; axis < 3; axis++) {
                        out[(int) ((axis * B + b) * T + cursor)] = blk[axis][k];
                    }
                    cursor++;
                }
            }
            // Any leftover positions (padding / mismatch) get a safe value.
            for (int k = cursor; k < row.length; k++) {
                for (int axis = 0; axis < 3; axis++) {
                    out[(int) ((axis * B + b) * T + k)] = stIdx;
                }
            }
        }
        return org.bytedeco.pytorch.global.torch.tensor(out).reshape(3, B, T);
    }

    /**
     * Merge <b>already computed</b> vision features into the prompt embeddings.
     *
     * <p>Same contract as {@link #mergeVisionFeatures}, but the vision tower
     * has already been run — the caller passes the {@code [numTokens, hidden]}
     * features directly. This is what makes the KV-cached decode loop cheap:
     * the tower runs once, not once per step.</p>
     *
     * @param embeddings [B, T, hidden] the token embeddings
     * @param inputIds   [B, T] the token ids
     * @param vision     [numTokens, hidden] the visual features
     * @return the merged embeddings
     */
    public Tensor mergePrecomputedVisionFeatures(Tensor embeddings, Tensor inputIds,
                                                 Tensor vision) {
        long B = embeddings.size(0);
        long T = embeddings.size(1);
        int hidden = (int) embeddings.size(2);

        long numVisual = vision.size(0);
        long outHidden = vision.size(1);
        if (outHidden != hidden) {
            throw new IllegalStateException("Vision output dim " + outHidden
                    + " != LM hidden size " + hidden);
        }

        long slots = 0;
        Tensor mask = null;
        if (imageTokenId >= 0) {
            mask = eq(inputIds, new Scalar(imageTokenId));   // [B, T] bool
            slots = countTrue(mask);
        }
        if (slots == 0) {
            return embeddings;
        }
        if (slots != numVisual) {
            throw new IllegalStateException("Image placeholder token count (" + slots
                    + ") does not match number of vision tokens (" + numVisual
                    + "). The processor must expand <|image_pad|> to the exact "
                    + "number of merged visual patches.");
        }

        Tensor visionFlat = vision.reshape(numVisual, hidden);
        Tensor maskFlat = mask.reshape(-1);
        Tensor idx = org.bytedeco.pytorch.global.torch.nonzero(maskFlat).reshape(-1);
        long n = idx.size(0);
        if (n != numVisual) {
            throw new IllegalStateException("Mask selected " + n
                    + " positions but " + numVisual + " vision tokens were produced");
        }
        Tensor embFlat = embeddings.reshape(B * T, hidden);
        TensorOptionalList indices = new TensorOptionalList();
        indices.push_back(new TensorOptional(idx));
        Tensor updated = embFlat.index_put(
                indices,
                visionFlat.to(embFlat.scalar_type()), false);
        return updated.reshape(B, T, hidden);
    }

    /**
     * Merge the vision features into the language-model embedding sequence.
     *
     * <p>Vision tokens are placed, in order, into the embedding slots whose
     * token id equals the image placeholder token.  When the number of
     * placeholder slots differs from the number of produced visual tokens we
     * refuse to silently broadcast (the same strictness as HF) and report a
     * precise error.
     */
    public Tensor mergeVisionFeatures(Tensor embeddings, Tensor inputIds,
                                      Tensor pixelValues, Tensor gridTHW) {
        long B = embeddings.size(0);
        long T = embeddings.size(1);
        int hidden = (int) embeddings.size(2);

        // The pixel values come from the (CPU) image processor — move them to
        // the model's device so the vision tower runs entirely on the
        // accelerator.
        org.bytedeco.pytorch.Device dev = embeddings.device();
        Tensor pixels = pixelValues;
        if (dev != null && !dev.equals(pixelValues.device())) {
            pixels = org.bytedeco.pytorch.llm.transformers.utils.T.to(pixelValues, dev);
        }

        Tensor vision = model.visual().forward(pixels, gridTHW);
        long numVisual = vision.size(0);
        long outHidden = vision.size(1);
        if (outHidden != hidden) {
            throw new IllegalStateException("Vision output dim " + outHidden
                    + " != LM hidden size " + hidden
                    + " (check vision_config.out_hidden_size)");
        }

        long slots = 0;
        Tensor mask = null;
        if (imageTokenId >= 0) {
            mask = eq(inputIds, new Scalar(imageTokenId));   // [B, T] bool
            slots = countTrue(mask);
        }
        if (slots == 0) {
            // No placeholder slots: nothing to merge (text-only request).
            return embeddings;
        }
        if (slots != numVisual) {
            throw new IllegalStateException("Image placeholder token count (" + slots
                    + ") does not match number of vision tokens (" + numVisual
                    + "). The processor must expand <|image_pad|> to the exact "
                    + "number of merged visual patches.");
        }

        // Flatten the vision features to [slots, hidden] and scatter them into
        // the masked embedding positions (row-major over the [B*T] axis).
        Tensor visionFlat = vision.reshape(numVisual, hidden);
        Tensor maskFlat = mask.reshape(-1);
        Tensor idx = org.bytedeco.pytorch.global.torch.nonzero(maskFlat).reshape(-1);
        long n = idx.size(0);
        if (n != numVisual) {
            throw new IllegalStateException("Mask selected " + n
                    + " positions but " + numVisual + " vision tokens were produced");
        }
        Tensor embFlat = embeddings.reshape(B * T, hidden);
        // 注意：必须用「新建 list + push_back」的写法。
        // new TensorOptionalList(new TensorOptional(idx)) 会命中 Pointer 转型构造，
        // 把 list 的指针直接指向 optional 对象的内存，index_put 遍历时
        // 会读到非法地址 -> SIGBUS (BUS_ADRALN)。
        TensorOptionalList indices = new TensorOptionalList();
        indices.push_back(new TensorOptional(idx));
        Tensor updated = embFlat.index_put(
                indices,
                visionFlat.to(embFlat.scalar_type()), false);
        return updated.reshape(B, T, hidden);
    }

    private static long countTrue(Tensor mask) {
        // Flatten first — get(i) on a 2-D tensor returns a row, not a scalar.
        Tensor flat = org.bytedeco.pytorch.global.torch.flatten(mask);
        long n = 0;
        long total = flat.numel();
        for (long i = 0; i < total; i++) {
            if (flat.get(i).item().toBool()) n++;
        }
        return n;
    }

    // ========================================================================
    // Inner model
    // ========================================================================

    /**
     * The {@code model} submodule of a Qwen-VL checkpoint: the language tower
     * plus the vision tower.
     */
    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class QwenVLModel extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        private final Qwen2ForCausalLM.Qwen2Model languageModel;
        private final QwenVisionTower visual;

        public QwenVLModel(PretrainedConfig config, QwenVisionTower.Merger mergerKind) {
            super("QwenVLModel");
            this.languageModel = register_module("language_model",
                    new Qwen2ForCausalLM.Qwen2Model(config));
            this.visual = register_module("visual", buildTower(config, mergerKind));
            // Propagate the multimodal RoPE section to every attention layer so
            // the decoder uses the 3-D position tables instead of plain 1-D RoPE.
            int[] section = config.mropeSection();
            if (config.usesMrope() && section != null) {
                for (Qwen2ForCausalLM.Qwen2DecoderLayer layer : languageModel.layers) {
                    layer.self_attn.setMropeSection(section);
                }
            }
        }

        private static QwenVisionTower buildTower(PretrainedConfig cfg, QwenVisionTower.Merger mergerKind) {
            int hidden = cfg.visionHiddenSize() > 0 ? cfg.visionHiddenSize() : cfg.hiddenSize();
            int outHidden = cfg.visionOutputHiddenSize();
            int heads = cfg.visionNumHeads() > 0 ? cfg.visionNumHeads() : 16;
            int depth = cfg.visionDepth() > 0 ? cfg.visionDepth() : 32;
            int patch = cfg.visionPatchSize() > 0 ? cfg.visionPatchSize() : 14;
            int tPatch = cfg.visionTemporalPatchSize() > 0 ? cfg.visionTemporalPatchSize() : 2;
            int merge = cfg.visionSpatialMergeSize() > 0 ? cfg.visionSpatialMergeSize() : 2;
            int inter = cfg.visionIntermediateSize() > 0 ? cfg.visionIntermediateSize() : hidden * 4;
            int numPos = cfg.visionNumPositionEmbeddings() > 0 ? cfg.visionNumPositionEmbeddings() : 2304;
            double eps = cfg.layerNormEps() > 0 ? cfg.layerNormEps() : 1e-6;
            int window = cfg.visionWindowSize();
            int[] fullatt = cfg.visionFullattBlockIndexes();
            double vRopeTheta = cfg.visionRopeTheta();
            // Qwen2-VL / Qwen2.5-VL use the SwiGLU block MLP; Qwen3-VL uses GELU.
            QwenVisionTower.BlockMlp mlpKind = mergerKind == QwenVisionTower.Merger.QWEN3
                    ? QwenVisionTower.BlockMlp.GELU_FC
                    : QwenVisionTower.BlockMlp.SWIGLU;
            return new QwenVisionTower(QwenVisionTower.PatchEmbed.CONV3D_PROJ, mergerKind, mlpKind,
                    hidden, heads, depth, patch, tPatch, merge, outHidden, inter, numPos, eps,
                    window, fullatt, vRopeTheta);
        }

        public Qwen2ForCausalLM.Qwen2Model languageModel() { return languageModel; }
        public QwenVisionTower visual() { return visual; }

        @Override
        public Tensor forward(Tensor inputIds) {
            return languageModel.forward(inputIds);
        }
    }
}
