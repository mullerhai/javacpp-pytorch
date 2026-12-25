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
package org.bytedeco.pytorch.llm.llamafactory.model;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningType;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.logging.Logger;

/**
 * Architecture-aware loader for the vision-language training path.
 *
 * <h2>★ Why the generic loader was not enough</h2>
 * <p>{@link ModelLoader} builds a {@code CausalLM} — the <i>GPT-2 style</i>
 * backbone — for every checkpoint, and then binds the safetensors shards by
 * name. For a {@code qwen2_5_vl} checkpoint the weight names do not match
 * that backbone at all ({@code visual.*}, {@code model.layers.*},
 * {@code lm_head.*} vs {@code transformer.h.*}), so <b>nothing is bound</b> and
 * the training loop runs on randomly initialised weights while the logs
 * cheerfully report "model loaded".</p>
 *
 * <p>This loader dispatches on the checkpoint's own {@code model_type} and
 * builds the matching architecture — for {@code qwen2_5_vl} that is the real
 * {@link Qwen2_5_VLForConditionalGeneration}: ViT + patch merger + 3D mRoPE
 * language model — and binds the real weights onto the accelerator.</p>
 *
 * <h2>Freeze policy</h2>
 * <p>LLaMA-Factory's {@code freeze_vision_tower} and
 * {@code freeze_multi_modal_projector} are applied <b>here</b>, not merely
 * parsed: the ViT is put into eval mode with its gradients switched off, the
 * merger (the projector) keeps training unless explicitly frozen, and the
 * language model is trainable (LoRA when the run asks for it).</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class VisionModelLoader {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private static final Logger LOG = Logger.getLogger(VisionModelLoader.class.getName());

    private VisionModelLoader() {}

    /**
     * The loaded vision-language model.
     */
    public static final class VlLoadedModel implements AutoCloseable {
        private final Qwen2_5_VLForConditionalGeneration model;
        private final PeftModel peft;
        private final PretrainedConfig config;
        private final ModelCard card;
        private final Map<String, Object> meta;
        private final Path modelDir;

        VlLoadedModel(Qwen2_5_VLForConditionalGeneration model, PeftModel peft,
                      PretrainedConfig config, ModelCard card,
                      Map<String, Object> meta, Path modelDir) {
            this.model = Objects.requireNonNull(model, "model");
            this.peft = peft;
            this.config = config;
            this.card = card == null ? ModelCard.unknown() : card;
            this.meta = meta == null ? Map.of() : java.util.Collections.unmodifiableMap(meta);
            this.modelDir = modelDir;
        }

        public Qwen2_5_VLForConditionalGeneration model() { return model; }
        public Module module() { return model; }
        public PeftModel peft() { return peft; }
        public PretrainedConfig config() { return config; }
        public ModelCard card() { return card; }
        public Map<String, Object> meta() { return meta; }
        public Path modelDir() { return modelDir; }
        public boolean hasPeft() { return peft != null; }

        /** The base module without any adapter — the reference policy. */
        public Module baseModule() { return model; }

        @Override
        public void close() {
            // The native module owns its memory; nothing to free here.
        }
    }

    /**
     * Loads the vision-language model described by {@code args}.
     *
     * @param args the factory arguments
     * @param device the target device ({@code null} → the best accelerator)
     */
    public static VlLoadedModel load(FactoryArgs args, Device device) throws IOException {
        Objects.requireNonNull(args, "args");
        ModelArgs modelArgs = args.model();
        String path = modelArgs.modelNameOrPath();
        if (path == null || path.isBlank()) {
            throw new IllegalArgumentException("model_name_or_path must be set for a VL run");
        }
        Path dir = org.bytedeco.pytorch.llm.llamafactory.hparams.ModelPathResolver
                .resolve(path);
        if (!Files.isDirectory(dir)) {
            throw new IOException("VL model directory not found: " + dir.toAbsolutePath());
        }

        // ---- architecture dispatch -------------------------------------
        PretrainedConfig config = PretrainedConfig.fromDirectory(dir);
        String modelType = config.modelType() == null ? "" : config.modelType().name().toLowerCase(Locale.ROOT);
        String vlType = String.valueOf(config.extra().getOrDefault("vl_model_type", modelType));
        LOG.info("VisionModelLoader: model_type=" + vlType + " dir=" + dir.toAbsolutePath());

        if (!vlType.contains("vl") && !vlType.contains("vision")) {
            throw new IllegalArgumentException(
                    "The checkpoint at " + dir + " is not a vision-language model (model_type="
                            + vlType + "). Use ModelLoader for text models.");
        }

        Device dev = device != null ? device : Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model =
                Qwen2_5_VLForConditionalGeneration.load(dir, dev);

        // ---- freeze policy ----------------------------------------------
        FinetuningArgs ft = args.finetuning();
        boolean freezeVision = ft.freezeVisionTower();
        boolean freezeProjector = ft.freezeMultiModalProjector();
        int trainable = model.applyVisionFreezePolicy(freezeVision, freezeProjector);
        LOG.info("VisionModelLoader: freeze_vision_tower=" + freezeVision
                + " freeze_multi_modal_projector=" + freezeProjector
                + " trainable_non_lora_params=" + trainable);

        // ---- adapters ---------------------------------------------------
        PeftModel peft = null;
        FinetuningType type = ft.finetuningType();
        if (type == FinetuningType.FREEZE) {
            FreezeTuner.apply(model, ft);
        } else if (type.needsPeft()) {
            PeftConfig adapter = Tuner.buildAdapterConfig(ft, modelArgs);
            if (adapter == null) {
                throw new IllegalStateException(
                        "finetuning_type=" + type.wireName() + " requires no adapter, "
                                + "but it was dispatched to the PEFT branch");
            }
            if (adapter instanceof LoraConfig lora) {
                // The LoRA must land on the <b>language model</b>'s linear
                // layers — "lora_target: all" in LLaMA-Factory means every
                // linear of the text tower, never the vision tower.
                peft = PeftModel.getPeftModel(model.lm(), lora);
                LOG.info("VisionModelLoader: LoRA attached to the language model, "
                        + "adapters=" + peft.adapters().size());
            } else {
                peft = PeftModel.getPeftModel(model.lm(), adapter);
            }
        }

        ModelCard card = ModelCard.from(modelArgs, config);
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("vl", true);
        meta.put("model_type", vlType);
        meta.put("device", dev == null ? "cpu" : dev.toString());
        meta.put("finetuning_type", type.wireName());
        meta.put("freeze_vision_tower", freezeVision);
        meta.put("freeze_multi_modal_projector", freezeProjector);
        meta.put("image_token_id", model.imageTokenId());
        meta.put("vision_start_token_id", model.visionStartTokenId());
        meta.put("vision_end_token_id", model.visionEndTokenId());
        return new VlLoadedModel(model, peft, config, card, meta, dir);
    }

    /** Loads the VL model on the best available accelerator. */
    public static VlLoadedModel load(FactoryArgs args) throws IOException {
        return load(args, null);
    }

    /**
     * Whether the given path looks like a vision-language checkpoint.
     *
     * <p>Used by the factory to decide whether the multimodal path applies
     * at all — a text checkpoint must not be fed through the VL loader.</p>
     */
    public static boolean isVisionModel(String modelNameOrPath) {
        if (modelNameOrPath == null || modelNameOrPath.isBlank()) return false;
        Path dir = org.bytedeco.pytorch.llm.llamafactory.hparams.ModelPathResolver
                .resolve(modelNameOrPath);
        if (Files.isDirectory(dir)) {
            Path cfg = dir.resolve("config.json");
            if (Files.isRegularFile(cfg)) {
                try {
                    PretrainedConfig c = PretrainedConfig.fromFile(cfg);
                    String t = c.modelType() == null ? "" : c.modelType().name().toLowerCase(Locale.ROOT);
                    String vl = String.valueOf(c.extra().getOrDefault("vl_model_type", t));
                    return vl.contains("vl") || vl.contains("vision");
                } catch (Exception ignored) {
                    // fall through to the name heuristic
                }
            }
        }
        String lower = modelNameOrPath.toLowerCase(Locale.ROOT);
        return lower.contains("vl") || lower.contains("vision");
    }

    /** The number of visual tokens an image of the given size produces. */
    public static int visualTokenCount(VlLoadedModel loaded, int height, int width) {
        int merge = loaded.model().spatialMergeSize();
        int patch = 14;
        int gh = (int) Math.ceil(height / (double) patch);
        int gw = (int) Math.ceil(width / (double) patch);
        return (int) Math.ceil(gh / (double) merge) * (int) Math.ceil(gw / (double) merge);
    }

    /** A convenience accessor used by the trainers to move a batch onto the device. */
    public static Tensor toDevice(Tensor t, Device device) {
        if (t == null || !t.defined() || device == null) return t;
        return org.bytedeco.pytorch.llm.transformers.utils.T.to(t, device);
    }
}
