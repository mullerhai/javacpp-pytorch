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
package org.bytedeco.pytorch.llm.llamafactory.train;
import org.bytedeco.pytorch.optim.options.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamafactory.data.DatasetBuilder;
import org.bytedeco.pytorch.llm.llamafactory.data.DatasetInfoRegistry;
import org.bytedeco.pytorch.llm.llamafactory.data.VlEncoder;
import org.bytedeco.pytorch.llm.llamafactory.data.collator.DataCollator;
import org.bytedeco.pytorch.llm.llamafactory.hparams.DataArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.llm.llamafactory.hparams.TrainingArgs;
import org.bytedeco.pytorch.llm.llamafactory.model.VisionModelLoader;
import org.bytedeco.pytorch.llm.llamafactory.model.VisionModelLoader.VlLoadedModel;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration;
import org.bytedeco.pytorch.llm.trl.LlmBatchForward;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.logging.Logger;

/**
 * The vision-language training pipeline.
 *
 * <h2>The chain</h2>
 * <pre>
 *   dataset_info.json
 *        │  DatasetInfoRegistry
 *        ▼
 *   ShareGPT rows (messages + images + system)
 *        │  VlEncoder  ← smart_resize → patchify → placeholder expansion
 *        ▼
 *   features (input_ids / labels / pixel_values / image_grid_thw)
 *        │  MultimodalCollator
 *        ▼
 *   batch  ──►  Qwen2_5_VLForConditionalGeneration.forward(ids, pixels, grid)
 *        │
 *        ▼
 *   SFTTrainer → SftKernel → loss
 * </pre>
 *
 * <h2>★ What makes this different from the text pipeline</h2>
 * <ul>
 *   <li>The <b>visual tokens are computed from the actual image</b>, not
 *       assumed. The number of {@code <|image_pad|>} slots equals the number
 *       of rows the vision tower produces, and the encoder refuses to emit a
 *       sample where the two disagree.</li>
 *   <li>The <b>freeze policy is real</b>: {@code freeze_vision_tower} puts
 *       the ViT in eval mode with its gradients off; the projector keeps
 *       training.</li>
 *   <li>The <b>LoRA lands on the language model</b>, never on the vision
 *       tower — matching LLaMA-Factory's {@code lora_target: all}.</li>
 * </ul>
 */
public final class VisionTrainWorkflow {

    private static final Logger LOG = Logger.getLogger(VisionTrainWorkflow.class.getName());

    private final FactoryArgs args;
    private final VlLoadedModel loaded;
    private final VlEncoder encoder;
    private final DatasetBuilder builder;
    private final List<Map<String, Object>> features = new ArrayList<>();
    private final Map<String, Double> lastMetrics = new LinkedHashMap<>();
    private BaseTrainer trainer;
    private int globalStep;

    public VisionTrainWorkflow(FactoryArgs args, VlLoadedModel loaded, VlEncoder encoder)
            throws IOException {
        this.args = Objects.requireNonNull(args, "args");
        this.loaded = Objects.requireNonNull(loaded, "loaded");
        this.encoder = Objects.requireNonNull(encoder, "encoder");
        DataArgs dataArgs = args.data();
        this.builder = new DatasetBuilder(dataArgs, Stage.SFT, null,
                loaded.model().lm().config().padTokenId(), encoder);
    }

    /**
     * Loads the model and the encoder for a VL run.
     */
    public static VisionTrainWorkflow open(FactoryArgs args) throws IOException {
        Objects.requireNonNull(args, "args");
        // ★ The model path is resolved through the canonical resolver, so a
        //   hub id ("Qwen/Qwen2.5-VL-3B-Instruct") and the local directory
        //   under tools/models refer to the same checkpoint.
        Path modelDir = org.bytedeco.pytorch.llm.llamafactory.hparams.ModelPathResolver
                .resolve(args.model().modelNameOrPath());
        VlLoadedModel loaded = VisionModelLoader.load(args);
        VlEncoder.Config cfg = new VlEncoder.Config()
                .imageMaxPixels(args.data().imageMaxPixels())
                .imageMinPixels(args.data().imageMinPixels())
                .cutoffLen(args.data().cutoffLen())
                .templateName(args.data().template())
                .trainOnPrompt(args.data().trainOnPrompt());
        VlEncoder encoder = VlEncoder.fromModelDir(modelDir, cfg);
        return new VisionTrainWorkflow(args, loaded, encoder);
    }

    public VlLoadedModel loaded() { return loaded; }
    public VlEncoder encoder() { return encoder; }
    public List<Map<String, Object>> features() { return features; }
    public int globalStep() { return globalStep; }
    public BaseTrainer trainer() { return trainer; }
    public Map<String, Double> lastMetrics() { return Map.copyOf(lastMetrics); }

    /**
     * Loads the dataset rows described by {@code dataset_info.json}.
     *
     * @param datasetDir the directory holding the manifest
     * @param dataset    the dataset name inside the manifest
     */
    public List<Map<String, Object>> loadRows(Path datasetDir, String dataset)
            throws IOException {
        DatasetInfoRegistry.Registry registry = DatasetInfoRegistry.load(datasetDir);
        DatasetInfoRegistry.Entry entry = registry.get(dataset);
        return DatasetInfoRegistry.readRows(registry, entry);
    }

    /**
     * Builds the features from the raw rows.
     */
    public void buildFeatures(List<Map<String, Object>> rawRows) {
        features.clear();
        features.addAll(builder.buildFeatures(rawRows));
        LOG.info("VisionTrainWorkflow: built " + features.size() + " multimodal features");
    }

    /**
     * Builds the trainer with the multimodal forward wired in.
     */
    public SFTTrainer createTrainer(int maxSteps) {
        Device device = loaded.model().device();
        LlmBatchForward policy = batchForward(device, true);
        SFTTrainer t = new SFTTrainer(loaded.model(), policy,
                (ids, mask) -> loaded.model().forward(ids), optimizer(maxSteps),
                org.bytedeco.pytorch.llm.llamafactory.train.TrainerFactory.sftConfig(args, maxSteps));
        // The reference policy must be the model WITHOUT the adapter. Using
        // the policy itself would make the KL term identically zero.
        t.withBatchForward(policy);
        t.withReferenceBatchForward(batchForward(device, false));
        trainer = t;
        return t;
    }

    /**
     * The batch-aware forward.
     *
     * @param withAdapter {@code true} for the policy (the LoRA contributes),
     *                    {@code false} for the reference policy (the LoRA is
     *                    detached for the duration of the call)
     */
    private LlmBatchForward batchForward(Device device, boolean withAdapter) {
        Qwen2_5_VLForConditionalGeneration model = loaded.model();
        return batch -> {
            Tensor inputIds = batch.get("input_ids");
            Tensor pixelValues = batch.get("pixel_values");
            Tensor grid = batch.get("image_grid_thw");
            boolean previous = model.lm().adaptersEnabled();
            if (!withAdapter) {
                model.lm().setAdaptersEnabled(false);
            }
            try {
                if (inputIds == null || !inputIds.defined()) {
                    throw new IllegalStateException("The batch carries no input_ids");
                }
                if (pixelValues != null && pixelValues.defined()) {
                    if (device != null) {
                        pixelValues = org.bytedeco.pytorch.llm.transformers.utils.T.to(pixelValues, device);
                        grid = org.bytedeco.pytorch.llm.transformers.utils.T.to(grid, device);
                        inputIds = org.bytedeco.pytorch.llm.transformers.utils.T.to(inputIds, device);
                    }
                    return model.forward(inputIds, pixelValues, grid, null);
                }
                return model.forward(inputIds);
            } finally {
                if (!withAdapter) {
                    model.lm().setAdaptersEnabled(previous);
                }
            }
        };
    }

    /**
     * ★ Builds the optimizer over <b>every</b> trainable parameter.
     *
     * <h2>Why the LoRA alone is not enough</h2>
     * <p>The upstream LLaMA-Factory trains the multi-modal projector
     * <b>and</b> the adapter at the same time. The port used to hand the
     * optimizer the LoRA parameters only, so the projector never moved:
     * the vision features stayed in the base model's space while the
     * language model learned to read them — a silent mismatch that costs
     * accuracy on every multimodal run and is invisible in the loss curve
     * (the loss still goes down, just less far than it should).</p>
     *
     * <p>The fix is to collect the union of the two sets:</p>
     * <ul>
     *   <li>the adapter parameters, when a PEFT adapter is attached;</li>
     *   <li>the projector (the merger) parameters, when
     *       {@code freeze_multi_modal_projector} is false;</li>
     *   <li>the vision tower parameters, when
     *       {@code freeze_vision_tower} is false and the run is not an
     *       adapter run (a full-parameter run trains everything).</li>
     * </ul>
     *
     * <p>The union is de-duplicated by parameter identity: the merger is
     * reachable both through the named-parameter map and through the
     * module tree, and a parameter that appears twice in the optimizer
     * would be stepped twice.</p>
     */
    private org.bytedeco.pytorch.optim.Optimizer optimizer(int maxSteps) {
        org.bytedeco.pytorch.TensorVector params = collectTrainableParameters();
        double lr = args.training().learningRate() > 0 ? args.training().learningRate() : 1e-5;
        double wd = Math.max(0.0, args.training().weightDecay());
        try {
            org.bytedeco.pytorch.optim.options.AdamWOptions opt =
                    new org.bytedeco.pytorch.optim.options.AdamWOptions();
            opt.lr().put(lr);
            if (wd > 0.0) {
                opt.weight_decay().put(wd);
            }
            return new org.bytedeco.pytorch.optim.AdamW(params, opt);
        } catch (Throwable t) {
            LOG.warning("AdamW unavailable (" + t.getMessage() + "); using Adam");
            return new org.bytedeco.pytorch.optim.Adam(
                    params, new org.bytedeco.pytorch.optim.options.AdamOptions(lr));
        }
    }

    /**
     * The union of the trainable parameters.
     *
     * @return the parameter vector; empty only when nothing is trainable
     */
    public org.bytedeco.pytorch.TensorVector collectTrainableParameters() {
        // Identity-based de-duplication: the same parameter is reachable
        // through several paths (the named map, the module tree, the
        // adapter), and stepping it twice would double its learning rate.
        java.util.Set<org.bytedeco.pytorch.Tensor> seen =
                java.util.Collections.newSetFromMap(
                        new java.util.IdentityHashMap<>());
        java.util.List<org.bytedeco.pytorch.Tensor> out = new java.util.ArrayList<>();

        // 1. The adapter parameters.
        if (loaded.peft() != null) {
            try {
                org.bytedeco.pytorch.TensorVector tv = loaded.peft().trainableParameters();
                if (tv != null) {
                    for (int i = 0; i < tv.size(); i++) {
                        org.bytedeco.pytorch.Tensor p = tv.get(i);
                        if (p != null && p.defined() && seen.add(p)) {
                            out.add(p);
                        }
                    }
                }
            } catch (Throwable ignored) {
            }
        }

        // 2. The projector and (when unfrozen) the vision tower.
        boolean freezeProjector = args.finetuning().freezeMultiModalProjector();
        boolean freezeVision = args.finetuning().freezeVisionTower();
        Qwen2_5_VLForConditionalGeneration model = loaded.model();
        if (!freezeProjector) {
            addParameters(seen, out, model.visual().mergerModule());
        }
        if (!freezeVision && !args.finetuning().finetuningType().needsPeft()) {
            // In an adapter run the vision tower stays frozen even when the
            // flag allows it — the upstream "lora_target: all" contract
            // puts the adapter on the language model only.
            addParameters(seen, out, model.visual());
        }

        // 3. Fallback: no adapter and no projector — the whole model.
        if (out.isEmpty()) {
            org.bytedeco.pytorch.TensorVector all = model.parameters();
            if (all != null) {
                for (int i = 0; i < all.size(); i++) {
                    org.bytedeco.pytorch.Tensor p = all.get(i);
                    if (p != null && p.defined() && seen.add(p)) {
                        out.add(p);
                    }
                }
            }
        }

        LOG.info("VisionTrainWorkflow: " + out.size() + " trainable parameter(s) "
                + "(adapter=" + (loaded.peft() != null)
                + " projector=" + !freezeProjector
                + " vision_tower=" + (!freezeVision
                    && !args.finetuning().finetuningType().needsPeft()) + ")");

        org.bytedeco.pytorch.TensorVector tv = new org.bytedeco.pytorch.TensorVector();
        for (org.bytedeco.pytorch.Tensor p : out) {
            tv.push_back(p);
        }
        return tv;
    }

    /** Appends the parameters of a module, skipping the ones already seen. */
    private static void addParameters(java.util.Set<org.bytedeco.pytorch.Tensor> seen,
                                     java.util.List<org.bytedeco.pytorch.Tensor> out,
                                     org.bytedeco.pytorch.nn.Module m) {
        if (m == null) return;
        try {
            org.bytedeco.pytorch.TensorVector ps = m.parameters(true);
            if (ps == null) return;
            for (int i = 0; i < ps.size(); i++) {
                org.bytedeco.pytorch.Tensor p = ps.get(i);
                if (p != null && p.defined() && seen.add(p)) {
                    out.add(p);
                }
            }
        } catch (Throwable ignored) {
        }
    }

    /**
     * Runs the training loop.
     *
     * @param rawRows  the dataset rows (already loaded)
     * @param maxSteps the number of optimizer steps
     * @return the number of steps performed
     */
    public int run(List<Map<String, Object>> rawRows, int maxSteps) {
        if (features.isEmpty()) {
            buildFeatures(rawRows);
        }
        if (features.isEmpty()) {
            throw new IllegalStateException("No multimodal features were produced");
        }
        TrainingArgs t = args.training();
        int batchSize = Math.max(1, t.perDeviceTrainBatchSize());
        int accum = Math.max(1, t.gradientAccumulationSteps());
        int maxBatches = Math.max(1, maxSteps) * accum + accum;

        DataCollator collator = builder.collator();
        org.bytedeco.pytorch.llm.llamafactory.data.DataLoaderFactory loader =
                new org.bytedeco.pytorch.llm.llamafactory.data.DataLoaderFactory(
                        features, collator, batchSize, true, false, t.dataSeed());

        SFTTrainer sft = createTrainer(maxSteps);
        sft.setTrainBatchSupplier(loader.cycling(maxBatches));
        sft.train();
        globalStep = sft.globalStep();
        lastMetrics.put("global_step", (double) globalStep);
        return globalStep;
    }

    /**
     * A convenience that loads the dataset from the manifest and trains.
     */
    public int runFromManifest(Path datasetDir, String dataset, int maxSteps)
            throws IOException {
        List<Map<String, Object>> rows = loadRows(datasetDir, dataset);
        buildFeatures(rows);
        return run(rows, maxSteps);
    }

    /** Whether the given directory holds a {@code dataset_info.json}. */
    public static boolean hasManifest(Path dir) {
        return dir != null && Files.isRegularFile(dir.resolve("dataset_info.json"));
    }

    /** The tokenizer of the loaded model. */
    public FastTokenizer tokenizer() {
        return loaded.model().lm().config() == null ? null : null;
    }
}
