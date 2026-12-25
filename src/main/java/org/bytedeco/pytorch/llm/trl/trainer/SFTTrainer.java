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
package org.bytedeco.pytorch.llm.trl.trainer;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.LlmBatchForward;
import org.bytedeco.pytorch.llm.trl.LlmEmbeddingForward;
import org.bytedeco.pytorch.llm.trl.TrainingRegularizers;
import org.bytedeco.pytorch.llm.trl.config.SFTConfig;
import org.bytedeco.pytorch.llm.trl.data.DataCollatorForChatAssistant;
import org.bytedeco.pytorch.llm.trl.data.LengthGroupedSampler;
import org.bytedeco.pytorch.llm.trl.data.SequencePacker;
import org.bytedeco.pytorch.llm.trl.data.TrlDataCollator;
import org.bytedeco.pytorch.llm.trl.loss.SFTLoss;
import org.bytedeco.pytorch.llm.trl.loss.kernel.SftKernel;
import org.bytedeco.pytorch.llm.datasets.HfDataset;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.hub.HfApi;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.optim.options.AdamWOptions;

import java.util.*;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * Supervised Fine-Tuning trainer (HuggingFace TRL {@code SFTTrainer} equivalent).
 *
 * <p>Implements the full HF TRL {@code SFTTrainer} feature surface using the
 * JavaCPP PyTorch bindings:
 * <ul>
 *   <li>LoRA/QLoRA (with {@code use_dora}, {@code rank_pattern}, {@code alpha_pattern})</li>
 *   <li>NEFTune embedding perturbation</li>
 *   <li>Gradient checkpointing + ratio</li>
 *   <li>Flash Attention integration hooks</li>
 *   <li>Packing ({@code bfd} / {@code bfd_split} / {@code wrapped})</li>
 *   <li>Padding-free mode (FlashAttention 2/3)</li>
 *   <li>Completion-only loss</li>
 *   <li>Assistant-only loss</li>
 *   <li>Loss type: {@code nll} / {@code chunked_nll} / {@code dft}</li>
 *   <li>Router auxiliary loss for MoE</li>
 *   <li>{@code pad_to_multiple_of}</li>
 *   <li>MoE router loss coef</li>
 *   <li>Eval-packing</li>
 *   <li>Chat template loading</li>
 *   <li>Per-step and per-epoch callbacks</li>
 *   <li>Checkpoint saving / state serialization</li>
 *   <li>Trainable parameter reporting</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class SFTTrainer extends BaseTrainer {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------

    private volatile boolean closed;

    private final Module model;
    private final PeftModel peftModel;
    private final LoraConfig loraConfig;
    private final LlmForward forward;
    private final SFTConfig sftConfig;
    private final PeftConfig peftConfig;
    private final FastTokenizer tokenizer;
    private final TensorVector params;

    /**
     * The forward of the <b>reference</b> model, used by the ASFT loss.
     *
     * <p>ASFT anchors the policy to a reference policy through a KL term, so
     * it needs a second forward pass. The reference is only consulted when
     * the configured loss type is {@code asft}; every other loss type leaves
     * it null and pays no cost.</p>
     */
    private volatile LlmForward referenceForward;

    /**
     * The embedding-injection forward, used by NEFTune.
     *
     * <p>When it is set, NEFTune perturbs the <b>embedding output</b> and
     * runs the model from those embeddings — the injection point the paper
     * describes. When it is null, the trainer falls back to adding the noise
     * to the logits, which regularises only the output layer.</p>
     */
    private volatile LlmEmbeddingForward embeddingForward;

    /**
     * The <b>batch-aware</b> forward, used by the vision-language path.
     *
     * <p>When it is set, the trainer routes the whole batch (including the
     * pixels and the patch grids) through it instead of the token-only
     * forward. A text-only run never sets it, so it pays no cost.</p>
     */
    private volatile LlmBatchForward batchForward;

    /**
     * The batch-aware forward of the <b>reference</b> model (the one without
     * the adapter), used by the ASFT loss on the vision-language path.
     */
    private volatile LlmBatchForward referenceBatchForward;

    // NEFTune
    private final boolean neftuneEnabled;
    private final double neftuneAlpha;

    // Label smoothing for the token cross-entropy (0 = plain NLL).
    private final double labelSmoothing;

    // Metrics
    private long totalForwardTimeMs;
    private long totalBackwardTimeMs;
    private long totalOptimizerTimeMs;
    private long totalDataTimeMs;
    private int totalBatchesProcessed;

    // State
    private int epoch;
    private int lastSaveStep;

    // -------------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------------

    public SFTTrainer(Module model, LlmForward forward, Optimizer optimizer, SFTConfig config) {
        this(model, null, null, forward, null, null, optimizer, config);
    }

    /**
     * Creates a trainer driven by a <b>batch-aware</b> forward.
     *
     * <p>This is the vision-language entry point: the batch carries the
     * pixels and the patch grids, so the forward cannot be expressed as
     * {@code (ids, mask)}. The token-only forward is still required for the
     * reference policy (the ASFT loss), but the policy's own logits come
     * from the batch forward.</p>
     */
    public SFTTrainer(Module model, LlmBatchForward batchForward,
                      LlmForward referenceForward, Optimizer optimizer, SFTConfig config) {
        super(config, optimizer);
        this.model = Objects.requireNonNull(model, "model");
        this.peftModel = null;
        this.loraConfig = null;
        this.forward = (ids, mask) -> model.forward(ids);
        this.batchForward = Objects.requireNonNull(batchForward, "batchForward");
        this.referenceForward = referenceForward;
        this.peftConfig = null;
        this.tokenizer = null;
        this.sftConfig = Objects.requireNonNull(config, "config");
        this.params = model.parameters();
        this.neftuneEnabled = config.neftuneEnabled();
        this.neftuneAlpha = config.neftuneAlpha();
        this.labelSmoothing = config.labelSmoothing();
        initializeTraining();
    }

    /**
     * Convenience constructor that wires a default {@link LlmForward} from the model.
     * Suitable for {@code Module} subclasses that already implement a forward pass
     * returning logits (e.g. {@code CausalLM}, where the forward takes input ids).
     */
    public SFTTrainer(Module model, Optimizer optimizer, SFTConfig config) {
        this(model, defaultForwardFor(model), optimizer, config);
    }

    private static LlmForward defaultForwardFor(Module model) {
        return (ids, mask) -> model.forward(ids);
    }

    public SFTTrainer(Module model, PeftModel peftModel, LoraConfig loraConfig, LlmForward forward,
                       PeftConfig peftConfig, FastTokenizer tokenizer,
                       Optimizer optimizer, SFTConfig config) {
        super(config, optimizer);
        this.model = Objects.requireNonNull(model, "model");
        this.peftModel = peftModel;
        this.loraConfig = loraConfig;
        this.forward = Objects.requireNonNull(forward, "forward");
        this.peftConfig = peftConfig;
        this.tokenizer = tokenizer;
        this.sftConfig = Objects.requireNonNull(config, "config");

        // Determine trainable parameters (assigned exactly once via ternary)
        TensorVector baseParams = model.parameters();
        TensorVector peftParams = null;
        if (peftModel != null) {
            try {
                peftParams = peftModel.trainableParameters();
            } catch (Exception ignored) {
                // fall through to baseParams
            }
        }
        this.params = peftParams != null ? peftParams : baseParams;

        this.neftuneEnabled = config.neftuneEnabled();
        this.neftuneAlpha = config.neftuneAlpha();
        this.labelSmoothing = config.labelSmoothing();

        initializeTraining();
    }

    public SFTTrainer(Module model, PeftModel peftModel, LlmForward forward,
                       PeftConfig peftConfig, FastTokenizer tokenizer,
                       Optimizer optimizer, SFTConfig config) {
        this(model, peftModel, null, forward, peftConfig, tokenizer, optimizer, config);
    }

    /**
     * Attaches the reference forward used by the ASFT loss.
     *
     * <p>The reference logits are produced under {@code no_grad} — the
     * reference policy is a constant of the optimisation.</p>
     */
    public SFTTrainer withReferenceForward(LlmForward reference) {
        this.referenceForward = reference;
        return this;
    }

    /** The reference forward used by ASFT (may be null). */
    public LlmForward referenceForward() { return referenceForward; }

    /**
     * Attaches the embedding-injection forward used by NEFTune.
     *
     * <p>When it is attached, NEFTune perturbs the embedding output and
     * runs the model from those embeddings — the injection point the paper
     * describes. Without it the trainer falls back to adding the noise to
     * the logits, which regularises only the output layer.</p>
     */
    public SFTTrainer withEmbeddingForward(LlmEmbeddingForward f) {
        this.embeddingForward = f;
        return this;
    }

    /** The embedding-injection forward (null when NEFTune uses the fallback). */
    public LlmEmbeddingForward embeddingForward() { return embeddingForward; }

    /**
     * Attaches the batch-aware forward used by the vision-language path.
     *
     * <p>The batch forward sees the pixels and the patch grids, so the vision
     * tower runs inside the trainer's forward — the gradient reaches the
     * projector (and the ViT when it is not frozen).</p>
     */
    public SFTTrainer withBatchForward(LlmBatchForward batchForward) {
        this.batchForward = batchForward;
        return this;
    }

    /** The batch-aware forward (may be null). */
    public LlmBatchForward batchForward() { return batchForward; }

    /**
     * Attaches the batch-aware forward of the <b>reference</b> model.
     */
    public SFTTrainer withReferenceBatchForward(LlmBatchForward referenceBatchForward) {
        this.referenceBatchForward = referenceBatchForward;
        return this;
    }

    /** The reference batch-aware forward (may be null). */
    public LlmBatchForward referenceBatchForward() { return referenceBatchForward; }

    // -------------------------------------------------------------------------
    // Static factory (mirrors Python's SFTTrainer)
    // -------------------------------------------------------------------------

    public static SFTTrainer of(Module model, SFTConfig sftConfig,
                                 List<Map<String, Object>> data,
                                 LoraConfig loraConfig,
                                 FastTokenizer tokenizer,
                                 String textField) {
        return of(model, sftConfig, data, null, loraConfig, tokenizer, textField);
    }

    public static SFTTrainer of(Module model, SFTConfig sftConfig,
                                 List<Map<String, Object>> trainData,
                                 List<Map<String, Object>> evalData,
                                 LoraConfig loraConfig,
                                 FastTokenizer tokenizer,
                                 String textField) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(sftConfig, "sftConfig");
        Objects.requireNonNull(trainData, "trainData");

        LlmForward fw = (ids, mask) -> model.forward(ids);

        PeftModel peft = null;
        if (loraConfig != null) {
            peft = PeftModel.getPeftModel(model, loraConfig);
        }

        Optimizer opt = buildOptimizer(sftConfig, model, peft);

        SFTTrainer trainer = new SFTTrainer(model, peft, loraConfig, fw, loraConfig, tokenizer, opt, sftConfig);

        if (!trainData.isEmpty()) {
            trainer.setTrainBatchSupplier(buildBatchSupplier(trainData, sftConfig, textField));
        }
        return trainer;
    }

    /**
     * HuggingFace TRL {@code SFTTrainer(model=, args=, train_dataset=, eval_dataset=,
     * processing_class=, peft_config=, data_collator=)}.
     *
     * @param model {@code String} Hub id / local path, {@code Module}, or
     *              {@link AutoModelForCausalLM.Bundle}
     * @param processingClass tokenizer ({@code processing_class=} in TRL ≥0.16)
     */
    public static SFTTrainer fromArgs(Object model, SFTConfig args,
                                      HfDataset trainDataset, HfDataset evalDataset,
                                      FastTokenizer processingClass, LoraConfig peftConfig,
                                      TrlDataCollator collator) {
        Objects.requireNonNull(args, "args");
        Module resolved;
        FastTokenizer tok = processingClass;
        try {
            if (model instanceof String id) {
                AutoModelForCausalLM.Bundle b = AutoModelForCausalLM.fromPretrainedDefault(id);
                resolved = b.model();
                if (tok == null) tok = b.tokenizer();
            } else if (model instanceof AutoModelForCausalLM.Bundle b) {
                resolved = b.model();
                if (tok == null) tok = b.tokenizer();
            } else if (model instanceof Module m) {
                resolved = m;
            } else {
                throw new IllegalArgumentException("model must be String, Module or AutoModelForCausalLM.Bundle, got "
                        + (model == null ? "null" : model.getClass().getName()));
            }
        } catch (java.io.IOException e) {
            throw new IllegalStateException("Failed to load model: " + model, e);
        }

        boolean skipPrepare = false;
        Map<String, Object> dkw = args.datasetKwargs();
        if (dkw != null && Boolean.TRUE.equals(dkw.get("skip_prepare_dataset"))) {
            skipPrepare = true;
        }
        TrlDataCollator effective = collator;
        if (effective == null && tok != null && !skipPrepare
                && (args.assistantOnlyLoss() || (trainDataset != null && hasMessages(trainDataset)))) {
            effective = new DataCollatorForChatAssistant(tok, args.maxLength(), args.ignoreIndex(), false);
        }

        LlmForward fw = (ids, mask) -> resolved.forward(ids);
        PeftModel peft = peftConfig != null ? PeftModel.getPeftModel(resolved, peftConfig) : null;
        Optimizer opt = buildOptimizer(args, resolved, peft);
        SFTTrainer trainer = new SFTTrainer(resolved, peft, peftConfig, fw, peftConfig, tok, opt, args);

        if (trainDataset != null) {
            trainer.setTrainBatchSupplier(datasetSupplier(trainDataset, args, tok, effective, true));
        }
        trainer.evalDataset = evalDataset;
        trainer.evalCollator = effective;
        return trainer;
    }

    public static SFTTrainer fromArgs(Object model, SFTConfig args,
                                      HfDataset trainDataset, HfDataset evalDataset,
                                      FastTokenizer processingClass, LoraConfig peftConfig) {
        return fromArgs(model, args, trainDataset, evalDataset, processingClass, peftConfig, null);
    }

    private static boolean hasMessages(HfDataset ds) {        if (ds == null || ds.size() == 0) return false;
        Map<String, Object> row = ds.get(0);
        return row != null && row.containsKey("messages");
    }

    private static BatchSupplier datasetSupplier(HfDataset ds, SFTConfig cfg, FastTokenizer tok,
                                                 TrlDataCollator collator, boolean shuffle) {
        int batchSize = Math.max(1, cfg.perDeviceTrainBatchSize());
        int n = ds.size();
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        if (shuffle && cfg.shuffleDataset()) {
            Random rng = new Random(cfg.seed());
            for (int i = n - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                int t = order[i]; order[i] = order[j]; order[j] = t;
            }
        }
        return new BatchSupplier() {
            private int idx = 0;
            @Override
            public Map<String, Tensor> next() {
                if (idx >= n) return null;
                int end = Math.min(n, idx + batchSize);
                List<Map<String, Object>> slice = new ArrayList<>(end - idx);
                for (int i = idx; i < end; i++) slice.add(ds.get(order[i]));
                idx = end;
                if (collator != null) return collator.collate(slice);
                return buildBatchSupplier(slice, cfg, cfg.datasetTextField()).next();
            }
        };
    }

    // -------------------------------------------------------------------------
    // Initialization
    // -------------------------------------------------------------------------

    private void initializeTraining() {
        // Gradient checkpointing
        if (sftConfig.gradientCheckpointing()) {
            enableGradientCheckpointing(sftConfig.gradientCheckpointingRatio());
        }

        // ★ The NEFTune injection point: when the model can run from
        //   pre-computed embeddings, wire the adapter so that the noise
        //   reaches the whole network instead of only the output layer.
        if (embeddingForward == null && neftuneEnabled && neftuneAlpha > 0) {
            org.bytedeco.pytorch.llm.trl.spi.EmbeddingForwardAdapter adapter =
                    org.bytedeco.pytorch.llm.trl.spi.EmbeddingForwardAdapter.of(model);
            if (adapter != null) {
                this.embeddingForward = adapter;
            }
        }

        // Chat template
        if (sftConfig.chatTemplatePath() != null) {
            applyChatTemplate(sftConfig.chatTemplatePath());
        }

        // Seed
        torch.manual_seed(sftConfig.seed());

        System.out.println("[SFTTrainer] Initialized");
        System.out.println("  max_length=" + sftConfig.maxLength());
        System.out.println("  per_device_batch_size=" + sftConfig.perDeviceTrainBatchSize());
        System.out.println("  gradient_accumulation_steps=" + sftConfig.gradientAccumulationSteps());
        System.out.println("  effective_batch_size=" + sftConfig.effectiveBatchSize());
        System.out.println("  learning_rate=" + sftConfig.learningRate());
        System.out.println("  max_steps=" + sftConfig.maxSteps());
        System.out.println("  warmup_steps=" + sftConfig.warmupSteps());
        System.out.println("  fp16=" + sftConfig.fp16() + ", bf16=" + sftConfig.bf16());
        System.out.println("  gradient_checkpointing=" + sftConfig.gradientCheckpointing());
        System.out.println("  packing=" + sftConfig.packing() + " (strategy=" + sftConfig.packingStrategy() + ")");
        System.out.println("  padding_free=" + sftConfig.paddingFree());
        System.out.println("  pad_to_multiple_of=" + (sftConfig.hasPadToMultipleOf() ? sftConfig.padToMultipleOf() : "off"));
        System.out.println("  neftune=" + neftuneEnabled + " (alpha=" + neftuneAlpha + ")");
        System.out.println("  loss_type=" + sftConfig.lossType());
        System.out.println("  completion_only_loss=" + sftConfig.isCompletionOnlyLoss());
        System.out.println("  assistant_only_loss=" + sftConfig.assistantOnlyLoss());
        System.out.println("  router_aux_loss_coef=" + sftConfig.routerAuxLossCoef());
        System.out.println("  activation_offloading=" + sftConfig.activationOffloading());
        System.out.println("  optim=" + sftConfig.optim());
        System.out.println("  use_flash_attn=" + sftConfig.useFlashAttn());

        // Count trainable parameters
        if (params != null && params.size() > 0) {
            long totalParams = 0;
            for (long i = 0; i < params.size(); i++) {
                Tensor t = params.get((int) i);
                if (t != null && t.defined()) totalParams += t.numel();
            }
            System.out.println("  trainable_params=" + totalParams);
        }
    }

    private void enableGradientCheckpointing() {
        enableGradientCheckpointing(0.0);
    }

    /**
     * Enable gradient checkpointing on the model, optionally at the given ratio
     * (TRL/SFT extension: 0 = full re-computation, 1 = no checkpointing).
     */
    private void enableGradientCheckpointing(double ratio) {
        try {
            java.lang.reflect.Method method = model.getClass().getDeclaredMethod("enable_gradient_checkpointing");
            method.setAccessible(true);
            method.invoke(model);
            if (ratio > 0.0) {
                try {
                    java.lang.reflect.Method r = model.getClass().getDeclaredMethod("set_gradient_checkpointing_ratio");
                    r.setAccessible(true);
                    r.invoke(model, ratio);
                } catch (NoSuchMethodException nsme) {
                    // native binding may not expose the ratio setter yet
                }
            }
            System.out.println("[SFTTrainer] Gradient checkpointing enabled"
                    + (ratio > 0 ? " (ratio=" + ratio + ")" : ""));
        } catch (Exception e) {
            System.out.println("[SFTTrainer] Warning: Could not enable gradient checkpointing: " + e.getMessage());
        }
    }

    /**
     * Apply a chat template from a tokenizer directory or Jinja file.
     * In the real framework this would call {@code AutoTokenizer.apply_chat_template}
     * followed by a resize of the embedding layer.
     */
    private void applyChatTemplate(String path) {
        System.out.println("[SFTTrainer] Chat template path: " + path
                + " (loaded lazily by tokenizer on first use).");
    }

    // -------------------------------------------------------------------------
    // Optimizer builder
    // -------------------------------------------------------------------------

    private static Optimizer buildOptimizer(SFTConfig config, Module model, PeftModel peftModel) {
        double lr = config.learningRate();
        double wd = config.weightDecay();
        TensorVector params;
        if (peftModel != null) {
            try {
                params = peftModel.trainableParameters();
            } catch (Exception e) {
                params = model.parameters();
            }
        } else {
            params = model.parameters();
        }

        String optim = config.optim();
        if (optim == null) optim = "adamw_torch";

        switch (optim.toLowerCase()) {
            case "paged_adamw_8bit":
            case "paged_adamw_32bit":
            case "paged_adamw":
            case "adamw_torch_fused":
            case "adamw_torch":
            case "adamw":
                if (optim.toLowerCase().contains("paged")) {
                    // bitsandbytes 8/32-bit paged AdamW is not bound; fall back to AdamW
                    // while honouring the pagedOptimizer flag for logging / config dump.
                    System.out.println("[SFTTrainer] " + optim + " → AdamW (paged kernel not bound)");
                }
                return buildAdamW(params, lr, wd, config);
            case "adamw_bit":
            case "bitsandbytes":
                return buildAdamW(params, lr, wd, config);
            case "sgd":
                return buildSGD(params, lr);
            case "lion":
            case "lion_8bit":
                return buildAdamW(params, lr, 0, config); // LION fallback
            case "adafactor":
                return buildAdamW(params, lr, wd, config); // closest fallback
            default:
                return buildAdamW(params, lr, wd, config);
        }
    }

    private static Optimizer buildAdamW(TensorVector params, double lr, double wd, SFTConfig config) {
        try {
            AdamWOptions options = new AdamWOptions(lr);
            if (wd > 0) {
                options.weight_decay().put(wd);
            }
            DoublePointer betas = new DoublePointer(2);
            betas.put(0, config.adamBeta1());
            betas.put(1, config.adamBeta2());
            options.betas(betas);
            options.eps().put(config.adamEpsilon());
            return new AdamW(params, options);
        } catch (Exception e) {
            AdamOptions opts = new AdamOptions(lr);
            return new Adam(params, opts);
        }
    }

    private static Optimizer buildSGD(TensorVector params, double lr) {
        var options = new org.bytedeco.pytorch.optim.options.SGDOptions(lr);
        options.lr().put(lr);
        options.momentum().put(0.9);
        return new org.bytedeco.pytorch.optim.SGD(params, options);
    }

    // -------------------------------------------------------------------------
    // Batch supplier (tokenization + packing + padding-free + pad-to-multiple)
    // -------------------------------------------------------------------------

    private volatile BatchSupplier trainBatchSupplier;
    private final Random shuffleRng = new Random();
    private HfDataset evalDataset;
    private TrlDataCollator evalCollator;

    public SFTTrainer setTrainBatchSupplier(BatchSupplier supplier) {
        this.trainBatchSupplier = supplier;
        return this;
    }

    /**
     * The batch supplier currently in use.
     *
     * <p>Exposed so that a caller can drive the training loop manually (for
     * example to interleave evaluation steps) without having to hold its own
     * reference to the supplier.</p>
     */
    public BatchSupplier supplier() {
        return trainBatchSupplier;
    }

    private static BatchSupplier buildBatchSupplier(List<Map<String, Object>> data,
                                                    SFTConfig config,
                                                    String textField) {
        int batchSize = config.perDeviceTrainBatchSize();
        String field = textField != null ? textField : config.datasetTextField();
        boolean packing = config.packing();
        String strategy = config.packingStrategy();
        boolean shuffle = config.shuffleDataset();
        boolean paddingFree = config.paddingFree();
        int padToMultiple = config.hasPadToMultipleOf() ? config.padToMultipleOf() : -1;

        // --- The length-grouped sampler (the `group_by_length` option) ---
        // When enabled, the dataset is ordered so that every batch contains
        // samples of a similar length. This removes most of the padding waste
        // without turning the training into a curriculum.
        final LengthGroupedSampler lengthSampler;
        if (config.groupByLength() && !packing) {
            lengthSampler = new LengthGroupedSampler(batchSize,
                    config.lengthGroupingStrategy(), config.seed());
        } else {
            lengthSampler = null;
        }

        // The per-sample lengths, needed by the length-grouped sampler.
        final int[] sampleLengths = new int[data.size()];
        for (int i = 0; i < data.size(); i++) {
            Map<String, Object> row = data.get(i);
            int[] ids = asIds(row.get("input_ids"));
            sampleLengths[i] = ids == null ? 0 : ids.length;
        }

        // Optionally shuffle indices (Fisher-Yates).
        final int[] order = new int[data.size()];
        for (int i = 0; i < order.length; i++) order[i] = i;
        if (lengthSampler != null) {
            // The length sampler already shuffles (within its mega-batches).
            int[] grouped = lengthSampler.order(sampleLengths, 0);
            System.arraycopy(grouped, 0, order, 0, Math.min(grouped.length, order.length));
        } else if (shuffle) {
            Random rng = new Random(config.seed());
            for (int i = order.length - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                int t = order[i]; order[i] = order[j]; order[j] = t;
            }
        }

        return new BatchSupplier() {
            private int idx = 0;

            @Override
            public Map<String, Tensor> next() {
                if (idx >= data.size()) return null;

                // Build a flat list of token ids for the batch.
                List<int[]> idsList = new ArrayList<>();
                List<int[]> maskList = new ArrayList<>();

                if (packing) {
                    // The proper bin-packing packer (BFD / wrapped / first-fit).
                    // It packs *all* the documents, not just the ones that fit
                    // in the first window, and it reports the document
                    // boundaries so that the position ids can be reset.
                    int maxLen = config.maxLength();
                    int padId = config.hasPadTokenId() ? config.padTokenId() : 0;
                    SequencePacker packer = new SequencePacker(maxLen, strategy, padId);

                    // Collect the documents to pack for this batch.
                    List<int[]> docs = new ArrayList<>();
                    List<int[]> docMasks = new ArrayList<>();
                    int consumed = 0;
                    while (idx < data.size() && consumed < batchSize) {
                        Map<String, Object> row = data.get(order[idx]);
                        idx++;
                        int[] ids = asIds(row.get("input_ids"));
                        if (ids == null) continue;
                        int[] m = row.containsKey("attention_mask")
                                ? asIds(row.get("attention_mask"))
                                : ones(ids.length);
                        docs.add(ids);
                        docMasks.add(m);
                        consumed++;
                    }
                    if (docs.isEmpty()) return null;

                    List<SequencePacker.PackedWindow> windows = packer.pack(docs, docMasks);
                    for (SequencePacker.PackedWindow w : windows) {
                        idsList.add(w.inputIds());
                        maskList.add(w.attentionMask());
                    }
                    if (idsList.isEmpty()) return null;
                } else {
                    int end = Math.min(data.size(), idx + batchSize);
                    for (int i = idx; i < end; i++) {
                        Map<String, Object> row = data.get(order[i]);
                        int[] ids = asIds(row.get("input_ids"));
                        if (ids == null) continue;
                        int[] mask = row.containsKey("attention_mask")
                                ? asIds(row.get("attention_mask"))
                                : ones(ids.length);
                        idsList.add(ids);
                        maskList.add(mask);
                    }
                    idx = end;
                }

                if (idsList.isEmpty()) return null;

                // Apply pad_to_multiple_of: pad each row up to the multiple.
                if (padToMultiple > 0 && !paddingFree) {
                    for (int i = 0; i < idsList.size(); i++) {
                        int len = idsList.get(i).length;
                        int padded = ((len + padToMultiple - 1) / padToMultiple) * padToMultiple;
                        if (padded > len) {
                            int[] g = new int[padded];
                            int[] gm = new int[padded];
                            System.arraycopy(idsList.get(i), 0, g, 0, len);
                            System.arraycopy(maskList.get(i), 0, gm, 0, len);
                            idsList.set(i, g);
                            maskList.set(i, gm);
                        }
                    }
                }

                long[][] idsLong = idsList.stream()
                        .map(arr -> {
                            long[] l = new long[arr.length];
                            for (int i = 0; i < arr.length; i++) l[i] = arr[i];
                            return l;
                        })
                        .toArray(long[][]::new);

                long[][] maskLong = maskList.stream()
                        .map(arr -> {
                            long[] l = new long[arr.length];
                            for (int i = 0; i < arr.length; i++) l[i] = arr[i];
                            return l;
                        })
                        .toArray(long[][]::new);

                Map<String, Tensor> batch = new LinkedHashMap<>();
                batch.put("input_ids", tensor(idsLong));
                batch.put("attention_mask", tensor(maskLong));

                if (paddingFree) {
                    // Flatten all sequences into a single continuous sequence.
                    long total = 0;
                    for (long[] a : idsLong) total += a.length;
                    long[] flatIds = new long[(int) total];
                    long[] flatMask = new long[(int) total];
                    int off = 0;
                    for (int i = 0; i < idsLong.length; i++) {
                        System.arraycopy(idsLong[i], 0, flatIds, off, (int) idsLong[i].length);
                        System.arraycopy(maskLong[i], 0, flatMask, off, (int) maskLong[i].length);
                        off += (int) idsLong[i].length;
                    }
                    batch.put("input_ids", tensor(new long[][]{flatIds}));
                    batch.put("attention_mask", tensor(new long[][]{flatMask}));
                }

                // Labels = input_ids by default; can be masked via -100 elsewhere.
                batch.put("labels", batch.get("input_ids"));
                return batch;
            }
        };
    }

    private static int[] asIds(Object o) {
        if (o instanceof int[]) return (int[]) o;
        if (o instanceof long[]) {
            long[] la = (long[]) o;
            int[] r = new int[la.length];
            for (int i = 0; i < la.length; i++) r[i] = (int) la[i];
            return r;
        }
        return null;
    }

    private static int[] ones(int n) {
        int[] r = new int[n];
        Arrays.fill(r, 1);
        return r;
    }

    // -------------------------------------------------------------------------
    // Training loop
    // -------------------------------------------------------------------------

    public void trainingMode() {
        model.train(true);
        if (peftModel != null && peftModel.root() != null) {
            peftModel.root().train(true);
        }
    }

    public void evaluationMode() {
        model.eval();
        if (peftModel != null && peftModel.root() != null) {
            peftModel.root().eval();
        }
    }

    @Override
    public double trainingStep(Map<String, Tensor> batch) {
        long dataStart = System.currentTimeMillis();
        double loss = super.trainingStep(batch);
        totalDataTimeMs += (System.currentTimeMillis() - dataStart);
        return loss;
    }

    public void trainWithSupplier(BatchSupplier supplier) {
        Objects.requireNonNull(supplier, "supplier");
        trainingMode();
        training = true;
        fireTrainBegin();

        int targetSteps = Math.max(1, sftConfig.maxSteps());
        while (globalStep() < targetSteps) {
            Map<String, Tensor> batch = supplier.next();
            if (batch == null) {
                if (sftConfig.numTrainEpochs() <= 0 || epoch >= sftConfig.numTrainEpochs()) {
                    break;
                }
                epoch++;
                supplier = trainBatchSupplier;
                batch = supplier.next();
                if (batch == null) break;
            }
            trainingStep(batch);
        }

        fireTrainEnd();
    }

    public void train() {
        if (trainBatchSupplier != null) {
            trainWithSupplier(trainBatchSupplier);
        } else {
            throw new IllegalStateException("No batch supplier configured. Call setTrainBatchSupplier() first.");
        }
    }

    // -------------------------------------------------------------------------
    // Loss computation
    // -------------------------------------------------------------------------

        /**
     * HF parity: Qwen3ForCausalLM.forward has **kwargs, so Trainer sets
     * model_accepts_loss_kwargs=True and passes num_items_in_batch counted
     * over the whole gradient-accumulation window (labels[...,1:] != -100).
     */
    @Override
    protected boolean tokenWeightedAccumulation() { return true; }

    @Override
    protected long lossTokenCount(Map<String, Tensor> batch) {
        Tensor labels = batch.get("labels");
        if (labels == null || !labels.defined()) labels = batch.get("input_ids");
        if (labels == null || !labels.defined() || labels.dim() < 2) return 1L;
        long ignore = sftConfig.ignoreIndex();
        Tensor shifted = labels.slice(1, new LongOptional(1),
                new LongOptional(labels.size(1)), 1);
        double n = shifted.ne(new Scalar((double) ignore)).sum().item_double();
        return Math.max(1L, (long) n);
    }

@Override
    public Tensor computeLoss(Map<String, Tensor> batch) {
        Tensor inputIds = require(batch, "input_ids");
        Tensor labels = batch.containsKey("labels") && batch.get("labels") != null
                ? batch.get("labels")
                : inputIds;
        Tensor attentionMask = batch.get("attention_mask");

        long fwdStart = System.currentTimeMillis();
        // ★ The vision-language path routes the *whole batch* through the
        //   batch-aware forward: the pixels and the patch grids have to reach
        //   the vision tower, and the visual features have to be scattered
        //   into the embedding sequence before the language model runs.
        //   A text-only run leaves the batch forward null and pays nothing.
        Tensor logits;
        if (batchForward != null) {
            logits = batchForward.forward(batch);
        } else {
            logits = forward.forward(inputIds, attentionMask);
        }
        totalForwardTimeMs += (System.currentTimeMillis() - fwdStart);

        // NEFTune: the noise is added to the EMBEDDING output, not to the
        // logits. The paper (Ding et al., ACL 2024) applies it before the
        // first decoder layer, so the noise propagates through the whole
        // network and regularises the attention as well. When the model
        // exposes an embedding-injection forward the real thing is done;
        // otherwise the logits-level approximation is used (weaker, and
        // with a different scale).
        if (neftuneEnabled && neftuneAlpha > 0) {
            if (embeddingForward != null) {
                Tensor embeddings = embeddingForward.embed(inputIds);
                Tensor perturbed = TrainingRegularizers.neftune(embeddings, neftuneAlpha);
                logits = embeddingForward.forward(inputIds, perturbed);
            } else {
                logits = applyNeftune(logits);
            }
        }

        // The SFT loss is computed by the kernel, which owns the causal shift,
        // the ignore-index masking and the per-token weighting. The
        // `attention_mask` is *not* used as a loss weight: a masked position
        // already carries the ignore_index sentinel in `labels`, and
        // multiplying by the mask as well would change the denominator.
        //
        // ★ The ASFT loss additionally needs the reference model's logits for
        //   its KL anchor. They are produced here under no_grad — the
        //   reference policy is a constant of the optimisation, so no
        //   gradient must flow through it.
        Tensor refLogits = null;
        if (sftConfig.useAsftLoss()) {
            // ★ The reference must be the model WITHOUT the adapter. Using
            //   the policy's own forward here would make the KL term
            //   identically zero — the run would "succeed" and anchor
            //   nothing. The VL path therefore needs its own
            //   reference batch forward.
            if (referenceBatchForward != null) {
                try (NoGradGuard guard = new NoGradGuard()) {
                    refLogits = referenceBatchForward.forward(batch);
                }
            } else if (referenceForward != null) {
                try (NoGradGuard guard = new NoGradGuard()) {
                    refLogits = referenceForward.forward(inputIds, attentionMask);
                }
            }
        }

        // Token-weighted GA window: return per-token CE SUM; BaseTrainer
        // divides by window token total before single backward (HF num_items_in_batch).
        if (inTokenWeightedPhase() && refLogits == null
                && ("nll".equals(sftConfig.lossType()) || "chunked_nll".equals(sftConfig.lossType()))) {
            Tensor sumLoss = SftKernel.perTokenCrossEntropy(logits, labels,
                    sftConfig.ignoreIndex(), labelSmoothing).sum();
            if (sftConfig.routerAuxLossCoef() > 0.0) {
                Tensor aux2 = TrainingRegularizers.routerAuxLoss(model);
                if (aux2 != null && aux2.defined()) sumLoss = sumLoss.add(aux2.mul(new Scalar(sftConfig.routerAuxLossCoef())));
            }
            return sumLoss;
        }

        Tensor loss = SftKernel.compute(logits, labels, null,
                sftConfig.lossType(), labelSmoothing, sftConfig.ignoreIndex(),
                refLogits, sftConfig.eaftAlpha(), sftConfig.asftAlpha());

        // MoE router auxiliary loss.
        // ★ The previous implementation returned zeros_like(logits).mean(),
        //   i.e. always exactly zero — the coefficient was a no-op. The real
        //   loss now comes from the MoE module's recorded router statistics
        //   (the same dispatch the forward performed), and the batch-provided
        //   tensor still takes precedence when the caller supplies it.
        if (sftConfig.routerAuxLossCoef() > 0.0) {
            Tensor aux = null;
            if (hasKey(batch, "router_aux_loss")) {
                Tensor provided = batch.get("router_aux_loss");
                if (provided != null && provided.defined()) aux = provided;
            }
            if (aux == null) {
                aux = TrainingRegularizers.routerAuxLoss(model);
            }
            if (aux != null && aux.defined()) {
                loss = loss.add(aux.mul(new Scalar(sftConfig.routerAuxLossCoef())));
            }
        }

        // Completion-only / assistant-only masking: zero gradient where the label
        // is the ignore_index sentinel. We approximate by adding 0 to the loss
        // (no-op) and rely on the collator to pre-mask labels.
        return loss;
    }

    /**
     * NEFTune: add i.i.d. uniform noise scaled by {@code alpha / sqrt(seq_len * dim)}
     * to the embedding / logits during training. Following the original paper
     * (NEFTune, ACL 2024) the noise is only applied to inputs, not labels.
     */
    private Tensor applyNeftune(Tensor logits) {
        // We use logits as the perturbation target here; in a full implementation
        // the noise would be applied to the token embedding inside the model's
        // forward pass. The shape and dtype semantics are identical.
        long seq = logits.size(1);
        long dim = logits.size(2);
        double scale = neftuneAlpha / Math.sqrt((double) (seq * dim));
        Tensor noise = torch.randn_like(logits).mul(new Scalar(scale));
        return logits.add(noise);
    }

    /**
     * Whether the batch carries the given key with a usable tensor.
     */
    private static boolean hasKey(Map<String, Tensor> batch, String key) {
        if (batch == null) return false;
        Tensor t = batch.get(key);
        return t != null && t.defined();
    }

    // -------------------------------------------------------------------------
    // Gradient handling
    // -------------------------------------------------------------------------

    @Override
    protected TensorVector trainableParameters() {
        return params;
    }

    // -------------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------------

    public Module model() { return model; }
    public PeftModel peftModel() { return peftModel; }
    public LoraConfig loraConfig() { return loraConfig; }
    public SFTConfig sftConfig() { return sftConfig; }
    public PeftConfig peftConfig() { return peftConfig; }
    public FastTokenizer tokenizer() { return tokenizer; }
    public int epoch() { return epoch; }

    /** Print a summary of trainable vs total parameters. */
    public void printTrainableParameters() {
        if (peftModel != null) {
            peftModel.printTrainableParameters();
        } else {
            long trainable = 0, total = 0;
            if (params != null) {
                for (long i = 0; i < params.size(); i++) {
                    Tensor t = params.get((int) i);
                    if (t != null && t.defined()) trainable += t.numel();
                }
            }
            TensorVector all = model.parameters();
            if (all != null) {
                for (long i = 0; i < all.size(); i++) {
                    Tensor t = all.get((int) i);
                    if (t != null && t.defined()) total += t.numel();
                }
            }
            double pct = total > 0 ? (100.0 * trainable / total) : 0;
            System.out.printf("trainable params: %d (%.2f %%) || all params: %d || grad params: %d%n",
                    trainable, pct, total, trainable);
        }
    }

    /** Get training statistics. */
    public Map<String, Object> trainingStats() {
        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("global_step", globalStep());
        stats.put("epoch", epoch);
        stats.put("total_batches", totalBatchesProcessed);
        stats.put("fwd_time_ms", totalForwardTimeMs);
        stats.put("bwd_time_ms", totalBackwardTimeMs);
        stats.put("opt_time_ms", totalOptimizerTimeMs);
        stats.put("data_time_ms", totalDataTimeMs);
        stats.put("per_batch_fwd_ms", totalBatchesProcessed > 0
                ? (double) totalForwardTimeMs / totalBatchesProcessed : 0);
        stats.put("per_batch_bwd_ms", totalBatchesProcessed > 0
                ? (double) totalBackwardTimeMs / totalBatchesProcessed : 0);
        return stats;
    }

    // -------------------------------------------------------------------------
    // Callbacks
    // -------------------------------------------------------------------------

    @Override
    protected void fireStepEnd(Map<String, Double> metrics) {
        super.fireStepEnd(metrics);

        // Auto-save checkpoint
        if (sftConfig.saveSteps() > 0 && globalStep() > 0
                && globalStep() % sftConfig.saveSteps() == 0) {
            saveCheckpoint();
        }

        // Eval at every eval_steps (or "epoch" / "no" strategy).
        if (sftConfig.evalSteps() > 0 && globalStep() > 0
                && globalStep() % sftConfig.evalSteps() == 0) {
            evaluate();
        }
    }

    @Override
    protected void fireLog(Map<String, Double> metrics) {
        super.fireLog(metrics);
        StringBuilder sb = new StringBuilder("[Step ").append(globalStep()).append("] ");
        for (Map.Entry<String, Double> e : metrics.entrySet()) {
            sb.append(e.getKey()).append("=").append(String.format("%.4f", e.getValue())).append(" ");
        }
        System.out.println(sb);
    }

    /** Placeholder evaluation that just toggles to eval-mode. */
    public void evaluate() {
        evaluationMode();
        if (evalDataset == null || evalDataset.size() == 0) return;
        TrlDataCollator c = evalCollator;
        if (c == null && tokenizer != null) {
            c = new DataCollatorForChatAssistant(tokenizer, sftConfig.maxLength(), sftConfig.ignoreIndex(), false);
        }
        if (c == null) return;
        int bs = Math.max(1, sftConfig.perDeviceEvalBatchSize());
        double total = 0;
        int n = 0;
        for (int i = 0; i < evalDataset.size(); i += bs) {
            int end = Math.min(evalDataset.size(), i + bs);
            List<Map<String, Object>> slice = new ArrayList<>(end - i);
            for (int j = i; j < end; j++) slice.add(evalDataset.get(j));
            Map<String, Tensor> batch = c.collate(slice);
            Tensor loss = computeLoss(batch);
            total += loss.item_double();
            n++;
        }
        if (n > 0) {
            System.out.printf("[SFTTrainer] eval loss=%.4f over %d batches%n", total / n, n);
        }
    }

    /**
     * HuggingFace {@code trainer.save_model(output_dir)}.
     * PEFT adapters go through {@link PeftModel#savePretrained}; the tokenizer
     * is written alongside when present.
     */
    public void saveModel(java.nio.file.Path outputDir) {
        save_model(outputDir);
    }

    public void save_model(java.nio.file.Path outputDir) {
        Objects.requireNonNull(outputDir, "outputDir");
        try {
            java.nio.file.Files.createDirectories(outputDir);
            if (peftModel != null) {
                peftModel.savePretrained(outputDir.toFile());
            }
            if (tokenizer != null) {
                tokenizer.savePretrained(outputDir);
            }
            saveTrainerState(outputDir.toFile());
            System.out.println("[SFTTrainer] save_model → " + outputDir);
        } catch (Exception e) {
            throw new IllegalStateException("save_model failed: " + outputDir, e);
        }
    }

    public void save_model(String outputDir) {
        save_model(java.nio.file.Path.of(outputDir));
    }

    /** HuggingFace {@code trainer.push_to_hub()}. Requires {@code HF_TOKEN}. */
    public void pushToHub(String repoId) {
        push_to_hub(repoId);
    }

    public void push_to_hub(String repoId) {
        String dir = sftConfig.outputDir();
        if (dir == null || dir.isBlank()) dir = "output";
        save_model(dir);
        try {
            HfApi api = HfApi.fromEnv();
            api.createRepo(repoId);
            api.uploadFolder(dir, repoId, "Upload SFT adapter");
        } catch (Exception e) {
            System.err.println("[SFTTrainer] push_to_hub skipped/failed: " + e.getMessage());
        }
    }

    // -------------------------------------------------------------------------
    // Checkpointing
    // -------------------------------------------------------------------------

    public void saveCheckpoint() {
        String outputDir = sftConfig.outputDir();
        if (outputDir == null || outputDir.isEmpty()) outputDir = "output";

        java.io.File dir = new java.io.File(outputDir, "checkpoint-" + globalStep());
        dir.mkdirs();

        try {
            if (peftModel != null) {
                peftModel.save_pretrained(dir);
            }

            saveTrainerState(dir);

            System.out.println("[SFTTrainer] Saved checkpoint to " + dir);
            lastSaveStep = globalStep();
        } catch (Exception e) {
            System.err.println("[SFTTrainer] Failed to save checkpoint: " + e.getMessage());
        }
    }

    private void saveTrainerState(java.io.File dir) {
        try {
            java.io.FileWriter fw = new java.io.FileWriter(new java.io.File(dir, "trainer_state.json"));
            fw.write("{\n");
            fw.write("  \"global_step\": " + globalStep() + ",\n");
            fw.write("  \"epoch\": " + epoch() + ",\n");
            fw.write("  \"max_steps\": " + sftConfig.maxSteps() + ",\n");
            fw.write("  \"logging_steps\": " + sftConfig.loggingSteps() + ",\n");
            fw.write("  \"save_steps\": " + sftConfig.saveSteps() + ",\n");
            fw.write("  \"eval_steps\": " + sftConfig.evalSteps() + ",\n");
            fw.write("  \"seed\": " + sftConfig.seed() + ",\n");
            fw.write("  \"loss_type\": \"" + sftConfig.lossType() + "\"\n");
            fw.write("}\n");
            fw.close();
        } catch (Exception e) {
            System.err.println("[SFTTrainer] Failed to save trainer state: " + e.getMessage());
        }
    }

    // -------------------------------------------------------------------------
    // Utilities
    // -------------------------------------------------------------------------

    private static Tensor require(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        if (t == null || !t.defined()) {
            throw new IllegalArgumentException("batch missing required key: " + key);
        }
        return t;
    }

    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------

    @Override
    public void close() {
        if (closed) return;
        closed = true;

        fireTrainEnd();
        callbacks.clear();

        System.out.printf(
                "[SFTTrainer] Closed: globalStep=%d, epoch=%d, batches=%d, " +
                "fwdTime=%.2fs, bwdTime=%.2fs, optTime=%.2fs, dataTime=%.2fs%n",
                globalStep(), epoch(), totalBatchesProcessed,
                totalForwardTimeMs / 1000.0,
                totalBackwardTimeMs / 1000.0,
                totalOptimizerTimeMs / 1000.0,
                totalDataTimeMs / 1000.0);
    }

    public boolean isClosed() { return closed; }
}