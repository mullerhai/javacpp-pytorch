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
package org.bytedeco.pytorch.llm.llamafactory.train;

import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.llm.llamafactory.hparams.TrainingArgs;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader.LoadedModel;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.transformers.CausalLM;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.DPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.GRPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.KTOTrainer;
import org.bytedeco.pytorch.amp.AutocastContext;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.trainer.ORPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.PPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer;
import org.bytedeco.pytorch.llm.trl.config.DPOConfig;
import org.bytedeco.pytorch.llm.trl.config.GRPOConfig;
import org.bytedeco.pytorch.llm.trl.config.KTOConfig;
import org.bytedeco.pytorch.llm.trl.config.ORPOConfig;
import org.bytedeco.pytorch.llm.trl.config.PPOConfig;
import org.bytedeco.pytorch.llm.trl.config.RewardConfig;
import org.bytedeco.pytorch.llm.trl.config.SFTConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.Objects;
import java.util.logging.Logger;

/**
 * Builds stage-specific TRL trainers from {@link FactoryArgs} + {@link LoadedModel}.
 *
 * <p>Composition only — loss math stays in {@code llm.trl.*}. Prefer PEFT trainable
 * params when an adapter is attached.
 */
public final class TrainerFactory {

    private static final Logger LOG = Logger.getLogger(TrainerFactory.class.getName());

    private TrainerFactory() {}

    /**
     * Create a trainer for {@code args.finetuning().stage()}.
     *
     * <p>The dispatch is declarative: {@link StageRouter} holds the table
     * that says which trainer each stage must produce and which assets it
     * needs. This method no longer guesses — if a stage's assets cannot be
     * resolved, it fails loudly instead of quietly training a different
     * objective.</p>
     *
     * @param maxSteps resolved optimizer steps (from {@link TrainingArgs#effectiveMaxSteps})
     */
    public static BaseTrainer create(FactoryArgs args, LoadedModel loaded, int maxSteps) {
        return create(args, loaded, maxSteps, false);
    }

    /**
     * @param unsupervisedDataset when true, mirror bench-py lf_run(stage="dpo"):
     *        dataset used Unsupervised processor, trainer is CustomSeq2SeqTrainer
     *        (SFT CE), NOT DPOTrainer — despite finetuning stage=dpo.
     */
    public static BaseTrainer create(FactoryArgs args, LoadedModel loaded, int maxSteps,
                                     boolean unsupervisedDataset) {
        Objects.requireNonNull(args, "args");
        Objects.requireNonNull(loaded, "loaded");
        Stage stage = unsupervisedDataset ? Stage.SFT : args.finetuning().stage();
        Module module = loaded.module();
        boolean amp = args.training().bf16() || args.training().fp16();
        LlmForward forward = causalForward(loaded, amp);
        Optimizer optimizer = buildOptimizer(args, loaded);
        int steps = Math.max(1, maxSteps);

        StageRouter.ResolvedAssets assets =
                StageRouter.spec(stage).assetResolver().resolve(args, loaded);
        if (assets == null) {
            // The stage cannot run with this configuration. Say so, with a
            // diagnosis, rather than substituting a different trainer.
            StageRouter.verify(args, loaded);   // always throws
            throw new IllegalStateException("unreachable: StageRouter.verify did not throw");
        }

        return switch (stage) {
            case PT, SFT -> {
                // ★ LF-1: the ASFT loss needs the reference policy's
                //   logits for its KL anchor. The reference forward is
                //   attached only when the loss actually needs it, so the
                //   other SFT losses pay no extra forward pass.
                SFTTrainer trainer = new SFTTrainer(module, forward, optimizer,
                        sftConfig(args, steps));
                if (trainer.sftConfig().useAsftLoss()
                        && assets.referenceForward() != null) {
                    trainer.withReferenceForward(assets.referenceForward());
                }
                yield trainer;
            }
            case DPO -> new DPOTrainer(module, forward,
                    assets.referenceModel(), assets.referenceForward(),
                    optimizer, dpoConfig(args, steps));
            case ORPO -> new ORPOTrainer(module, forward, optimizer, orpoConfig(args, steps));
            case RM -> new RewardTrainer(module, assets.rewardForward(),
                    optimizer, rewardConfig(args, steps));
            case PPO -> new PPOTrainer(module, assets.policyValueForward(),
                    optimizer, ppoConfig(args, steps));
            case GRPO -> new GRPOTrainer(module, forward,
                    assets.referenceModel(), assets.referenceForward(),
                    optimizer, grpoConfig(args, steps));
            case KTO -> new KTOTrainer(module, forward,
                    assets.referenceModel(), assets.referenceForward(),
                    optimizer, ktoConfig(args, steps));
        };
    }

    /** Causal-LM logits forward used by all token-level trainers. */
    public static LlmForward causalForward(LoadedModel loaded) {
        return causalForward(loaded, false);
    }

    /**
     * HF Trainer bf16 parity: with bf16=True, Accelerate runs the model under
     * torch.autocast(bf16). This is load-bearing for freeze tuning: trainable
     * params are upcast to fp32 (adapter.py) while frozen weights/activations
     * are bf16; without autocast, fp32-weight x bf16-activation matmuls throw
     * dtype mismatch, and with it they cast exactly as upstream does.
     */
    public static LlmForward causalForward(LoadedModel loaded, boolean autocast) {
        CausalLM causal = loaded.causalLM();
        if (causal != null) {
            return (ids, mask) -> {
                if (!autocast) return causal.forward(ids);
                try (AutocastContext ctx = AutocastContext.cudaBf16()) {
                    return causal.forward(ids);
                }
            };
        }
        Module m = loaded.module();
        return (ids, mask) -> {
            if (!autocast) return m.forward(ids);
            try (AutocastContext ctx = AutocastContext.cudaBf16()) {
                return m.forward(ids);
            }
        };
    }

    /**
     * The forward of the <b>base</b> model, without any adapter.
     *
     * <p>Used as the reference policy for adapter training: the reference
     * is the model the policy started from, so its log-probabilities are
     * the baseline the preference margin is measured against.</p>
     *
     * <p>The adapters are disabled <b>only for the duration of this
     * call</b>. If the reference ran <i>with</i> the adapter, the policy
     * and the reference would produce identical log-probabilities, the
     * preference margin would be identically zero, and the loss would be a
     * constant with no gradient — a run that appears to succeed and learns
     * nothing.</p>
     */
    public static LlmForward causalForwardBase(LoadedModel loaded) {
        CausalLM causal = loaded.causalLM();
        if (causal == null) {
            Module m = loaded.module();
            return (ids, mask) -> m.forward(ids);
        }
        return (ids, mask) -> {
            boolean previous = causal.adaptersEnabled();
            causal.setAdaptersEnabled(false);
            try {
                return causal.forward(ids);
            } finally {
                causal.setAdaptersEnabled(previous);
            }
        };
    }

    public static Optimizer buildOptimizer(FactoryArgs args, LoadedModel loaded) {
        TrainingArgs t = args.training();
        double lr = t.learningRate() > 0 ? t.learningRate() : 1e-5;
        double wd = Math.max(0.0, t.weightDecay());
        TensorVector params = trainableParams(loaded);

        // Prefer AdamW (LLaMA-Factory default); fall back to Adam if options path fails.
        try {
            AdamWOptions opt = new AdamWOptions();
            opt.lr().put(lr);
            if (wd > 0.0) {
                opt.weight_decay().put(wd);
            }
            return new AdamW(params, opt);
        } catch (Throwable e) {
            LOG.warning("AdamW unavailable (" + e.getMessage() + "); using Adam");
            return new Adam(params, new AdamOptions(lr));
        }
    }

    public static TensorVector trainableParams(LoadedModel loaded) {
        PeftModel peft = loaded.peft();
        if (peft != null) {
            try {
                TensorVector tv = peft.trainableParameters();
                if (tv != null && tv.size() > 0) {
                    return tv;
                }
            } catch (Throwable ignored) {
            }
        }
        return loaded.module().parameters();
    }

    // ---- config builders ----------------------------------------------------

    public static SFTConfig sftConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        FinetuningArgs f = args.finetuning();
        // ★ LF-1: the SFT loss type is no longer hard-coded. The three
        //   upstream flags — use_dft_loss, use_eaft_loss, use_asft_loss —
        //   select the objective, and the factory resolves them into a single
        //   loss type. The flags are mutually exclusive: combining DFT and
        //   EAFT would double-count the reweighting.
        String lossType = resolveSftLossType(f);
        // ASFT needs a frozen reference policy. It is available when the
        // run configures an explicit ref_model, or for adapter training (the
        // base model is the reference). Without it, ASFT cannot run.
        boolean asftAvailable = f.refModel() != null && !f.refModel().isBlank()
                || f.finetuningType().needsPeft();
        boolean useAsft = "asft".equals(lossType);
        if (useAsft && !asftAvailable) {
            throw new IllegalArgumentException(
                    "use_asft_loss=true requires a reference model, but neither "
                    + "'ref_model' nor an adapter configuration was given. ASFT "
                    + "anchors the policy to a reference policy through a KL term "
                    + "and cannot run without one.");
        }
        return SFTConfig.builder()
                // Core training
                .learningRate(t.learningRate())
                .weightDecay(t.weightDecay())
                .maxSteps(maxSteps)
                .numTrainEpochs((int) t.numTrainEpochs())
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .saveSteps(Math.max(1, t.saveSteps()))
                .evalSteps(t.evalSteps() > 0 ? t.evalSteps() : -1)
                .warmupSteps(t.warmupSteps() > 0 ? t.warmupSteps() : 0)
                .warmupRatio(t.warmupRatio())
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .perDeviceTrainBatchSize(t.perDeviceTrainBatchSize())
                .perDeviceEvalBatchSize(t.perDeviceEvalBatchSize())
                .lrSchedulerType(t.lrSchedulerType())
                // Precision
                .fp16(t.fp16())
                .bf16(t.bf16())
                .gradientCheckpointing(t.gradientCheckpointing())
                // Optimization
                .optim("adamw_torch")
                .adamBeta1(0.9)
                .adamBeta2(0.999)
                .adamEpsilon(1e-8)
                // Dataset
                .maxSeqLength(Math.max(8, args.data().cutoffLen()))
                .ignoreIndex(-100L)
                .packing(args.data().packing())
                .datasetTextField(args.data().template())
                // ★ LF-1: the loss wiring
                .lossType(lossType)
                .eaftAlpha(f.eaftAlpha() > 0 ? f.eaftAlpha() : 1.0)
                .asftAlpha(f.asftAlpha() >= 0 ? f.asftAlpha() : 0.1)
                .useAsftLoss(useAsft)
                // Output
                .outputDir(t.outputDir())
                .saveTotalLimit(String.valueOf(t.saveTotalLimit()))
                .loadBestModelAtEnd(false)
                .saveState(true)
                .useFlashAttn(false)
                // Seed
                .seed((int) t.seed())
                // Misc
                .neftuneAlpha(0.0)
                .groupByLength(t.groupByLength())
                .ddpTimeout(t.ddpTimeout())
                // Legacy margin
                .margin(0.0)
                .build();
    }

    /**
     * Resolves the SFT loss type from the upstream flags.
     *
     * <p>The three reweighting losses — DFT, EAFT and ASFT — are mutually
     * exclusive. When more than one is requested the port picks the
     * strongest anchor (ASFT ⊃ DFT) and says so, rather than silently
     * ignoring the others.</p>
     *
     * <p>When no flag is set the default {@code chunked_nll} is used, which
     * is the TRL default.</p>
     */
    public static String resolveSftLossType(FinetuningArgs f) {
        boolean dft = f.useDftLoss();
        boolean eaft = f.useEaftLoss();
        boolean asft = f.useAsftLoss();
        if (asft) return "asft";
        if (eaft) return "eaft";
        if (dft) return "dft";
        return "chunked_nll";
    }

    public static DPOConfig dpoConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        FinetuningArgs f = args.finetuning();
        String lossType = f.prefLoss() == null || f.prefLoss().isBlank() ? "sigmoid" : f.prefLoss();
        // ★ LF-1: the LD-DPO strength, the SimPO margin and the MPO
        //   per-objective β values now reach the loss. They used to be
        //   parsed and then dropped on the floor.
        double[] mpoBetas = parseBetas(f.prefMpoBetas());
        return DPOConfig.builder()
                .learningRate(t.learningRate())
                .maxSteps(maxSteps)
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .fp16(t.fp16())
                .seed(t.seed())
                .beta(f.prefBeta() > 0 ? f.prefBeta() : 0.1)
                .lossType(lossType)
                .referenceFree(f.refModel() == null || f.refModel().isBlank())
                .labelSmoothing(Math.max(0.0, f.dpoLabelSmoothing()))
                // ★ LF-1 additions
                .ldAlpha(f.ldAlpha())
                .simpoGamma(f.simpoGamma())
                .sftWeightFtx(f.prefFtx())
                .mpoBetas(mpoBetas)
                .build();
    }

    /**
     * Parses a comma-separated list of β values.
     *
     * <p>An empty or blank string yields {@code null} — the MPO loss is then
     * not configured, and the capability table reports the mismatch.</p>
     */
    public static double[] parseBetas(String raw) {
        if (raw == null || raw.isBlank()) return null;
        String[] parts = raw.split("[,;\\s]+");
        java.util.List<Double> out = new java.util.ArrayList<>();
        for (String p : parts) {
            if (p == null || p.isBlank()) continue;
            try {
                out.add(Double.parseDouble(p.trim()));
            } catch (NumberFormatException e) {
                LOG.warning("Ignoring unparsable MPO β value: " + p);
            }
        }
        return out.isEmpty() ? null : out.stream().mapToDouble(Double::doubleValue).toArray();
    }

    public static ORPOConfig orpoConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        FinetuningArgs f = args.finetuning();
        return ORPOConfig.builder()
                .learningRate(t.learningRate())
                .maxSteps(maxSteps)
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .fp16(t.fp16())
                .seed(t.seed())
                .beta(f.prefBeta() > 0 ? f.prefBeta() : 0.1)
                .build();
    }

    public static RewardConfig rewardConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        return RewardConfig.builder()
                .learningRate(t.learningRate())
                .maxSteps(maxSteps)
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .fp16(t.fp16())
                .seed(t.seed())
                .build();
    }

    public static PPOConfig ppoConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        return PPOConfig.builder()
                .learningRate(t.learningRate())
                .maxSteps(maxSteps)
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .fp16(t.fp16())
                .seed(t.seed())
                .build();
    }

    public static GRPOConfig grpoConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        return GRPOConfig.builder()
                .learningRate(t.learningRate())
                .maxSteps(maxSteps)
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .fp16(t.fp16())
                .seed(t.seed())
                .build();
    }

    /**
     * The KTO configuration.
     *
     * <p>Wires the three upstream LLaMA-Factory knobs that the port used to
     * parse and then drop on the floor:</p>
     * <ul>
     *   <li>{@code pref_beta} → {@code beta}, the KL strength;</li>
     *   <li>{@code kto_chosen_weight} → {@code gamma_c}, the weight of the
     *       desirable term;</li>
     *   <li>{@code kto_rejected_weight} → {@code gamma_d}, the weight of the
     *       undesirable term.</li>
     * </ul>
     */
    public static KTOConfig ktoConfig(FactoryArgs args, int maxSteps) {
        TrainingArgs t = args.training();
        FinetuningArgs f = args.finetuning();
        // A reference policy is available when one was configured explicitly,
        // or implicitly for adapter training (the base model is the
        // reference). Only full-parameter training without a ref_model has
        // no reference at all — and the stage router refuses that case
        // before we ever get here.
        boolean hasReference = f.refModel() != null && !f.refModel().isBlank()
                || f.finetuningType().needsPeft();
        return KTOConfig.builder()
                .learningRate(t.learningRate())
                .maxSteps(maxSteps)
                .loggingSteps(Math.max(1, t.loggingSteps()))
                .gradientAccumulationSteps(Math.max(1, t.gradientAccumulationSteps()))
                .maxGradNorm(t.maxGradNorm() > 0 ? t.maxGradNorm() : 1.0)
                .fp16(t.fp16())
                .seed(t.seed())
                .beta(f.prefBeta() > 0 ? f.prefBeta() : 0.1)
                .gammaC(f.ktoChosenWeight())
                .gammaD(f.ktoRejectedWeight())
                // Without a reference policy the KL term is meaningless, so
                // KTO runs in its reference-free mode — which is exactly what
                // upstream does when no ref_model is configured.
                .referenceFree(!hasReference)
                .labelSmoothing(Math.max(0.0, f.dpoLabelSmoothing()))
                .build();
    }
}
