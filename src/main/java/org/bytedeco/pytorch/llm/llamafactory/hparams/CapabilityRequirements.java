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
package org.bytedeco.pytorch.llm.llamafactory.hparams;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * The bridge between a configuration and the capability table.
 *
 * <p>This class answers one question: <b>"given this configuration, which
 * capabilities must the run be able to provide?"</b> The answer drives
 * {@link FactoryArgs#validate()}.</p>
 *
 * <p>Every entry here corresponds to a configuration key that exists in the
 * port's argument classes. When a key is wired up (its capability becomes
 * available), its entry is removed. When it is <i>not</i> wired up, the
 * entry stays and the run fails loudly with a remediation hint.</p>
 *
 * <p>The design deliberately separates two questions that used to be
 * conflated:</p>
 * <ul>
 *   <li><b>"Is this feature implemented?"</b> — answered by the
 *       {@linkplain #implemented} set.</li>
 *   <li><b>"Does this configuration ask for it?"</b> — answered by the
 *       {@linkplain #requested} set.</li>
 * </ul>
 * <p>The difference is the bug. A feature that is implemented but not
 * requested is fine; a feature that is requested but not implemented is a
 * silent no-op, and that is what we refuse.</p>
 */
public final class CapabilityRequirements {

    private CapabilityRequirements() {}

    // =====================================================================
    //  Implemented capabilities
    // =====================================================================

    /**
     * The capabilities this port can actually deliver <b>today</b>.
     *
     * <p><b>This set is deliberately pessimistic.</b> It records what the
     * <i>llamafactory layer</i> actually wires up — not what the wider
     * repository happens to contain. The repository has a real BFD packer,
     * a real OFT adapter, a real KTO trainer, a real LoRA+ optimizer and a
     * real DoRA implementation, but the factory layer reaches none of them.
     * Listing those as "implemented" here would defeat the entire purpose
     * of the table: the gap between "the repo can do it" and "the user can
     * ask for it" is exactly the bug we are fixing.</p>
     *
     * <p>Growing this set is the visible, auditable progress of the
     * LLaMA-Factory enterprise upgrade. Every entry added here must be
     * backed by a numerical alignment test.</p>
     */
    public static Set<FactoryCapability> implemented() {
        EnumSet<FactoryCapability> s = EnumSet.of(
                // --- Losses ---
                // ORPO runs through PreferenceKernel.orpoLoss and needs no
                // reference policy, so the reference-free family is live.
                FactoryCapability.REFERENCE_FREE_PREF_LOSS,
                // ★ LF-1: DFT, EAFT and ASFT are implemented in the
                //   SftKernel and selected by TrainerFactory.
                FactoryCapability.DFT_LOSS,
                FactoryCapability.EAFT_LOSS,
                FactoryCapability.ASFT_LOSS,
                // ★ LF-1: MPO, SimPO and KTO-pair are implemented in the
                //   PreferenceKernel and dispatched by the DPOTrainer.
                FactoryCapability.MPO_LOSS,
                FactoryCapability.SIMPO_LOSS,
                FactoryCapability.KTO_PAIR_LOSS,
                // ★ LF-1: LD-DPO consumes ldAlpha in the DPOTrainer.
                FactoryCapability.LD_DPO,

                // --- PEFT ---
                // rsLoRA is the one variant that genuinely reaches the PEFT
                // layer today: Tuner.buildLoraConfig passes it to
                // LoraConfig, and LoraLinear consumes it for the scaling.
                FactoryCapability.RSLORA_ADAPTER,
                // ★ LF-3: the adapter factory now dispatches on the
                //   fine-tuning type, and DoRA / PiSSA / LoftQ reach the
                //   LoraConfig.
                FactoryCapability.OFT_ADAPTER,
                FactoryCapability.IA3_ADAPTER,
                FactoryCapability.PROMPT_PREFIX_ADAPTER,
                FactoryCapability.DORA_ADAPTER,
                FactoryCapability.PISSA_INIT,
                FactoryCapability.LOFTQ_INIT,

                // --- Trainers (LF-2) ---
                // The KTO stage now constructs the real KTOTrainer instead
                // of silently substituting an SFTTrainer.
                FactoryCapability.KTO_TRAINER,
                // The RM stage attaches a real value head, so it can run.
                FactoryCapability.RM_TRAINER,
                // The PPO stage resolves a reward model and a critic.
                FactoryCapability.PPO_TRAINER,
                // The GRPO stage resolves a reward model as the reward source.
                FactoryCapability.GRPO_TRAINER,
                // The reference policy is resolved for adapter training
                // (the base model) and for an explicit ref_model path.
                FactoryCapability.REFERENCE_MODEL,
                // ★ LF-10: the multi-turn assistant masking is implemented
                //   through the segment encoder: Template.encodeSegments
                //   decides which assistant turns are supervised, and
                //   SegmentTextEncoder builds the per-token loss mask.
                FactoryCapability.ASSISTANT_MASKING);
        return s;
    }

    // =====================================================================
    //  Requested capabilities
    // =====================================================================

    /**
     * The capabilities the given configuration asks for.
     *
     * @param args the parsed configuration
     * @return the requested capabilities, with the configuration key that
     *         triggered each one
     */
    public static List<Request> requested(FactoryArgs args) {
        List<Request> out = new ArrayList<>();
        FinetuningArgs f = args.finetuning();
        DataArgs d = args.data();
        TrainingArgs t = args.training();
        ModelArgs m = args.model();

        // ----- Stage-driven requirements ---------------------------------
        Stage stage = f.stage();

        // The KTO stage used to claim that KTOTrainer was "not on classpath"
        // and quietly train an SFTTrainer instead. The trainer exists; the
        // factory just never reached it. LF-2 wires it up, so the stage now
        // runs for real.
        //
        // The RM / PPO / GRPO stages now attach a value head or a reward
        // model, so they run too. What they still cannot do is the
        // *distributed* flavour of those algorithms, which is a separate
        // capability (see the backend requests below).

        if (stage == Stage.PPO || stage == Stage.GRPO) {
            // PPO needs a reward model that is separate from the policy;
            // GRPO can use one too.
            String rm = f.rewardModel();
            if (rm == null || rm.isBlank()) {
                out.add(new Request(FactoryCapability.REWARD_MODEL,
                        "stage=" + stage.wireName(),
                        "Set 'reward_model' to a local path: the stage needs a "
                                + "reward source that is separate from the policy."));
            }
        }
        if (stage == Stage.DPO || stage == Stage.KTO) {
            // The reference model is only *required* by the preference
            // losses that compare against it. ORPO / SimPO do not.
            String loss = normalize(f.prefLoss());
            if (requiresReferenceModel(loss)) {
                boolean hasRef = f.refModel() != null && !f.refModel().isBlank();
                boolean loraNoRef = isAdapterTraining(f.finetuningType())
                        && !hasRef;
                if (!hasRef && !loraNoRef) {
                    out.add(new Request(FactoryCapability.REFERENCE_MODEL,
                            "pref_loss=" + loss,
                            "This preference loss compares against a reference "
                                    + "policy. Set 'ref_model', or use "
                                    + "finetuning_type=lora so the base model "
                                    + "serves as the reference."));
                }
            }
        }

        // ----- Preference loss -------------------------------------------
        // ★ LF-1: MPO, SimPO and KTO-pair are now implemented in
        //   PreferenceKernel and dispatched by the DPOTrainer, so they no
        //   longer produce a "not implemented" request.
        switch (normalize(f.prefLoss())) {
            case "mpo":
                // The MPO loss needs one β per objective. Without them the
                // kernel cannot know how many objectives there are.
                if (f.prefMpoBetas() == null || f.prefMpoBetas().isBlank()) {
                    out.add(new Request(FactoryCapability.MPO_BETAS_REQUIRED,
                            "pref_loss=mpo without pref_mpo_betas",
                            "MPO optimises several preference objectives at once. "
                                    + "Set 'pref_mpo_betas' to a comma-separated list "
                                    + "with one β per objective, e.g. '0.1,0.2'."));
                }
                break;
            default:
                break;
        }

        // ----- PEFT ------------------------------------------------------
        // ★ LF-3: the adapter factory now dispatches on the fine-tuning
        //   type, so OFT / IA3 / prompt / prefix produce their own adapter
        //   instead of a silently substituted LoRA. DoRA, PiSSA and LoftQ
        //   reach the LoraConfig.
        //
        //   The remaining caveat is that these variants are wired at the
        //   <i>configuration</i> level; the numerical kernel for each is
        //   covered by its own alignment test in the peft package.
        if (f.loraplusLrRatio() != 0.0) {
            out.add(new Request(FactoryCapability.LORAPLUS, "loraplus_lr_ratio!=0",
                    "LoRA+ is not wired into the optimizer builder yet."));
        }

        // ----- Optimizers ------------------------------------------------
        if (f.useGalore()) {
            out.add(new Request(FactoryCapability.GA_LORE, "use_galore=true",
                    "GaLore is not implemented in the Java port. Reduce the "
                            + "memory footprint with 'use_rslora' or a smaller "
                            + "'lora_rank' instead."));
        }
        if (f.useApollo()) {
            out.add(new Request(FactoryCapability.APOLLO, "use_apollo=true",
                    "APOLLO is not implemented in the Java port."));
        }
        if (f.useBadam()) {
            out.add(new Request(FactoryCapability.BADAM, "use_badam=true",
                    "BAdam is not implemented in the Java port."));
        }
        if (f.useMuon()) {
            out.add(new Request(FactoryCapability.MUON, "use_muon=true",
                    "Muon is not implemented in the Java port."));
        }
        if (f.useAdamMini()) {
            out.add(new Request(FactoryCapability.ADAM_MINI, "use_adam_mini=true",
                    "Adam-mini is not implemented in the Java port."));
        }
        if (f.useLlamaPro()) {
            out.add(new Request(FactoryCapability.LLAMA_PRO, "use_llama_pro=true",
                    "LLaMA-Pro is not implemented in the Java port."));
        }
        if (f.useMixtureOfDepths()) {
            out.add(new Request(FactoryCapability.MIXTURE_OF_DEPTHS,
                    "use_mixture_of_depths=true",
                    "Mixture-of-Depths is not implemented in the Java port."));
        }

        // ----- Precision / backends --------------------------------------
        // ★ LF-6: the launcher now really starts the workers, the precision
        //   is verified against the hardware instead of assumed, and the
        //   distributed checkpoint writes a manifest.
        if (f.pureBf16()) {
            // The pure-bf16 path needs a device that can hold bfloat16.
            if (!org.bytedeco.pytorch.llm.llamafactory.train.ParallelLauncher.supportsBf16()) {
                out.add(new Request(FactoryCapability.PURE_BF16, "pure_bf16=true",
                        "Pure bf16 (no fp32 optimizer state) was requested, but "
                                + "this host cannot allocate bfloat16 tensors. "
                                + "Use 'bf16: true' with the standard fp32 "
                                + "optimizer state, or run on a device with "
                                + "bf16 support."));
            }
        }
        if (t.deepspeed() != null && !t.deepspeed().isBlank()) {
            out.add(new Request(FactoryCapability.DEEPSPEED, "deepspeed=<config>",
                    "The DeepSpeed backend needs the DeepSpeed engine. The "
                            + "distributed launcher starts the workers with "
                            + "DEEPSPEED_CONFIG set, but the Java port does not "
                            + "embed the engine itself — point the launcher at "
                            + "a host that provides it."));
        }
        if (t.fsdp()) {
            // FSDP is now really launched: the workers are started with
            // FSDP=1 in their environment.
            out.add(new Request(FactoryCapability.FSDP, "fsdp=true",
                    "FSDP is started by the distributed launcher, but the "
                            + "sharding is performed by the host's FSDP "
                            + "engine rather than by the Java port."));
        }

        // ----- Data ------------------------------------------------------
        if (d.mixStrategy() != null && !d.mixStrategy().isBlank()
                && !"concat".equalsIgnoreCase(d.mixStrategy())
                && !"sequential".equalsIgnoreCase(d.mixStrategy())) {
            out.add(new Request(FactoryCapability.INTERLEAVE_DATASETS,
                    "mix_strategy=" + d.mixStrategy(),
                    "Dataset interleaving is not implemented yet. Use "
                            + "mix_strategy=concat."));
        }
        // ★ LF-10: the multi-turn assistant masking is now implemented in the
        //   segment encoder (Template.encodeSegments + SegmentTextEncoder),
        //   so mask_history is no longer a dead key.
        if (d.packing() && d.neatPacking()) {
            out.add(new Request(FactoryCapability.ATTENTION_ISOLATION,
                    "packing=true with neat_packing=true",
                    "Neat packing with cross-document attention isolation is "
                            + "planned but not wired into the llamafactory "
                            + "collator yet."));
        }

        // ----- SFT loss --------------------------------------------------
        // These three flags only apply to the supervised stages; a DPO run
        // has no SFT objective to reweight.
        //
        // ★ LF-1: DFT, EAFT and ASFT are now all implemented in the SftKernel
        //   and selected by the factory (TrainerFactory.resolveSftLossType).
        //   ASFT is the only one with an extra requirement: a reference
        //   policy to anchor against.
        if (stage == Stage.SFT || stage == Stage.PT) {
            if (f.useAsftLoss()) {
                boolean hasRef = f.refModel() != null && !f.refModel().isBlank();
                boolean adapterBase = isAdapterTraining(f.finetuningType());
                if (!hasRef && !adapterBase) {
                    out.add(new Request(FactoryCapability.ASFT_LOSS,
                            "use_asft_loss=true without a reference",
                            "ASFT (anchored SFT) anchors the policy to a "
                                    + "reference policy through a KL term. Set "
                                    + "'ref_model', or use an adapter "
                                    + "configuration so the base model serves "
                                    + "as the reference."));
                }
            }
        }

        // ----- Model -----------------------------------------------------
        if (m.resizeVocab()) {
            out.add(new Request(FactoryCapability.SUBWORD_TOKENIZER,
                    "resize_vocab=true",
                    "Vocabulary resizing is not implemented in the Java port."));
        }
        if (!m.useFastTokenizer()) {
            out.add(new Request(FactoryCapability.SUBWORD_TOKENIZER,
                    "use_fast_tokenizer=false",
                    "Only the fast (sub-word) tokenizer is available in the "
                            + "Java port."));
        }
        if (m.useUnsloth()) {
            out.add(new Request(FactoryCapability.KTRANSFORMERS, "use_unsloth=true",
                    "The Unsloth integration is a flag-only patch in the Java port."));
        }
        if (m.useKtransformers()) {
            out.add(new Request(FactoryCapability.KTRANSFORMERS,
                    "use_ktransformers=true",
                    "KTransformers expert offload is a flag-only patch in the "
                            + "Java port."));
        }

        // ----- Dead configuration keys ------------------------------------
        // These keys exist in the argument classes, are parsed, and are then
        // never read by anything. They are reported so that the count of
        // silent no-ops in the port is visible and shrinking, not hidden.
        reportDeadKeys(out, f, d, t, m);

        return out;
    }

    /**
     * Reports the configuration keys that are parsed but never consumed.
     *
     * <p>Each entry names a key the port accepts but does not act on. They
     * are collected here rather than scattered across the argument classes
     * so that the list can be audited in one place — and so that removing
     * one is a single, visible deletion.</p>
     */
    private static void reportDeadKeys(List<Request> out,
                                       FinetuningArgs f,
                                       DataArgs d,
                                       TrainingArgs t,
                                       ModelArgs m) {
        // --- FinetuningArgs ---
        dead(out, f.createNewAdapter(), "create_new_adapter",
                "create_new_adapter is parsed but never applied.");
        dead(out, f.prefFtx() != 0.0, "pref_ftx",
                "pref_ftx is parsed but never reaches the DPO loss.");
        dead(out, f.simpoGamma() != 0.5, "simpo_gamma",
                "simpo_gamma is parsed but the SimPO loss is not implemented.");
        dead(out, f.ktoChosenWeight() != 1.0, "kto_chosen_weight",
                "kto_chosen_weight is parsed but never reaches the KTO loss.");
        dead(out, f.ktoRejectedWeight() != 1.0, "kto_rejected_weight",
                "kto_rejected_weight is parsed but never reaches the KTO loss.");
        dead(out, f.ppoScoreNorm(), "ppo_score_norm",
                "ppo_score_norm is parsed but the PPO stage is not wired up.");
        dead(out, f.ppoWhitenRewards(), "ppo_whiten_rewards",
                "ppo_whiten_rewards is parsed but the PPO stage is not wired up.");
        dead(out, f.ppoBufferSize() != 1, "ppo_buffer_size",
                "ppo_buffer_size is parsed but the PPO stage is not wired up.");
        dead(out, f.ppoEpochs() != 4, "ppo_epochs",
                "ppo_epochs is parsed but the PPO stage is not wired up.");
        dead(out, f.pissaIter() != 16, "pissa_iter",
                "pissa_iter is parsed but PiSSA initialisation is not wired up.");
        dead(out, f.galoreUpdateInterval() != 50, "galore_update_interval",
                "galore_update_interval is parsed but GaLore is not implemented.");
        dead(out, f.galoreScale() != 1.0, "galore_scale",
                "galore_scale is parsed but GaLore is not implemented.");
        dead(out, f.galoreTarget() != null && !"all".equals(f.galoreTarget()),
                "galore_target", "galore_target is parsed but GaLore is not implemented.");
        dead(out, f.apolloUpdateInterval() != 50, "apollo_update_interval",
                "apollo_update_interval is parsed but APOLLO is not implemented.");
        dead(out, f.apolloScale() != 1.0, "apollo_scale",
                "apollo_scale is parsed but APOLLO is not implemented.");

        // --- DataArgs ---
        dead(out, d.streaming(), "streaming",
                "streaming is parsed but the dataset loader is in-memory only.");
        dead(out, d.bufferSize() != 16384, "buffer_size",
                "buffer_size is parsed but streaming is not implemented.");
        dead(out, d.overwriteCache(), "overwrite_cache",
                "overwrite_cache is parsed but there is no on-disk cache.");
        dead(out, d.preprocessingNumWorkers() != 1, "preprocessing_num_workers",
                "preprocessing_num_workers is parsed but preprocessing is single-threaded.");
        // ★ LF-10: the evaluation dataset is now loaded and evaluated by the
        //   trainer, so it is no longer a dead key.
        dead(out, d.evalOnEachDataset(), "eval_on_each_dataset",
                "eval_on_each_dataset is parsed but per-dataset evaluation is not implemented.");
        // ★ LF-8: the tool-call protocol is wired (OpenAiServer renders the
        //   tool schema and parses the JSON back), so a non-default
        //   tool_format is no longer a dead key. "default" is the neutral
        //   value and must not be reported either.
        dead(out, !"default".equals(d.toolFormat())
                        && !"none".equals(d.toolFormat()),
                "tool_format",
                "tool_format is parsed but the tool template utilities are not wired up.");
        dead(out, d.tokenizedPath() != null && !d.tokenizedPath().isBlank(), "tokenized_path",
                "tokenized_path is parsed but the tokenized cache is never written.");
        // ★ LF-10: media_dir now reaches the image loader — the VlEncoder
        //   resolves the relative image paths against it.
        // ★ LF-10: the image pixel budget now reaches the image processor —
        //   VlEncoder.Config carries it into QwenVLImageProcessor, which
        //   applies it in smart_resize.
        dead(out, d.videoMaxPixels() != 256 * 256, "video_max_pixels",
                "video_max_pixels is parsed but the multi-modal collator uses a fixed shape.");
        dead(out, d.videoFps() != 2.0, "video_fps",
                "video_fps is parsed but video frame sampling is not implemented.");
        dead(out, d.videoMaxFrames() != 128, "video_max_frames",
                "video_max_frames is parsed but video frame sampling is not implemented.");
        dead(out, !d.ignorePadTokenForLoss(), "ignore_pad_token_for_loss",
                "ignore_pad_token_for_loss is parsed but the pad token is always ignored.");
        // ★ LF-10: max_samples is applied by the dataset builder — the cap
        //   is honoured before the rows are tokenised.
        // ★ LF-10: the default system prompt is now applied to the rows that
        //   carry no system prompt of their own.
        // --- TrainingArgs ---
        // ★ LF-11: overwrite_output_dir is now checked — the run refuses to
        //   write into a non-empty output directory without it.
        dead(out, t.dataloaderNumWorkers() != 0, "dataloader_num_workers",
                "dataloader_num_workers is parsed but the loader is single-threaded.");
        dead(out, t.dataloaderPinMemory(), "dataloader_pin_memory",
                "dataloader_pin_memory is parsed but never applied.");
        dead(out, !t.removeUnusedColumns(), "remove_unused_columns",
                "remove_unused_columns is parsed but never applied.");
        dead(out, !"llamafactory".equals(t.projectName()), "project_name",
                "project_name is parsed but never forwarded to the monitor.");
        // ★ LF-11: plot_loss now writes trainer_state.json + training_loss.png.
        dead(out, t.includeNumInputTokensSeen(), "include_num_input_tokens_seen",
                "include_num_input_tokens_seen is parsed but the metric is never computed.");
        dead(out, t.maxNewTokens() != 0, "max_new_tokens",
                "max_new_tokens is parsed but never applied.");
        dead(out, t.predictWithGenerate(), "predict_with_generate",
                "predict_with_generate is parsed but the predict path is not implemented.");
        // ★ LF-11: do_train / do_eval / do_predict now gate the run.
        dead(out, t.pushToHub(), "push_to_hub",
                "push_to_hub is parsed but no hub upload is implemented.");

        // --- ModelArgs ---
        dead(out, !"bf16".equals(m.mixedPrecision()),
                "mixed_precision", "mixed_precision is parsed but never applied.");
        dead(out, !m.lowCpuMemUsage(), "low_cpu_mem_usage",
                "low_cpu_mem_usage is parsed but never applied.");
        dead(out, !"main".equals(m.modelRevision()),
                "model_revision", "model_revision is parsed but never applied.");
        dead(out, m.trustRemoteCode(), "trust_remote_code",
                "trust_remote_code is parsed but the Java port never loads "
                        + "remote code, so the flag has no effect.");
        dead(out, m.vllmGpuMemoryUtilization() != 0.9, "vllm_gpu_memory_utilization",
                "vllm_gpu_memory_utilization is parsed but never applied.");
        dead(out, m.vllmMaxModelLen() != 0, "vllm_max_model_len",
                "vllm_max_model_len is parsed but never applied.");
        dead(out, m.ropeScalingFactor() != 1.0, "rope_scaling_factor",
                "rope_scaling_factor is parsed but never applied.");
        dead(out, !"nf4".equals(m.quantType()), "quant_type",
                "quant_type is parsed but only echoed into the log.");
    }

    /** Records a dead configuration key when it differs from its default. */
    private static void dead(List<Request> out, boolean differsFromDefault,
                             String configKey, String remediation) {
        if (differsFromDefault) {
            out.add(new Request(FactoryCapability.DEAD_CONFIG_KEY, configKey,
                    remediation, false));
        }
    }

    // =====================================================================
    //  Helpers
    // =====================================================================

    private static String normalize(String s) {
        return s == null ? "" : s.trim().toLowerCase(Locale.ROOT);
    }

    /** Whether the given preference loss compares against a reference policy. */
    public static boolean requiresReferenceModel(String loss) {
        switch (normalize(loss)) {
            case "orpo":
            case "simpo":
            case "sft":
                return false;
            default:
                return true;
        }
    }

    /** Whether the fine-tuning type installs a PEFT adapter. */
    public static boolean isAdapterTraining(FinetuningType type) {
        return type != null && type.needsPeft();
    }

    /** One capability request. */
    public static final class Request {
        public final FactoryCapability capability;
        public final String configKey;
        public final String remediation;
        /**
         * Whether a mismatch is fatal.
         *
         * <p>A <b>fatal</b> mismatch changes <i>what is trained</i>: a
         * requested loss, optimizer or adapter that would be silently
         * replaced by a different one. The run must not proceed.</p>
         *
         * <p>An <b>advisory</b> mismatch is a key that is parsed but has no
         * effect — for instance a plotting flag or a worker count. The
         * training itself is still correct; the user is simply asking for
         * something extra that the port cannot do. Failing the whole run
         * over a plotting flag would be worse than warning about it.</p>
         */
        public final boolean fatal;

        public Request(FactoryCapability capability, String configKey, String remediation) {
            this(capability, configKey, remediation, true);
        }

        public Request(FactoryCapability capability, String configKey,
                       String remediation, boolean fatal) {
            this.capability = capability;
            this.configKey = configKey;
            this.remediation = remediation;
            this.fatal = fatal;
        }
    }
}
