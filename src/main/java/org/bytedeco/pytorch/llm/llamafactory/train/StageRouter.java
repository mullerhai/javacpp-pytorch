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

import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryCapability;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.llm.llamafactory.hparams.UnsupportedFeatureException;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader.LoadedModel;
import org.bytedeco.pytorch.llm.llamafactory.model.ValueHeadModel;
import org.bytedeco.pytorch.llm.transformers.CausalLM;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.DPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.GRPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.KTOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.ORPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.PPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.EnumMap;
import java.util.Map;
import java.util.logging.Logger;

/**
 * The declarative stage table.
 *
 * <p>Before this class existed, the stage dispatch was a {@code switch}
 * expression inside {@link TrainerFactory#create} that <b>silently
 * substituted a different trainer</b> when it could not find the right one.
 * The KTO stage was the worst case: the factory logged "KTOTrainer not on
 * classpath" — a statement that was simply false, because
 * {@link KTOTrainer} sits in the very same repository — and then trained an
 * SFT objective while reporting success.</p>
 *
 * <p>This table replaces the guesswork with an explicit declaration. Each
 * stage declares:</p>
 * <ul>
 *   <li>the trainer class it must produce,</li>
 *   <li>the capabilities it requires,</li>
 *   <li>how to resolve the extra assets (reference model, value head,
 *       reward source) it needs.</li>
 * </ul>
 *
 * <p>When a stage's assets cannot be resolved, the run stops with a
 * diagnosis <i>before</i> any training begins — rather than producing a
 * model that was never trained the way the configuration asked.</p>
 */
public final class StageRouter {

    private static final Logger LOG = Logger.getLogger(StageRouter.class.getName());

    private StageRouter() {}

    /**
     * A stage's specification: which trainer, which capabilities, which
     * extra assets.
     */
    public static final class StageSpec {

        private final Class<? extends BaseTrainer> trainerClass;
        private final FactoryCapability[] requiredCapabilities;
        private final AssetResolver assetResolver;

        StageSpec(Class<? extends BaseTrainer> trainerClass,
                  FactoryCapability[] requiredCapabilities,
                  AssetResolver assetResolver) {
            this.trainerClass = trainerClass;
            this.requiredCapabilities = requiredCapabilities;
            this.assetResolver = assetResolver;
        }

        public Class<? extends BaseTrainer> trainerClass() {
            return trainerClass;
        }

        public FactoryCapability[] requiredCapabilities() {
            return requiredCapabilities.clone();
        }

        /** The resolver for the stage's extra assets. */
        public AssetResolver assetResolver() {
            return assetResolver;
        }
    }

    /** Resolves the extra assets a stage needs. */
    public interface AssetResolver {
        /**
         * @return the resolved assets, or {@code null} when the stage cannot
         *         run with the given configuration
         */
        ResolvedAssets resolve(FactoryArgs args, LoadedModel loaded);
    }

    /**
     * The assets a stage resolved.
     *
     * @param referenceModel the frozen reference policy, or {@code null}
     * @param referenceForward the reference forward, or {@code null}
     * @param valueModel the value-head model, or {@code null}
     * @param rewardForward the reward computation, or {@code null}
     * @param policyValueForward the policy-and-value computation, or {@code null}
     */
    public record ResolvedAssets(Module referenceModel,
                                 LlmForward referenceForward,
                                 ValueHeadModel valueModel,
                                 RewardTrainer.RewardForward rewardForward,
                                 PPOTrainer.PolicyValueForward policyValueForward) {
        public static ResolvedAssets none() {
            return new ResolvedAssets(null, null, null, null, null);
        }
    }

    /** The stage table. */
    private static final Map<Stage, StageSpec> SPECS = new EnumMap<>(Stage.class);

    static {
        SPECS.put(Stage.PT, new StageSpec(SFTTrainer.class,
                new FactoryCapability[0], StageRouter::resolveNone));
        // ★ LF-1: the SFT stage resolves a reference policy so the ASFT
        //   loss has its KL anchor. The resolution is lazy in the sense that
        //   the reference is only <i>used</i> when the loss type is "asft" —
        //   but it must be <i>available</i>, so the resolver runs here.
        SPECS.put(Stage.SFT, new StageSpec(SFTTrainer.class,
                new FactoryCapability[0], StageRouter::resolveSftAssets));
        SPECS.put(Stage.RM, new StageSpec(RewardTrainer.class,
                new FactoryCapability[]{FactoryCapability.RM_TRAINER},
                StageRouter::resolveValueHead));
        SPECS.put(Stage.PPO, new StageSpec(PPOTrainer.class,
                new FactoryCapability[]{FactoryCapability.PPO_TRAINER},
                StageRouter::resolvePpoAssets));
        SPECS.put(Stage.DPO, new StageSpec(DPOTrainer.class,
                new FactoryCapability[]{FactoryCapability.REFERENCE_MODEL},
                StageRouter::resolveReference));
        SPECS.put(Stage.KTO, new StageSpec(KTOTrainer.class,
                new FactoryCapability[]{FactoryCapability.KTO_TRAINER},
                StageRouter::resolveReference));
        SPECS.put(Stage.ORPO, new StageSpec(ORPOTrainer.class,
                new FactoryCapability[]{FactoryCapability.REFERENCE_FREE_PREF_LOSS},
                StageRouter::resolveNone));
        SPECS.put(Stage.GRPO, new StageSpec(GRPOTrainer.class,
                new FactoryCapability[]{FactoryCapability.GRPO_TRAINER},
                StageRouter::resolveRewardFunction));
    }

    /** The specification for a stage. */
    public static StageSpec spec(Stage stage) {
        StageSpec s = SPECS.get(stage);
        if (s == null) {
            throw new IllegalArgumentException("No stage specification for " + stage);
        }
        return s;
    }

    /** All the specifications. */
    public static Map<Stage, StageSpec> specs() {
        return java.util.Collections.unmodifiableMap(SPECS);
    }

    // =====================================================================
    //  Asset resolvers
    // =====================================================================

    private static ResolvedAssets resolveNone(FactoryArgs args, LoadedModel loaded) {
        return ResolvedAssets.none();
    }

    /**
     * Resolves the frozen reference policy for DPO and KTO.
     *
     * <p>Three cases, in the order upstream LLaMA-Factory applies them:</p>
     * <ol>
     *   <li>an explicit {@code ref_model} path → load that model;</li>
     *   <li>adapter training with no explicit reference → the base model
     *       (with the adapter disabled) serves as the reference;</li>
     *   <li>full-parameter training with no reference → the stage cannot
     *       run.</li>
     * </ol>
     */
    /**
     * Resolves the assets of the SFT stage.
     *
     * <p>Only the ASFT loss needs a reference policy (for its KL anchor).
     * When the loss is anything else, no reference is resolved at all — the
     * SFT stage then costs exactly one forward pass per step, as before.</p>
     */
    private static ResolvedAssets resolveSftAssets(FactoryArgs args, LoadedModel loaded) {
        FinetuningArgs f = args.finetuning();
        boolean asft = f.useAsftLoss();
        if (!asft) {
            return ResolvedAssets.none();
        }
        return resolveReference(args, loaded);
    }

    private static ResolvedAssets resolveReference(FactoryArgs args, LoadedModel loaded) {        String refPath = args.finetuning().refModel();
        boolean hasExplicitRef = refPath != null && !refPath.isBlank();

        if (hasExplicitRef) {
            try {
                LoadedModel ref = ModelLoader.loadReference(refPath);
                return new ResolvedAssets(ref.module(),
                        TrainerFactory.causalForward(ref), null, null, null);
            } catch (RuntimeException e) {
                LOG.warning("Could not load the reference model at '" + refPath
                        + "': " + e.getMessage());
                return null;
            }
        }

        // No explicit reference. For adapter training the base model can act
        // as the reference (upstream behaviour); for full-parameter training
        // there is nothing to fall back to.
        if (args.finetuning().finetuningType().needsPeft()) {
            // The base model is the reference: same weights, no adapter.
            return new ResolvedAssets(loaded.baseModule(),
                    TrainerFactory.causalForwardBase(loaded), null, null, null);
        }
        return null;
    }

    /**
     * Resolves the value head for the RM stage.
     *
     * <p>Two sources, in order:</p>
     * <ol>
     *   <li>an explicit {@code reward_model} path → load that model and
     *       attach a fresh value head to it;</li>
     *   <li>otherwise → attach a value head to the <b>policy</b> model, so
     *       the RM stage trains the head on top of the base weights (the
     *       standard "train a reward model from a pretrained LM" setup).</li>
     * </ol>
     *
     * <p>In both cases the base model is frozen and only the head trains.
     * The port used to pass {@code rewardForward = null}, which made the
     * stage throw on the first batch unless the collator had precomputed
     * rewards — which no collator did.</p>
     */
    private static ResolvedAssets resolveValueHead(FactoryArgs args, LoadedModel loaded) {
        String rmPath = args.finetuning().rewardModel();
        LoadedModel source = loaded;
        if (rmPath != null && !rmPath.isBlank()) {
            try {
                source = ModelLoader.loadReference(rmPath);
            } catch (RuntimeException e) {
                LOG.warning("Could not load the reward model at '" + rmPath
                        + "': " + e.getMessage());
                return null;
            }
        }
        CausalLM causal = source.causalLM();
        int hidden = causal != null ? causal.hiddenSize() : 4096;
        ValueHeadModel vhm = new ValueHeadModel(source.module(), hidden);
        vhm.freezeBase();
        return new ResolvedAssets(null, null, vhm, vhm.rewardForward(), null);
    }

    /**
     * Resolves the reward model and value model for the PPO stage.
     */
    private static ResolvedAssets resolvePpoAssets(FactoryArgs args, LoadedModel loaded) {
        String rmPath = args.finetuning().rewardModel();
        if (rmPath == null || rmPath.isBlank()) {
            // PPO needs a *separate* reward model: the policy cannot also be
            // its own critic.
            return null;
        }
        try {
            LoadedModel rm = ModelLoader.loadReference(rmPath);
            CausalLM rmCausal = rm.causalLM();
            int hidden = rmCausal != null ? rmCausal.hiddenSize() : 4096;
            ValueHeadModel vhm = new ValueHeadModel(rm.module(), hidden);
            vhm.freezeBase();

            // The critic runs on the policy model.
            CausalLM policyCausal = loaded.causalLM();
            int policyHidden = policyCausal != null ? policyCausal.hiddenSize() : hidden;
            ValueHeadModel critic = new ValueHeadModel(loaded.baseModule(), policyHidden);

            return new ResolvedAssets(null, null, vhm,
                    vhm.rewardForward(), critic.policyValueForward());
        } catch (RuntimeException e) {
            LOG.warning("Could not load the reward model at '" + rmPath
                    + "': " + e.getMessage());
            return null;
        }
    }

    /**
     * Resolves the programmatic reward source for GRPO.
     */
    private static ResolvedAssets resolveRewardFunction(FactoryArgs args, LoadedModel loaded) {
        String rmPath = args.finetuning().rewardModel();
        if (rmPath == null || rmPath.isBlank()) {
            return null;
        }
        try {
            LoadedModel rm = ModelLoader.loadReference(rmPath);
            CausalLM rmCausal = rm.causalLM();
            int hidden = rmCausal != null ? rmCausal.hiddenSize() : 4096;
            ValueHeadModel vhm = new ValueHeadModel(rm.module(), hidden);
            vhm.freezeBase();
            return new ResolvedAssets(null, null, vhm, vhm.rewardForward(), null);
        } catch (RuntimeException e) {
            LOG.warning("Could not load the reward model at '" + rmPath
                    + "': " + e.getMessage());
            return null;
        }
    }

    // =====================================================================
    //  The check
    // =====================================================================

    /**
     * Verifies that the stage can actually run with this configuration.
     *
     * @throws UnsupportedFeatureException when a required asset is missing
     */
    public static void verify(FactoryArgs args, LoadedModel loaded) {
        Stage stage = args.finetuning().stage();
        StageSpec spec = spec(stage);

        // The trainer class itself must exist and be usable.
        for (FactoryCapability cap : spec.requiredCapabilities()) {
            boolean available = org.bytedeco.pytorch.llm.llamafactory.hparams
                    .CapabilityRequirements.implemented().contains(cap);
            if (!available) {
                throw new UnsupportedFeatureException(cap,
                        "stage=" + stage.wireName(),
                        remediationFor(stage, cap));
            }
        }

        // The assets must resolve.
        ResolvedAssets assets = spec.assetResolver.resolve(args, loaded);
        if (assets == null) {
            throw new UnsupportedFeatureException(
                    missingCapabilityFor(stage),
                    "stage=" + stage.wireName(),
                    remediationFor(stage, missingCapabilityFor(stage)));
        }
    }

    private static FactoryCapability missingCapabilityFor(Stage stage) {
        return switch (stage) {
            case RM -> FactoryCapability.RM_TRAINER;
            case PPO -> FactoryCapability.PPO_TRAINER;
            case GRPO -> FactoryCapability.GRPO_TRAINER;
            default -> FactoryCapability.REFERENCE_MODEL;
        };
    }

    private static String remediationFor(Stage stage, FactoryCapability cap) {
        return switch (stage) {
            case RM -> "The RM stage needs a value head or a reward forward path. "
                    + "Set 'reward_model' to a local path, or use stage=dpo for "
                    + "preference training.";
            case PPO -> "The PPO stage needs a reward model, a value model and a "
                    + "rollout generator. Set 'reward_model' to a local path.";
            case GRPO -> "The GRPO stage needs a programmatic reward source. Set "
                    + "'reward_model' to a local path, or wire a verifier into "
                    + "the trainer.";
            case KTO -> "The KTO stage needs the KTO trainer and, for the KL "
                    + "term, a reference model. Set 'ref_model'.";
            default -> "This preference loss compares against a reference "
                    + "policy. Set 'ref_model', or use finetuning_type=lora so "
                    + "the base model serves as the reference.";
        };
    }
}
