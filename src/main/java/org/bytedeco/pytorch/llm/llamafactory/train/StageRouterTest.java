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
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningType;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.llm.llamafactory.hparams.UnsupportedFeatureException;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader.LoadedModel;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.DPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.GRPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.KTOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.ORPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.PPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer;

import java.util.ArrayList;
import java.util.List;

/**
 * LF-2 — the declarative stage table.
 *
 * <p>The bug this suite guards against is the port's original sin: the
 * factory would <b>substitute a different trainer</b> when it could not
 * find the right one, and log a message that was simply untrue. The KTO
 * stage claimed "KTOTrainer not on classpath" while {@link KTOTrainer}
 * sat two packages away in the same repository, and then trained an SFT
 * objective while reporting success.</p>
 *
 * <p>The suite verifies that each stage now produces <i>its own</i> trainer,
 * that the reference policy is actually resolved for the stages that need
 * one, and that a stage whose assets cannot be resolved fails loudly
 * instead of degrading.</p>
 */
public final class StageRouterTest {

    private int checks = 0;
    private int failures = 0;

    public static void main(String[] args) {
        StageRouterTest t = new StageRouterTest();
        t.run();
        System.out.println();
        System.out.println(t.checks + " checks, " + t.failures + " failures");
        if (t.failures > 0) {
            System.out.println("STAGE ROUTER = FAILED");
            System.exit(1);
        }
        System.out.println("STAGE ROUTER = OK");
    }

    private void run() {
        everyStageHasASpec();
        specsDeclareTheRightTrainer();
        ktoProducesAKtoTrainer();
        dpoProducesADpoTrainer();
        orpoProducesAnOrpoTrainer();
        sftProducesAnSftTrainer();
        rmProducesARewardTrainer();
        referenceIsResolvedForAdapterTraining();
        fullParameterTrainingWithoutAReferenceIsRefused();
        ppoWithoutARewardModelIsRefused();
        theKtoConfigCarriesTheUpstreamWeights();
        theReferencePolicyMustDifferFromThePolicy();
    }

    // =====================================================================
    //  1. Every stage must have a specification
    // =====================================================================

    private void everyStageHasASpec() {
        for (Stage s : Stage.values()) {
            check(StageRouter.specs().containsKey(s),
                    "stage " + s.wireName() + " has a specification");
        }
    }

    // =====================================================================
    //  2. The specification must name the right trainer
    // =====================================================================

    private void specsDeclareTheRightTrainer() {
        check(StageRouter.spec(Stage.SFT).trainerClass() == SFTTrainer.class,
                "SFT → SFTTrainer");
        check(StageRouter.spec(Stage.PT).trainerClass() == SFTTrainer.class,
                "PT → SFTTrainer");
        check(StageRouter.spec(Stage.DPO).trainerClass() == DPOTrainer.class,
                "DPO → DPOTrainer");
        check(StageRouter.spec(Stage.KTO).trainerClass() == KTOTrainer.class,
                "KTO → KTOTrainer");
        check(StageRouter.spec(Stage.ORPO).trainerClass() == ORPOTrainer.class,
                "ORPO → ORPOTrainer");
        check(StageRouter.spec(Stage.RM).trainerClass() == RewardTrainer.class,
                "RM → RewardTrainer");
        check(StageRouter.spec(Stage.PPO).trainerClass() == PPOTrainer.class,
                "PPO → PPOTrainer");
        check(StageRouter.spec(Stage.GRPO).trainerClass() == GRPOTrainer.class,
                "GRPO → GRPOTrainer");
    }

    // =====================================================================
    //  3. The KTO stage must produce a KTO trainer
    // =====================================================================

    private void ktoProducesAKtoTrainer() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.KTO)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        try {
            BaseTrainer t = TrainerFactory.create(args, loaded, 4);
            check(t instanceof KTOTrainer,
                    "stage=kto produces a KTOTrainer (got "
                            + t.getClass().getSimpleName() + ")");
            check(!(t instanceof SFTTrainer),
                    "stage=kto does NOT produce an SFTTrainer");
        } catch (RuntimeException e) {
            fail("stage=kto produces a KTOTrainer", e.getMessage());
        }
    }

    // =====================================================================
    //  4. The DPO stage must produce a DPO trainer
    // =====================================================================

    private void dpoProducesADpoTrainer() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.DPO)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        try {
            BaseTrainer t = TrainerFactory.create(args, loaded, 4);
            check(t instanceof DPOTrainer,
                    "stage=dpo produces a DPOTrainer (got "
                            + t.getClass().getSimpleName() + ")");
        } catch (RuntimeException e) {
            fail("stage=dpo produces a DPOTrainer", e.getMessage());
        }
    }

    // =====================================================================
    //  5. The ORPO stage
    // =====================================================================

    private void orpoProducesAnOrpoTrainer() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.ORPO)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        try {
            BaseTrainer t = TrainerFactory.create(args, loaded, 4);
            check(t instanceof ORPOTrainer,
                    "stage=orpo produces an ORPOTrainer (got "
                            + t.getClass().getSimpleName() + ")");
        } catch (RuntimeException e) {
            fail("stage=orpo produces an ORPOTrainer", e.getMessage());
        }
    }

    // =====================================================================
    //  6. The SFT stage
    // =====================================================================

    private void sftProducesAnSftTrainer() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.SFT)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        try {
            BaseTrainer t = TrainerFactory.create(args, loaded, 4);
            check(t instanceof SFTTrainer,
                    "stage=sft produces an SFTTrainer (got "
                            + t.getClass().getSimpleName() + ")");
        } catch (RuntimeException e) {
            fail("stage=sft produces an SFTTrainer", e.getMessage());
        }
    }

    // =====================================================================
    //  7. The RM stage must attach a real value head
    // =====================================================================

    private void rmProducesARewardTrainer() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.RM)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        try {
            BaseTrainer t = TrainerFactory.create(args, loaded, 4);
            check(t instanceof RewardTrainer,
                    "stage=rm produces a RewardTrainer (got "
                            + t.getClass().getSimpleName() + ")");
            // The reward forward must not be null: a null forward makes the
            // trainer throw on the first batch.
            RewardTrainer rm = (RewardTrainer) t;
            check(rm.rewardForward() != null,
                    "the RM trainer has a reward forward attached");
        } catch (RuntimeException e) {
            fail("stage=rm produces a RewardTrainer", e.getMessage());
        }
    }

    // =====================================================================
    //  8. The reference policy must be resolved for adapter training
    // =====================================================================

    private void referenceIsResolvedForAdapterTraining() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.DPO)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        StageRouter.ResolvedAssets assets =
                StageRouter.spec(Stage.DPO).assetResolver().resolve(args, loaded);
        check(assets != null, "the DPO assets resolve for adapter training");
        if (assets != null) {
            check(assets.referenceModel() != null,
                    "a reference model is resolved for adapter training");
            check(assets.referenceForward() != null,
                    "a reference forward is resolved for adapter training");
        }
    }

    // =====================================================================
    //  9. Full-parameter training with no reference must be refused
    // =====================================================================

    private void fullParameterTrainingWithoutAReferenceIsRefused() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.DPO)
                        .finetuningType(FinetuningType.FULL)
                        .build())
                .build();
        StageRouter.ResolvedAssets assets =
                StageRouter.spec(Stage.DPO).assetResolver().resolve(args, loaded);
        check(assets == null,
                "full-parameter DPO without a reference model resolves to nothing");

        try {
            StageRouter.verify(args, loaded);
            fail("the refusal is loud", "verify() returned normally");
        } catch (UnsupportedFeatureException e) {
            check(e.getMessage().contains("REFERENCE_MODEL"),
                    "the refusal names the missing reference model");
            pass("the refusal is loud");
        } catch (RuntimeException e) {
            pass("the refusal is loud");
        }
    }

    // =====================================================================
    //  10. PPO without a reward model must be refused
    // =====================================================================

    private void ppoWithoutARewardModelIsRefused() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.PPO)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        try {
            StageRouter.verify(args, loaded);
            fail("PPO without a reward model is refused", "verify() returned normally");
        } catch (RuntimeException e) {
            check(e.getMessage() != null && e.getMessage().contains("reward_model"),
                    "the PPO refusal names the missing reward_model");
            pass("PPO without a reward model is refused");
        }
    }

    // =====================================================================
    //  11. The KTO config must carry the upstream weights
    // =====================================================================

    private void theKtoConfigCarriesTheUpstreamWeights() {
        // Adapter training: the base model is the implicit reference.
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .finetuningType(FinetuningType.LORA)
                        .prefBeta(0.25)
                        .ktoChosenWeight(2.0)
                        .ktoRejectedWeight(0.5)
                        .build())
                .build();
        var cfg = TrainerFactory.ktoConfig(args, 10);
        check(Math.abs(cfg.beta() - 0.25) < 1e-9,
                "pref_beta reaches the KTO config (got " + cfg.beta() + ")");
        check(Math.abs(cfg.gammaC() - 2.0) < 1e-9,
                "kto_chosen_weight reaches gamma_c (got " + cfg.gammaC() + ")");
        check(Math.abs(cfg.gammaD() - 0.5) < 1e-9,
                "kto_rejected_weight reaches gamma_d (got " + cfg.gammaD() + ")");
        check(cfg.referenceFree() < 0.5,
                "KTO with an implicit reference is not reference-free");

        // Full-parameter training without a ref_model: reference-free.
        FactoryArgs full = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .finetuningType(FinetuningType.FULL)
                        .build())
                .build();
        var cfg2 = TrainerFactory.ktoConfig(full, 10);
        check(cfg2.referenceFree() > 0.5,
                "KTO without any reference runs reference-free");
    }

    // =====================================================================
    //  12. The reference policy must differ from the policy
    // =====================================================================

    /**
     * The single most dangerous failure mode of PEFT preference training.
     *
     * <p>If the reference runs <i>with</i> the adapter, the policy and the
     * reference produce identical log-probabilities, the preference margin
     * is identically zero, and the loss is a constant with no gradient. The
     * run appears to succeed and learns nothing.</p>
     *
     * <p>Note that at initialisation the LoRA B matrix is zero, so the
     * adapter contributes nothing and the policy and the reference agree
     * <i>by construction</i>. The test therefore perturbs B first — that
     * is the state a run is actually in after the first optimizer step.</p>
     */
    private void theReferencePolicyMustDifferFromThePolicy() {
        LoadedModel loaded = tinyModel();
        FactoryArgs args = FactoryArgs.builder()
                .model(org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.DPO)
                        .finetuningType(FinetuningType.LORA)
                        .build())
                .build();
        StageRouter.ResolvedAssets assets =
                StageRouter.spec(Stage.DPO).assetResolver().resolve(args, loaded);
        if (assets == null || assets.referenceForward() == null) {
            fail("the reference policy differs from the policy", "assets did not resolve");
            return;
        }

        // At initialisation the adapter is a no-op, so policy == reference.
        org.bytedeco.pytorch.Tensor ids = zerosIds();
        double before = TrainerFactory.causalForward(loaded).forward(ids, null)
                .sub(assets.referenceForward().forward(ids, null)).abs().max().item_double();
        check(before < 1e-9,
                "at initialisation the zero-initialised adapter is a no-op (max |Δ| = "
                        + before + ")");

        // Perturb the adapter the way an optimizer step would.
        boolean perturbed = perturbLoRA(loaded);
        check(perturbed, "the LoRA B matrix was perturbed");

        double after = TrainerFactory.causalForward(loaded).forward(ids, null)
                .sub(assets.referenceForward().forward(ids, null)).abs().max().item_double();
        check(after > 1e-6,
                "after the adapter moves, the reference differs from the policy "
                        + "(max |Δ| = " + after + ")");
        check(after < 1e6, "the difference is finite (max |Δ| = " + after + ")");

        // And the reference must be restored to adapter-enabled afterwards.
        check(loaded.causalLM().adaptersEnabled(),
                "the policy's adapters are re-enabled after the reference forward");
    }

    /** A batch of zero token ids. */
    private org.bytedeco.pytorch.Tensor zerosIds() {
        return org.bytedeco.pytorch.global.torch.zeros(
                new long[]{1, 6},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long)));
    }

    /**
     * Fills every LoRA B matrix with a small constant, which is what a
     * trained adapter looks like.
     */
    private boolean perturbLoRA(LoadedModel loaded) {
        org.bytedeco.pytorch.llm.transformers.CausalLM causal = loaded.causalLM();
        if (causal == null) return false;
        boolean any = false;
        for (org.bytedeco.pytorch.llm.peft.LoraLinear adapter
                : causal.loraAdapters().values()) {
            org.bytedeco.pytorch.Tensor b = adapter.loraB();
            if (b == null || !b.defined()) continue;
            // The adapter parameter is a leaf with grad tracking, so the
            // perturbation must run under no_grad and use an out-of-place
            // copy — an in-place fill_ on a tracked tensor is rejected.
            try (org.bytedeco.pytorch.NoGradGuard guard =
                         new org.bytedeco.pytorch.NoGradGuard()) {
                org.bytedeco.pytorch.Tensor filled =
                        org.bytedeco.pytorch.global.torch.full_like(b,
                                new org.bytedeco.pytorch.Scalar(0.05));
                b.copy_(filled);
            }
            any = true;
        }
        return any;
    }

    // =====================================================================
    //  Helpers
    // =====================================================================

    /** A tiny GPT-2 loaded through the real loader. */
    private LoadedModel tinyModel() {
        org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs ma =
                org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs.builder()
                        .modelNameOrPath("gpt2").build();
        org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs fa =
                FinetuningArgs.builder()
                        .finetuningType(FinetuningType.LORA)
                        .loraRank(2)
                        .build();
        return ModelLoader.load(ma, fa);
    }

    // =====================================================================
    //  Harness
    // =====================================================================

    private void check(boolean ok, String label) {
        checks++;
        if (ok) {
            System.out.println("  " + label + "  OK");
        } else {
            failures++;
            System.out.println("  " + label + "  *** FAIL ***");
        }
    }

    private void pass(String label) {
        check(true, label);
    }

    private void fail(String label, String detail) {
        checks++;
        failures++;
        System.out.println("  " + label + "  *** FAIL ***");
        if (detail != null) {
            System.out.println("      " + detail);
        }
    }
}
