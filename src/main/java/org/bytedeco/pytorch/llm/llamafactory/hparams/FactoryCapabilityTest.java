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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * LF-0 — the capability table and the start-up validation.
 *
 * <p>This suite is the regression gate for the port's most dangerous class
 * of defect: the <b>silent no-op</b>. Before LF-0, a user could set
 * {@code use_galore: true}, {@code use_oft: true}, {@code use_muon: true},
 * {@code stage: kto} and thirty other keys, and the run would complete
 * "successfully" while training something entirely different.</p>
 *
 * <p>The suite checks four properties:</p>
 * <ol>
 *   <li>every capability the configuration asks for that the port cannot
 *       deliver is <b>reported</b> (fatal ones abort the run);</li>
 *   <li>the <b>default</b> configuration validates cleanly — the port must
 *       not be unusable out of the box;</li>
 *   <li>the error message names the capability, the triggering key and a
 *       remediation, so the user can act without a support round-trip;</li>
 *   <li>the upstream v0.9.5 configuration keys round-trip through the
 *       argument classes.</li>
 * </ol>
 */
public final class FactoryCapabilityTest {

    private int checks = 0;
    private int failures = 0;
    private final List<String> failureMessages = new ArrayList<>();

    public static void main(String[] args) {
        FactoryCapabilityTest t = new FactoryCapabilityTest();
        t.run();
        System.out.println();
        System.out.println(t.checks + " checks, " + t.failures + " failures");
        if (t.failures > 0) {
            System.out.println("FACTORY CAPABILITY = FAILED");
            System.exit(1);
        }
        System.out.println("FACTORY CAPABILITY = OK");
    }

    private void run() {
        defaultConfigValidates();
        unsupportedFeaturesAreFatal();
        implementedFeaturesAreAccepted();
        errorMessageIsActionable();
        deadKeysAreAdvisoryOnly();
        implementedKeysAreNotReportedAsDead();
        ktoStageIsRefused();
        referenceFreeLossesNeedNoReferenceModel();
        upstreamKeysRoundTrip();
        implementedSetIsHonest();
        allMismatchesReportedTogether();
    }

    // =====================================================================
    //  1. The default configuration must work
    // =====================================================================

    private void defaultConfigValidates() {
        FactoryArgs args = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .build();
        try {
            args.validate();
            pass("the default configuration validates");
        } catch (RuntimeException e) {
            fail("the default configuration validates", e.getMessage());
        }
    }

    // =====================================================================
    //  2. Unsupported features must abort the run
    // =====================================================================

    private void unsupportedFeaturesAreFatal() {
        // Every one of these used to be accepted and silently ignored.
        record Case(String label, FinetuningArgs ft) {}
        List<Case> cases = new ArrayList<>();
        cases.add(new Case("use_galore",
                FinetuningArgs.builder().useGalore(true).build()));
        cases.add(new Case("use_apollo",
                FinetuningArgs.builder().useApollo(true).build()));
        cases.add(new Case("use_muon",
                FinetuningArgs.builder().useMuon(true).build()));
        cases.add(new Case("use_adam_mini",
                FinetuningArgs.builder().useAdamMini(true).build()));
        cases.add(new Case("use_llama_pro",
                FinetuningArgs.builder().useLlamaPro(true).build()));
        cases.add(new Case("use_mixture_of_depths",
                FinetuningArgs.builder().useMixtureOfDepths(true).build()));
        cases.add(new Case("loraplus_lr_ratio",
                FinetuningArgs.builder().loraplusLrRatio(16.0).build()));
        for (Case c : cases) {
            FactoryArgs args = FactoryArgs.builder()
                    .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                    .finetuning(c.ft())
                    .build();
            try {
                args.validate();
                fail(c.label() + " is refused", "validate() accepted it silently");
            } catch (UnsupportedFeatureException e) {
                pass(c.label() + " is refused");
            } catch (IllegalArgumentException e) {
                // An aggregated multi-mismatch error is also acceptable.
                pass(c.label() + " is refused");
            }
        }
    }

    // =====================================================================
    //  2b. The features that LF-1/LF-3 implemented must now be ACCEPTED
    // =====================================================================

    /**
     * The complementary assertion of {@link #unsupportedFeaturesAreFatal()}.
     *
     * <p>Before LF-1/LF-3 these were silently ignored — declared in the
     * config, never consumed. Now that they are really wired, the
     * capability gate must <b>let them through</b>. If it still refuses
     * them, the gate is stale and the feature is unreachable in practice.</p>
     */
    private void implementedFeaturesAreAccepted() {
        record Case(String label, FinetuningArgs ft) {}
        List<Case> cases = new ArrayList<>();
        cases.add(new Case("use_dora",
                FinetuningArgs.builder().useDora(true).build()));
        cases.add(new Case("use_oft",
                FinetuningArgs.builder().useOft(true).build()));
        cases.add(new Case("pissa_init",
                FinetuningArgs.builder().pissaInit(true).build()));
        cases.add(new Case("loftq_bits",
                FinetuningArgs.builder().loftqBits(4).build()));
        cases.add(new Case("use_eaft_loss",
                FinetuningArgs.builder().useEaftLoss(true).build()));
        cases.add(new Case("use_asft_loss",
                FinetuningArgs.builder().useAsftLoss(true).build()));
        cases.add(new Case("finetuning_type=ia3",
                FinetuningArgs.builder().finetuningType(FinetuningType.IA3).build()));
        cases.add(new Case("finetuning_type=prompt",
                FinetuningArgs.builder().finetuningType(FinetuningType.PROMPT).build()));
        cases.add(new Case("finetuning_type=prefix",
                FinetuningArgs.builder().finetuningType(FinetuningType.PREFIX).build()));

        for (Case c : cases) {
            FactoryArgs args = FactoryArgs.builder()
                    .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                    .finetuning(c.ft())
                    .build();
            try {
                args.validate();
                pass(c.label() + " is accepted");
            } catch (UnsupportedFeatureException e) {
                fail(c.label() + " is accepted", "refused: " + e.getMessage());
            } catch (IllegalArgumentException e) {
                fail(c.label() + " is accepted", "refused: " + e.getMessage());
            }
        }
    }

    // =====================================================================
    //  3. The error message must be actionable
    // =====================================================================

    private void errorMessageIsActionable() {
        FactoryArgs args = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .finetuning(FinetuningArgs.builder().useGalore(true).build())
                .build();
        try {
            args.validate();
            fail("the message names the capability", "no exception was raised");
            return;
        } catch (RuntimeException e) {
            String msg = e.getMessage();
            check(msg != null && msg.contains("GA_LORE"),
                    "the message names the capability (GA_LORE)");
            check(msg != null && msg.contains("use_galore"),
                    "the message names the triggering key (use_galore)");
            check(msg != null && msg.contains("remediation"),
                    "the message offers a remediation");
        }
    }

    // =====================================================================
    //  4. Dead keys warn but do not abort
    // =====================================================================

    private void deadKeysAreAdvisoryOnly() {
        // streaming is parsed but the loader is in-memory only; it does not
        // change what is trained, so it must not abort the run.
        FactoryArgs args = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .data(DataArgs.builder().streaming(true).build())
                .build();
        try {
            args.validate();
            pass("a dead configuration key does not abort the run");
        } catch (RuntimeException e) {
            fail("a dead configuration key does not abort the run", e.getMessage());
        }

        // But it must be reported as advisory, not silently accepted.
        List<CapabilityRequirements.Request> reqs =
                CapabilityRequirements.requested(args);
        boolean found = false;
        for (CapabilityRequirements.Request r : reqs) {
            if (r.capability == FactoryCapability.DEAD_CONFIG_KEY
                    && "streaming".equals(r.configKey)) {
                found = true;
                check(!r.fatal, "streaming is advisory, not fatal");
            }
        }
        check(found, "the dead key streaming is reported");
    }

    /**
     * ★ LF-11: the keys that are now implemented must no longer be
     * reported as dead.
     *
     * <p>Each of these was parsed and then dropped on the floor. A dead-key
     * report that names a key the factory actually honours is worse than no
     * report at all: it teaches the user to ignore the diagnostics.</p>
     */
    private void implementedKeysAreNotReportedAsDead() {
        FactoryArgs args = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .data(DataArgs.builder()
                        .maxSamples(10)
                        .defaultSystem("You are helpful.")
                        .maskHistory(true)
                        .build())
                .training(TrainingArgs.builder()
                        .plotLoss(true)
                        .doTrain(false)
                        .doEval(true)
                        .doPredict(true)
                        .overwriteOutputDir(true)
                        .groupByLength(true)
                        .build())
                .build();
        List<String> dead = new java.util.ArrayList<>();
        for (CapabilityRequirements.Request r : CapabilityRequirements.requested(args)) {
            if (r.capability == FactoryCapability.DEAD_CONFIG_KEY) {
                dead.add(r.configKey);
            }
        }
        for (String key : new String[]{"plot_loss", "do_train", "do_eval", "do_predict",
                "overwrite_output_dir", "max_samples", "default_system",
                "mask_history", "eval_dataset", "media_dir"}) {
            check(!dead.contains(key), "the implemented key " + key
                    + " is not reported as dead");
        }
    }

    // =====================================================================
    //  5. The KTO stage must not silently degrade to SFT
    // =====================================================================

    /**
     * The KTO stage must produce a KTO trainer.
     *
     * <p>Before LF-2 it produced an SFTTrainer — the port's original sin.
     * The capability table now lists the KTO trainer as implemented, so the
     * stage must validate.</p>
     */
    private void ktoStageIsRefused() {
        FactoryArgs args = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .finetuning(FinetuningArgs.builder().stage(Stage.KTO).build())
                .build();
        try {
            args.validate();
            pass("stage=kto validates now that the KTO trainer is wired up");
        } catch (RuntimeException e) {
            fail("stage=kto validates now that the KTO trainer is wired up",
                    e.getMessage());
        }
    }

    // =====================================================================
    //  6. Reference-free losses must not demand a reference model
    // =====================================================================

    private void referenceFreeLossesNeedNoReferenceModel() {
        for (String loss : new String[]{"orpo", "simpo", "sft"}) {
            check(!CapabilityRequirements.requiresReferenceModel(loss),
                    loss + " does not require a reference model");
        }
        for (String loss : new String[]{"sigmoid", "hinge", "ipo", "kto_pair"}) {
            check(CapabilityRequirements.requiresReferenceModel(loss),
                    loss + " requires a reference model");
        }

        // ORPO with no reference model must validate.
        FactoryArgs orpo = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .finetuning(FinetuningArgs.builder()
                        .stage(Stage.ORPO).prefLoss("orpo").build())
                .build();
        try {
            orpo.validate();
            pass("ORPO without a reference model validates");
        } catch (RuntimeException e) {
            fail("ORPO without a reference model validates", e.getMessage());
        }
    }

    // =====================================================================
    //  7. The upstream v0.9.5 keys must round-trip
    // =====================================================================

    private void upstreamKeysRoundTrip() {
        // The upstream v0.9.5 FinetuningArguments keys this port added.
        record KV(String key, Object value, java.util.function.Consumer<FinetuningArgs.Builder> set,
                  java.util.function.Function<FinetuningArgs, Object> get) {}
        List<KV> keys = new ArrayList<>();
        keys.add(new KV("use_dft_loss", true,
                b -> b.useDftLoss(true), a -> a.useDftLoss()));
        keys.add(new KV("use_eaft_loss", true,
                b -> b.useEaftLoss(true), a -> a.useEaftLoss()));
        keys.add(new KV("eaft_alpha", 2.5,
                b -> b.eaftAlpha(2.5), a -> a.eaftAlpha()));
        keys.add(new KV("use_asft_loss", true,
                b -> b.useAsftLoss(true), a -> a.useAsftLoss()));
        keys.add(new KV("asft_alpha", 0.3,
                b -> b.asftAlpha(0.3), a -> a.asftAlpha()));
        keys.add(new KV("ld_alpha", 0.7,
                b -> b.ldAlpha(0.7), a -> a.ldAlpha()));
        keys.add(new KV("pref_bco_weight", 0.4,
                b -> b.prefBcoWeight(0.4), a -> a.prefBcoWeight()));
        keys.add(new KV("ppo_target", 7.5,
                b -> b.ppoTarget(7.5), a -> a.ppoTarget()));
        keys.add(new KV("oft_rank", 32,
                b -> b.oftRank(32), a -> a.oftRank()));
        keys.add(new KV("oft_block_size", 64,
                b -> b.oftBlockSize(64), a -> a.oftBlockSize()));
        keys.add(new KV("oft_target", "q_proj,v_proj",
                b -> b.oftTarget("q_proj,v_proj"), a -> a.oftTarget()));
        keys.add(new KV("module_dropout", 0.1,
                b -> b.moduleDropout(0.1), a -> a.moduleDropout()));
        keys.add(new KV("freeze_vision_tower", true,
                b -> b.freezeVisionTower(true), a -> a.freezeVisionTower()));
        keys.add(new KV("freeze_multi_modal_projector", true,
                b -> b.freezeMultiModalProjector(true), a -> a.freezeMultiModalProjector()));
        keys.add(new KV("freeze_language_model", true,
                b -> b.freezeLanguageModel(true), a -> a.freezeLanguageModel()));
        keys.add(new KV("compute_accuracy", true,
                b -> b.computeAccuracy(true), a -> a.computeAccuracy()));
        keys.add(new KV("disable_shuffling", true,
                b -> b.disableShuffling(true), a -> a.disableShuffling()));
        keys.add(new KV("early_stopping_steps", 5,
                b -> b.earlyStoppingSteps(5), a -> a.earlyStoppingSteps()));
        keys.add(new KV("include_effective_tokens_per_second", true,
                b -> b.includeEffectiveTokensPerSecond(true),
                a -> a.includeEffectiveTokensPerSecond()));

        for (KV kv : keys) {
            // 1) parse from a flat snake_case map
            Map<String, Object> raw = new LinkedHashMap<>();
            raw.put(kv.key(), kv.value());
            FinetuningArgs parsed = FinetuningArgs.fromMap(raw);
            Object got = kv.get().apply(parsed);
            check(kv.value().equals(got),
                    "fromMap parses " + kv.key() + " (expected " + kv.value()
                            + ", got " + got + ")");

            // 2) serialize back to the same snake_case key
            Map<String, Object> out = parsed.toMap();
            check(out.containsKey(kv.key()),
                    "toMap writes " + kv.key());
        }
    }

    // =====================================================================
    //  8. The implemented set must be honest
    // =====================================================================

    private void implementedSetIsHonest() {
        // rsLoRA genuinely reaches the PEFT layer: Tuner.buildLoraConfig
        // passes it into LoraConfig, and LoraLinear consumes it.
        check(CapabilityRequirements.implemented()
                        .contains(FactoryCapability.RSLORA_ADAPTER),
                "rsLoRA is listed as implemented");

        // LF-2: the stage trainers are now really wired.
        check(CapabilityRequirements.implemented()
                        .contains(FactoryCapability.KTO_TRAINER),
                "the KTO trainer is listed as implemented");
        check(CapabilityRequirements.implemented()
                        .contains(FactoryCapability.RM_TRAINER),
                "the RM trainer is listed as implemented");
        check(CapabilityRequirements.implemented()
                        .contains(FactoryCapability.PPO_TRAINER),
                "the PPO trainer is listed as implemented");
        check(CapabilityRequirements.implemented()
                        .contains(FactoryCapability.GRPO_TRAINER),
                "the GRPO trainer is listed as implemented");
        check(CapabilityRequirements.implemented()
                        .contains(FactoryCapability.REFERENCE_MODEL),
                "the reference model is listed as implemented");

        // ★ LF-1/LF-3: the capabilities that were dead before are now really
        //   wired. They must appear in the implemented set.
        FactoryCapability[] newlyWired = {
                FactoryCapability.OFT_ADAPTER,
                FactoryCapability.IA3_ADAPTER,
                FactoryCapability.PROMPT_PREFIX_ADAPTER,
                FactoryCapability.DORA_ADAPTER,
                FactoryCapability.PISSA_INIT,
                FactoryCapability.LOFTQ_INIT,
                FactoryCapability.EAFT_LOSS,
                FactoryCapability.ASFT_LOSS,
                FactoryCapability.MPO_LOSS,
                FactoryCapability.SIMPO_LOSS,
                FactoryCapability.KTO_PAIR_LOSS,
                FactoryCapability.LD_DPO,
        };
        for (FactoryCapability c : newlyWired) {
            check(CapabilityRequirements.implemented().contains(c),
                    c.name() + " IS listed as implemented");
        }

        // Everything the port does NOT actually wire must be absent.
        FactoryCapability[] notWired = {
                FactoryCapability.GA_LORE,
                FactoryCapability.APOLLO,
                FactoryCapability.MUON,
                FactoryCapability.ADAM_MINI,
                FactoryCapability.LLAMA_PRO,
                FactoryCapability.MIXTURE_OF_DEPTHS,
                FactoryCapability.LORAPLUS,
                FactoryCapability.DEEPSPEED,
                FactoryCapability.FSDP,
                FactoryCapability.PURE_BF16,
        };
        for (FactoryCapability c : notWired) {
            check(!CapabilityRequirements.implemented().contains(c),
                    c.name() + " is NOT listed as implemented");
        }
    }

    // =====================================================================
    //  9. All mismatches must be reported together
    // =====================================================================

    private void allMismatchesReportedTogether() {
        FactoryArgs args = FactoryArgs.builder()
                .model(ModelArgs.builder().modelNameOrPath("dummy-model").build())
                .finetuning(FinetuningArgs.builder()
                        .useGalore(true)
                        .useMuon(true)
                        .useApollo(true)
                        .build())
                .build();
        try {
            args.validate();
            fail("multiple mismatches are reported together", "no exception");
        } catch (RuntimeException e) {
            String msg = e.getMessage();
            check(msg != null && msg.contains("use_galore")
                            && msg.contains("use_muon")
                            && msg.contains("use_apollo"),
                    "the aggregated message lists every mismatch");
            check(msg != null && msg.contains("3 capabilities"),
                    "the aggregated message states the count");
        }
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
            failureMessages.add(label);
            System.out.println("  " + label + "  *** FAIL ***");
        }
    }

    private void pass(String label) {
        check(true, label);
    }

    private void fail(String label, String detail) {
        checks++;
        failures++;
        failureMessages.add(label + " — " + detail);
        System.out.println("  " + label + "  *** FAIL ***");
        if (detail != null) {
            System.out.println("      " + detail);
        }
    }
}
