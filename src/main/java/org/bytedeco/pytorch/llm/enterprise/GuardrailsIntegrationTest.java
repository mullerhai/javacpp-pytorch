/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.config.GRPOConfig;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.GRPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.TrainingHaltedException;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.options.AdamWOptions;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The <b>guard-rails integration</b> test.
 *
 * <p>It asserts that the preflight and the health monitor are not merely
 * classes that exist, but that they are actually <b>wired</b> into the
 * trainers:</p>
 *
 * <ul>
 *   <li>the GRPO trainer's preflight reflects the GRPO configuration;</li>
 *   <li>the trainer observes the batch's reward / entropy / length;</li>
 *   <li>an unhealthy run is <b>halted</b> by the trainer, not merely
 *       reported;</li>
 *   <li>a healthy run is <b>not</b> halted.</li>
 * </ul>
 */
public final class GuardrailsIntegrationTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        testGuardrailsFacade();
        testGuardrailsHaltLatch();
        testPreflightChecksOnlineRL();
        testTrainerObservesTheBatch();
        testTrainerHaltsOnEntropyCollapse();
        testTrainerDoesNotHaltWhenHealthy();
        testPreflightBlocksTheEnterpriseTrainer();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "GUARDRAILS INTEGRATION = OK"
                : "GUARDRAILS INTEGRATION = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================

    private static void testGuardrailsFacade() {
        TrainingGuardrails g = new TrainingGuardrails();
        check("facade: the preflight is empty", 0, g.preflight().findings().size());
        check("facade: the run may start", true, g.preflight().canStart());
        check("facade: not halted", false, g.halted());

        TrainingHealthMonitor.Snapshot s = g.observe(1, 2.0, 1.0, 0.5, 100.0);
        check("facade: the snapshot is healthy",
                TrainingHealthMonitor.Status.HEALTHY, s.status());
        check("facade: the steps are counted", 1, g.summary().get("steps"));
    }

    private static void testGuardrailsHaltLatch() {
        TrainingGuardrails g = new TrainingGuardrails(
                new TrainingHealthMonitor.Config().entropyFloor(0.1));
        g.observe(1, 2.0, 1.0, 0.5, 100.0);
        g.observe(2, 2.0, 1.0, 0.02, 100.0);
        check("facade: the entropy collapse halts", true, g.halted());
        check("facade: the halt step", 2, g.haltStep());
        check("facade: the halt reason", true, g.haltReason() != null);

        g.resume();
        check("facade: the resume clears the latch", false, g.halted());
        check("facade: the resume clears the step", -1, g.haltStep());
    }

    private static void testPreflightChecksOnlineRL() {
        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(8)
                .beta(0.04)
                .algorithm("grpo")
                .build();

        PreflightReport report = PreflightChecks.checkOnlineRL(
                new PreflightReport(), null, cfg, false, true, 2, false);
        check("preflight: the learned-only reward warns", true,
                hasCode(report, "LEARNED_REWARD_ONLY"));
        check("preflight: the missing PROF warns", true,
                hasCode(report, "NO_PROF"));

        PreflightReport clean = PreflightChecks.checkOnlineRL(
                new PreflightReport(), null, cfg, true, true, 2, true);
        check("preflight: a clean configuration has no warning", 0,
                clean.warningCount());
        check("preflight: the clean configuration may start", true,
                clean.canStart());

        // A degenerate group size is an error. (The GRPOConfig builder
        // itself refuses a group size below 2, so the check is exercised
        // directly on the report.)
        PreflightReport bad = new PreflightReport();
        bad.checkAlgorithm("grpo", false, false, 1);
        check("preflight: the degenerate group size errors", 1, bad.errorCount());
        check("preflight: the degenerate configuration is blocked", false,
                bad.canStart());
        check("preflight: the group size code", true,
                hasCode(bad, "GROUP_SIZE_TOO_SMALL"));
    }

    private static void testTrainerObservesTheBatch() {
        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(2).beta(0.0).algorithm("grpo")
                .scaleRewards("none").whitenAdvantages(false).build();
        GRPOTrainer trainer = trainerFor(cfg);

        TrainingGuardrails g = new TrainingGuardrails();
        trainer.guardrails(g);

        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, 0.5f, -0.5f}));
        batch.put("logprobs", logp(new float[]{-1, -2, -3, -4}));
        batch.put("old_logprobs", tensor(new float[]{-1.1f, -2.1f, -3.1f, -4.1f}));
        batch.put("entropy", tensor(new float[]{0.5f, 0.5f, 0.5f, 0.5f}));
        batch.put("completion_lengths", tensor(new float[]{10, 20, 30, 40}));

        trainer.trainingStep(batch);

        check("trainer: the reward was observed", 0.25,
                g.health().summary().get("mean_reward"));
        check("trainer: the entropy was observed", 0.5,
                g.health().summary().get("last_entropy"));
        check("trainer: the length was observed", 25.0,
                g.health().summary().get("last_length"));
    }

    private static void testTrainerHaltsOnEntropyCollapse() {
        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(2).beta(0.0).algorithm("grpo")
                .scaleRewards("none").whitenAdvantages(false).build();
        GRPOTrainer trainer = trainerFor(cfg);

        TrainingGuardrails g = new TrainingGuardrails(
                new TrainingHealthMonitor.Config().entropyFloor(0.1));
        trainer.guardrails(g);

        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, 0.5f, -0.5f}));
        batch.put("logprobs", logp(new float[]{-1, -2, -3, -4}));
        batch.put("old_logprobs", tensor(new float[]{-1.1f, -2.1f, -3.1f, -4.1f}));
        batch.put("entropy", tensor(new float[]{0.5f, 0.5f, 0.5f, 0.5f}));
        batch.put("completion_lengths", tensor(new float[]{10, 20, 30, 40}));

        // The first step is healthy.
        trainer.trainingStep(batch);
        check("trainer: the healthy step does not halt", false, g.halted());

        // The second step collapses the entropy.
        batch.put("entropy", tensor(new float[]{0.01f, 0.01f, 0.01f, 0.01f}));
        boolean threw = false;
        int step = -1;
        try {
            trainer.trainingStep(batch);
        } catch (TrainingHaltedException e) {
            threw = true;
            step = e.step();
        }
        check("trainer: the entropy collapse halts the trainer", true, threw);
        check("trainer: the halt reports the step", 2, step);
        check("trainer: the guardrail is latched", true, g.halted());
    }

    private static void testTrainerDoesNotHaltWhenHealthy() {
        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(2).beta(0.0).algorithm("grpo")
                .scaleRewards("none").whitenAdvantages(false).build();
        GRPOTrainer trainer = trainerFor(cfg);
        TrainingGuardrails g = new TrainingGuardrails();
        trainer.guardrails(g);

        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, 0.5f, -0.5f}));
        batch.put("logprobs", logp(new float[]{-1, -2, -3, -4}));
        batch.put("old_logprobs", tensor(new float[]{-1.1f, -2.1f, -3.1f, -4.1f}));
        batch.put("entropy", tensor(new float[]{0.5f, 0.5f, 0.5f, 0.5f}));
        batch.put("completion_lengths", tensor(new float[]{10, 20, 30, 40}));

        for (int i = 0; i < 5; i++) {
            trainer.trainingStep(batch);
        }
        check("trainer: the healthy run is not halted", false, g.halted());
        check("trainer: the healthy run did 5 steps", 5, g.summary().get("steps"));
    }

    private static void testPreflightBlocksTheEnterpriseTrainer() {
        org.bytedeco.pytorch.llm.trainer.EnterpriseTrainerImpl trainer =
                new org.bytedeco.pytorch.llm.trainer.EnterpriseTrainerImpl(
                        new Module(), null,
                        org.bytedeco.pytorch.llm.trainer.TrainerConfig.defaults(),
                        new java.util.ArrayList<>());

        TrainingGuardrails g = new TrainingGuardrails();
        g.preflight().error(PreflightReport.Category.DEVICE, "X", "boom", "fix");
        trainer.guardrails(g);

        trainer.initialize();
        check("enterprise trainer: the preflight blocks the initialization",
                org.bytedeco.pytorch.llm.trainer.EnterpriseTrainer.TrainingState.FAILED,
                trainer.getState());

        // Without the guardrails the trainer initializes normally.
        org.bytedeco.pytorch.llm.trainer.EnterpriseTrainerImpl t2 =
                new org.bytedeco.pytorch.llm.trainer.EnterpriseTrainerImpl(
                        new Module(), null,
                        org.bytedeco.pytorch.llm.trainer.TrainerConfig.defaults(),
                        new java.util.ArrayList<>());
        t2.initialize();
        check("enterprise trainer: an unguarded trainer initializes",
                org.bytedeco.pytorch.llm.trainer.EnterpriseTrainer.TrainingState.IDLE,
                t2.getState());
    }

    // =====================================================================

    private static boolean hasCode(PreflightReport r, String code) {
        for (PreflightReport.Finding f : r.findings()) {
            if (code.equals(f.code())) return true;
        }
        return false;
    }

    private static GRPOTrainer trainerFor(GRPOConfig cfg) {
        Module policy = new Module();
        // The policy needs at least one trainable parameter, otherwise the
        // optimiser has nothing to step and the backward pass has no leaf.
        Tensor w = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 2});
        policy.register_parameter("w", w, true);
        Optimizer opt = new Optimizer(
                new org.bytedeco.pytorch.optim.AdamW(
                        policy.parameters(), new AdamWOptions(1e-4)));
        return new GRPOTrainer(policy, (ids, mask) -> {
            throw new UnsupportedOperationException("the precomputed path is used");
        }, opt, cfg);
    }

    /**
     * A log-probability tensor that carries a gradient, so that the
     * backward pass has a leaf to accumulate into.
     */
    private static Tensor logp(float[] v) {
        Tensor t = tensor(v);
        t.set_requires_grad(true);
        return t;
    }

    private static void check(String name, Object expected, Object actual) {
        checks++;
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        if (!ok) {
            failures++;
            System.out.println("FAIL  " + name + ": expected " + expected + " but got " + actual);
        } else {
            System.out.println("ok    " + name);
        }
    }
}
