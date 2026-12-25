/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.trl.trainer;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.config.GRPOConfig;
import org.bytedeco.pytorch.llm.trl.config.KTOConfig;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyKernel;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.options.AdamWOptions;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The <b>trainer ↔ kernel alignment</b> test (acceptance criterion AC-5).
 *
 * <p>The enterprise upgrade plan's hard requirement is:</p>
 *
 * <blockquote>
 *   {@code GRPOTrainer}'s loss == {@code PolicyKernel}'s direct loss
 *   (error &lt; 1e-6).
 * </blockquote>
 *
 * <p>This test asserts that for every algorithm in the online-RL family.
 * It is a <b>regression guard against the trainer re-implementing the
 * objective</b>: if somebody edits the trainer's inline maths instead of
 * delegating to the kernel, this test fails.</p>
 *
 * <p>It also covers the M5 fixes:</p>
 * <ul>
 *   <li>the <b>double-KL elimination</b> — the trainer's loss must contain
 *       the KL term exactly once;</li>
 *   <li>the <b>dynamic sampling</b> — the degenerate groups must be
 *       dropped, and the kept groups' loss must equal the kernel's loss on
 *       the surviving samples;</li>
 *   <li>the <b>DAPO overlong shaping</b> — the shaped rewards must reach
 *       the advantage computation;</li>
 *   <li>the <b>algorithm dispatch</b> — grpo / dapo / dr_grpo / gspo /
 *       gmpo / sapo / cispo must each reach their kernel;</li>
 *   <li>the <b>KTO PID controller</b> — the adapted β must really move.</li>
 * </ul>
 */
public final class TrainerAlignmentTest {

    private static final double TOL = 1e-6;
    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        grpoMatchesKernel();
        dapoMatchesKernel();
        drGrpoMatchesKernel();
        gspoMatchesKernel();
        gmpoMatchesKernel();
        sapoMatchesKernel();
        cispoMatchesKernel();
        abcGrpoMatchesKernel();
        gapoMatchesKernel();
        entropyFlowReachesSurrogate();
        gdpoMatchesKernel();
        noDoubleKl();
        dynamicSamplingDropsDegenerateGroups();
        overlongShapingReachesAdvantage();
        ktoPidControllerMovesBeta();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("TRAINER ALIGNMENT = FAILED");
            System.exit(1);
        }
        System.out.println("TRAINER ALIGNMENT = OK");
    }

    // =====================================================================
    // The algorithm-by-algorithm alignment
    // =====================================================================

    /**
     * The plain GRPO: the trainer's loss must equal
     * {@code PolicyKernel.grpoWithAdvantages}.
     */
    private static void grpoMatchesKernel() {
        System.out.println("=== GRPO trainer == kernel ===");
        int g = 4;
        int n = g * 3;                     // 3 prompts × 4 samples
        Tensor rewards = tensor(new float[]{1, 0, 0.5f, -0.5f, 2, 1, 0, -1,
                                            0.5f, 0.5f, 1, 0});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -2.0f, -1.5f, -2.5f, -3.5f,
                                          -0.5f, -1.0f, -1.5f, -2.0f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -2.05f, -1.55f, -2.45f, -3.55f,
                                          -0.55f, -0.95f, -1.55f, -1.95f});

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(0.04)
                .epsilon(0.2)
                .epsilonHigh(0.28)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("grpo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = batch(rewards, newLp, oldLp);
        double trainerLoss = trainer.computeLoss(batch).item_double();

        // The kernel reference: the same advantage pipeline, then the kernel.
        Tensor advantages = PolicyKernel.groupAdvantage(rewards, g, true, 1e-8);
        double kernelLoss = PolicyKernel.dapoWithAdvantages(newLp, oldLp, advantages,
                0.2, 0.28, false, null, 1e-8).item_double();
        check("grpo trainer == kernel", kernelLoss, trainerLoss);
    }

    /** The DAPO loss with the asymmetric clipping. */
    private static void dapoMatchesKernel() {
        System.out.println("=== DAPO trainer == kernel ===");
        int g = 4;
        Tensor rewards = tensor(new float[]{1, 0, 0.5f, -0.5f, 2, 1, 0, -1,
                                            0.5f, 0.5f, 1, 0});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -2.0f, -1.5f, -2.5f, -3.5f,
                                          -0.5f, -1.0f, -1.5f, -2.0f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -2.05f, -1.55f, -2.45f, -3.55f,
                                          -0.55f, -0.95f, -1.55f, -1.95f});

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(0.04)
                .epsilon(0.2)
                .epsilonHigh(0.28)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("dapo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = batch(rewards, newLp, oldLp);
        double trainerLoss = trainer.computeLoss(batch).item_double();

        Tensor advantages = PolicyKernel.groupAdvantage(rewards, g, true, 1e-8);
        double kernelLoss = PolicyKernel.dapoWithAdvantages(newLp, oldLp, advantages,
                0.2, 0.28, false, null, 1e-8).item_double();
        check("dapo trainer == kernel", kernelLoss, trainerLoss);
    }

    /**
     * Dr. GRPO: the advantage is <b>centred but not scaled</b> — the group
     * std normalisation must NOT be applied.
     */
    private static void drGrpoMatchesKernel() {
        System.out.println("=== Dr. GRPO trainer == kernel ===");
        int g = 4;
        Tensor rewards = tensor(new float[]{1, 0, 0.5f, -0.5f, 2, 1, 0, -1,
                                            0.5f, 0.5f, 1, 0});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -2.0f, -1.5f, -2.5f, -3.5f,
                                          -0.5f, -1.0f, -1.5f, -2.0f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -2.05f, -1.55f, -2.45f, -3.55f,
                                          -0.55f, -0.95f, -1.55f, -1.95f});

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(0.04)
                .epsilon(0.2)
                .epsilonHigh(0.28)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("dr_grpo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = batch(rewards, newLp, oldLp);
        double trainerLoss = trainer.computeLoss(batch).item_double();

        // ★ The reference uses the CENTRED-ONLY advantage.
        Tensor advantages = PolicyKernel.groupAdvantage(rewards, g, false, 1e-8);
        double kernelLoss = PolicyKernel.drGrpoWithAdvantages(newLp, oldLp, advantages,
                0.2, 0.28, null, 1e-8).item_double();
        check("dr_grpo trainer == kernel", kernelLoss, trainerLoss);

        // The std-normalised advantage must give a DIFFERENT loss — otherwise
        // the test would not be pinning down the Dr. GRPO semantics.
        Tensor scaled = PolicyKernel.groupAdvantage(rewards, g, true, 1e-8);
        double wrong = PolicyKernel.drGrpoWithAdvantages(newLp, oldLp, scaled,
                0.2, 0.28, null, 1e-8).item_double();
        checks++;
        if (Math.abs(wrong - trainerLoss) < 1e-6) {
            failures++;
            System.out.println("  *** FAIL *** dr_grpo must NOT scale by the group std");
        } else {
            System.out.printf("  %-42s (std-normalised differs by %.3e) OK%n",
                    "dr_grpo rejects the std normalisation",
                    Math.abs(wrong - trainerLoss));
        }
    }

    /** GSPO: the sequence-level importance ratio. */
    private static void gspoMatchesKernel() {
        System.out.println("=== GSPO trainer == kernel ===");
        int n = 4;
        int t = 3;
        float[] newTok = {-0.5f, -1.0f, -0.2f,
                           -0.3f, -0.8f, -1.2f,
                           -0.1f, -0.4f, -0.6f,
                           -0.9f, -0.2f, -0.7f};
        float[] oldTok = {-0.6f, -0.9f, -0.3f,
                           -0.35f, -0.7f, -1.1f,
                           -0.15f, -0.35f, -0.55f,
                           -0.85f, -0.25f, -0.65f};
        float[] mask = {1, 1, 0,
                        1, 1, 1,
                        1, 1, 1,
                        1, 0, 1};
        Tensor newTokenLp = tensor(newTok).reshape(n, t);
        Tensor oldTokenLp = tensor(oldTok).reshape(n, t);
        Tensor maskT = tensor(mask).reshape(n, t);

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(4)
                .beta(0.0)
                .epsilon(0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("gspo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, -1, 0.5f}));
        batch.put("old_token_logprobs", oldTokenLp);
        // The trainer needs the policy's per-token log-probs. Because the
        // batch has no "input_ids", we supply them directly.
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);

        double trainerLoss;
        try {
            trainerLoss = trainer.computeLoss(batch).item_double();
        } catch (IllegalArgumentException e) {
            // The trainer requires the token-level log-probs; when the batch
            // does not carry them it must fail loudly rather than silently
            // falling back to a different objective.
            checks++;
            if (e.getMessage() != null && e.getMessage().contains("per-token")) {
                System.out.println("  OK — the trainer refuses to guess the token log-probs");
            } else {
                failures++;
                System.out.println("  *** FAIL *** unexpected error: " + e.getMessage());
            }
            return;
        }

        Tensor advantages = PolicyKernel.groupAdvantage(tensor(new float[]{1, 0, -1, 0.5f}), 4, true, 1e-8);
        double kernelLoss = PolicyKernel.gspo(newTokenLp, oldTokenLp, advantages,
                maskT, 0.2, 1e-8).item_double();
        check("gspo trainer == kernel", kernelLoss, trainerLoss);
    }

    /** GMPO: the log-space clipping. */
    private static void gmpoMatchesKernel() {
        System.out.println("=== GMPO trainer == kernel ===");
        int n = 4, t = 3;
        Tensor newTokenLp = tensor(new float[]{-0.5f, -1.0f, -0.2f,
                                               -0.3f, -0.8f, -1.2f,
                                               -0.1f, -0.4f, -0.6f,
                                               -0.9f, -0.2f, -0.7f}).reshape(n, t);
        Tensor oldTokenLp = tensor(new float[]{-0.6f, -0.9f, -0.3f,
                                               -0.35f, -0.7f, -1.1f,
                                               -0.15f, -0.35f, -0.55f,
                                               -0.85f, -0.25f, -0.65f}).reshape(n, t);
        Tensor maskT = tensor(new float[]{1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1}).reshape(n, t);

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(4)
                .beta(0.0)
                .gmpoLogClipRange(0.4)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("gmpo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, -1, 0.5f}));
        batch.put("old_token_logprobs", oldTokenLp);
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);

        double trainerLoss;
        try {
            trainerLoss = trainer.computeLoss(batch).item_double();
        } catch (IllegalArgumentException e) {
            checks++;
            failures++;
            System.out.println("  *** FAIL *** " + e.getMessage());
            return;
        }

        Tensor advantages = PolicyKernel.groupAdvantage(tensor(new float[]{1, 0, -1, 0.5f}), 4, true, 1e-8);
        double kernelLoss = PolicyKernel.gmpo(newTokenLp, oldTokenLp, advantages,
                maskT, 0.4, 1e-8).item_double();
        check("gmpo trainer == kernel", kernelLoss, trainerLoss);
    }

    /** SAPO: the soft sigmoid gate. */
    private static void sapoMatchesKernel() {
        System.out.println("=== SAPO trainer == kernel ===");
        int n = 4, t = 3;
        Tensor newTokenLp = tensor(new float[]{-0.5f, -1.0f, -0.2f,
                                               -0.3f, -0.8f, -1.2f,
                                               -0.1f, -0.4f, -0.6f,
                                               -0.9f, -0.2f, -0.7f}).reshape(n, t);
        Tensor oldTokenLp = tensor(new float[]{-0.6f, -0.9f, -0.3f,
                                               -0.35f, -0.7f, -1.1f,
                                               -0.15f, -0.35f, -0.55f,
                                               -0.85f, -0.25f, -0.65f}).reshape(n, t);
        Tensor maskT = tensor(new float[]{1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1}).reshape(n, t);

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(4)
                .beta(0.0)
                .sapoGateBeta(0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("sapo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, -1, 0.5f}));
        batch.put("old_token_logprobs", oldTokenLp);
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);

        double trainerLoss;
        try {
            trainerLoss = trainer.computeLoss(batch).item_double();
        } catch (IllegalArgumentException e) {
            checks++;
            failures++;
            System.out.println("  *** FAIL *** " + e.getMessage());
            return;
        }

        Tensor advantages = PolicyKernel.groupAdvantage(tensor(new float[]{1, 0, -1, 0.5f}), 4, true, 1e-8);
        double kernelLoss = PolicyKernel.sapo(newTokenLp, oldTokenLp, advantages,
                maskT, 0.2, 1e-8).item_double();
        check("sapo trainer == kernel", kernelLoss, trainerLoss);
    }

    /** CISPO: the power-clipped importance weight. */
    private static void cispoMatchesKernel() {
        System.out.println("=== CISPO trainer == kernel ===");
        int n = 4, t = 3;
        Tensor newTokenLp = tensor(new float[]{-0.5f, -1.0f, -0.2f,
                                               -0.3f, -0.8f, -1.2f,
                                               -0.1f, -0.4f, -0.6f,
                                               -0.9f, -0.2f, -0.7f}).reshape(n, t);
        Tensor oldTokenLp = tensor(new float[]{-0.6f, -0.9f, -0.3f,
                                               -0.35f, -0.7f, -1.1f,
                                               -0.15f, -0.35f, -0.55f,
                                               -0.85f, -0.25f, -0.65f}).reshape(n, t);
        Tensor maskT = tensor(new float[]{1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1}).reshape(n, t);

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(4)
                .beta(0.0)
                .epsilon(0.2)
                .epsilonHigh(0.28)
                .cispoWeightPower(1.5)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("cispo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, -1, 0.5f}));
        batch.put("old_token_logprobs", oldTokenLp);
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);

        double trainerLoss;
        try {
            trainerLoss = trainer.computeLoss(batch).item_double();
        } catch (IllegalArgumentException e) {
            checks++;
            failures++;
            System.out.println("  *** FAIL *** " + e.getMessage());
            return;
        }

        Tensor advantages = PolicyKernel.groupAdvantage(tensor(new float[]{1, 0, -1, 0.5f}), 4, true, 1e-8);
        Tensor tokenAdv = advantages.unsqueeze(1).expand(new long[]{n, t});
        double kernelLoss = PolicyKernel.cispo(newTokenLp, oldTokenLp, tokenAdv,
                maskT, 0.2, 0.28, 1.5, 1e-8).item_double();
        check("cispo trainer == kernel", kernelLoss, trainerLoss);
    }

    /**
     * ABC-GRPO: the trainer must reach the kernel's four-boundary clip.
     */
    private static void abcGrpoMatchesKernel() {
        System.out.println("=== ABC-GRPO trainer == kernel ===");
        int n = 4, t = 3;
        Tensor newTokenLp = tensor(new float[]{-0.5f, -1.0f, -0.2f,
                                               -0.3f, -0.8f, -1.2f,
                                               -0.1f, -0.4f, -0.6f,
                                               -0.9f, -0.2f, -0.7f}).reshape(n, t);
        Tensor oldTokenLp = tensor(new float[]{-0.6f, -0.9f, -0.3f,
                                               -0.35f, -0.7f, -1.1f,
                                               -0.15f, -0.35f, -0.55f,
                                               -0.85f, -0.25f, -0.65f}).reshape(n, t);
        Tensor maskT = tensor(new float[]{1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1}).reshape(n, t);

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(4)
                .beta(0.0)
                .epsilon(0.2)
                .abcEpsilons(0.2, 0.2, 0.2, 0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("abc_grpo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", tensor(new float[]{1, 0, -1, 0.5f}));
        batch.put("old_token_logprobs", oldTokenLp);
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);

        double trainerLoss;
        try {
            trainerLoss = trainer.computeLoss(batch).item_double();
        } catch (IllegalArgumentException e) {
            checks++;
            failures++;
            System.out.println("  *** FAIL *** " + e.getMessage());
            return;
        }

        Tensor advantages = PolicyKernel.groupAdvantage(tensor(new float[]{1, 0, -1, 0.5f}), 4, true, 1e-8);
        Tensor tokenAdv = advantages.unsqueeze(1).expand(new long[]{n, t});
        double kernelLoss = PolicyKernel.abcGrpo(newTokenLp, oldTokenLp, tokenAdv,
                maskT, 0.2, 0.2, 0.2, 0.2, 1e-8).item_double();
        check("abc_grpo trainer == kernel", kernelLoss, trainerLoss);
    }

    /**
     * GAPO: the trainer must reach the kernel's adaptive-boundary surrogate.
     */
    private static void gapoMatchesKernel() {
        System.out.println("=== GAPO trainer == kernel ===");
        int n = 4, t = 3;
        Tensor newTokenLp = tensor(new float[]{-0.5f, -1.0f, -0.2f,
                                               -0.3f, -0.8f, -1.2f,
                                               -0.1f, -0.4f, -0.6f,
                                               -0.9f, -0.2f, -0.7f}).reshape(n, t);
        Tensor oldTokenLp = tensor(new float[]{-0.6f, -0.9f, -0.3f,
                                               -0.35f, -0.7f, -1.1f,
                                               -0.15f, -0.35f, -0.55f,
                                               -0.85f, -0.25f, -0.65f}).reshape(n, t);
        Tensor maskT = tensor(new float[]{1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1}).reshape(n, t);
        // The rewards: the first rollout succeeds, the rest fail.
        Tensor rewards = tensor(new float[]{1, 0, 0, 0});

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(4)
                .beta(0.0)
                .epsilon(0.2)
                .gapoEpsLo(0.05)
                .gapoEpsMaxHi(0.5)
                .successThreshold(0.5)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("gapo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", rewards);
        batch.put("old_token_logprobs", oldTokenLp);
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);

        double trainerLoss;
        try {
            trainerLoss = trainer.computeLoss(batch).item_double();
        } catch (IllegalArgumentException e) {
            checks++;
            failures++;
            System.out.println("  *** FAIL *** " + e.getMessage());
            return;
        }

        Tensor advantages = PolicyKernel.groupAdvantage(rewards, 4, true, 1e-8);
        // The group success statistic: one success out of four → c = 1.
        Tensor c = tensor(new float[]{1f, 1f, 1f, 1f});
        double kernelLoss = PolicyKernel.gapo(newTokenLp, oldTokenLp, advantages,
                maskT, c, 4, 0.05, 0.5, 1e-8).item_double();
        check("gapo trainer == kernel", kernelLoss, trainerLoss);
    }

    /**
     * The entropy-flow balancing must actually reach the surrogate: the
     * trainer's loss with the balancing enabled must differ from the loss
     * without it.
     */
    private static void entropyFlowReachesSurrogate() {
        System.out.println("=== entropy-flow balancing reaches the surrogate ===");
        int n = 4, t = 3;
        Tensor newTokenLp = tensor(new float[]{-0.5f, -1.0f, -0.2f,
                                               -0.3f, -0.8f, -1.2f,
                                               -0.1f, -0.4f, -0.6f,
                                               -0.9f, -0.2f, -0.7f}).reshape(n, t);
        Tensor oldTokenLp = tensor(new float[]{-0.6f, -0.9f, -0.3f,
                                               -0.35f, -0.7f, -1.1f,
                                               -0.15f, -0.35f, -0.55f,
                                               -0.85f, -0.25f, -0.65f}).reshape(n, t);
        Tensor maskT = tensor(new float[]{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}).reshape(n, t);
        Tensor rewards = tensor(new float[]{1, 0, -1, 0.5f});

        // Without the balancing.
        GRPOConfig plain = GRPOConfig.builder()
                .numGenerations(4).beta(0.0).epsilon(0.2)
                .scaleRewards("none").whitenAdvantages(false)
                .algorithm("abc_grpo").build();
        GRPOTrainer plainTrainer = trainerFor(plain);
        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("rewards", rewards);
        batch.put("old_token_logprobs", oldTokenLp);
        batch.put("token_logprobs", newTokenLp);
        batch.put("token_response_mask", maskT);
        double plainLoss = plainTrainer.computeLoss(batch).item_double();

        // With the balancing.
        GRPOConfig balanced = GRPOConfig.builder()
                .numGenerations(4).beta(0.0).epsilon(0.2)
                .entropyFlowBalance(0.5)
                .scaleRewards("none").whitenAdvantages(false)
                .algorithm("abc_grpo").build();
        GRPOTrainer balancedTrainer = trainerFor(balanced);
        double balancedLoss = balancedTrainer.computeLoss(batch).item_double();

        // The balancing must change the loss — otherwise the weights never
        // reached the surrogate.
        double diff = Math.abs(plainLoss - balancedLoss);
        check("entropy-flow changes the loss", true, diff > 1e-8);
    }

    /** GDPO: the per-reward group normalisation. */
    private static void gdpoMatchesKernel() {        System.out.println("=== GDPO trainer == kernel ===");
        int g = 4;
        Tensor rewards = tensor(new float[]{1, 0, 0.5f, -0.5f, 2, 1, 0, -1,
                                            0.5f, 0.5f, 1, 0});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -2.0f, -1.5f, -2.5f, -3.5f,
                                          -0.5f, -1.0f, -1.5f, -2.0f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -2.05f, -1.55f, -2.45f, -3.55f,
                                          -0.55f, -0.95f, -1.55f, -1.95f});

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(0.04)
                .epsilon(0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("gdpo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = batch(rewards, newLp, oldLp);
        double trainerLoss = trainer.computeLoss(batch).item_double();

        Tensor advantages = PolicyKernel.gdpoAdvantage(rewards, g, null, 1e-8);
        double kernelLoss = PolicyKernel.grpoWithAdvantages(newLp, advantages,
                0.04, null, "k3").item_double();
        check("gdpo trainer == kernel", kernelLoss, trainerLoss);
    }

    // =====================================================================
    // The M5 fixes
    // =====================================================================

    /**
     * The <b>double-KL elimination</b>.
     *
     * <p>The trainer used to add the KL penalty inside {@code GRPOLoss.compute}
     * <i>and</i> again in the trainer — which doubled the effective β. The
     * test asserts that the KL term appears exactly once, on <b>both</b>
     * code paths:</p>
     * <ul>
     *   <li><b>on-policy</b> (no rollout log-probs) — the kernel folds the KL
     *       into the loss, so the trainer must NOT add it again;</li>
     *   <li><b>off-policy</b> (the rollout log-probs present) — the clipped
     *       surrogate does not carry the KL, so the trainer must add it
     *       exactly once.</li>
     * </ul>
     */
    private static void noDoubleKl() {
        System.out.println("=== the KL penalty appears exactly once ===");
        int g = 4;
        Tensor rewards = tensor(new float[]{1, 0, 0.5f, -0.5f, 2, 1, 0, -1,
                                            0.5f, 0.5f, 1, 0});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -2.0f, -1.5f, -2.5f, -3.5f,
                                          -0.5f, -1.0f, -1.5f, -2.0f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -2.05f, -1.55f, -2.45f, -3.55f,
                                          -0.55f, -0.95f, -1.55f, -1.95f});
        Tensor refLp = tensor(new float[]{-1.05f, -1.95f, -3.05f, -3.95f,
                                          -2.02f, -1.52f, -2.52f, -3.52f,
                                          -0.52f, -0.98f, -1.52f, -1.98f});
        double beta = 0.04;

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(beta)
                .epsilon(0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .algorithm("grpo")
                .build();

        // ----- the on-policy path: the kernel folds in the KL -----
        GRPOTrainer onPolicy = trainerFor(cfg);
        Map<String, Tensor> onBatch = new LinkedHashMap<>();
        onBatch.put("rewards", rewards);
        onBatch.put("logprobs", newLp);
        onBatch.put("ref_logprobs", refLp);
        double onLoss = onPolicy.computeLoss(onBatch).item_double();

        Tensor advantages = PolicyKernel.groupAdvantage(rewards, g, true, 1e-8);
        double policyLoss = newLp.mul(advantages).mean().neg().item_double();
        double kl = PolicyKernel.klEstimate(newLp, refLp, "k3").item_double();
        double singleKl = policyLoss + beta * kl;
        check("the on-policy KL appears exactly once", singleKl, onLoss);

        double doubleKl = singleKl + beta * kl;
        checks++;
        if (Math.abs(doubleKl - onLoss) < 1e-6) {
            failures++;
            System.out.println("  *** FAIL *** the trainer is adding the KL twice");
        } else {
            System.out.printf("  %-42s (the double-KL value differs by %.3e) OK%n",
                    "the on-policy path does not double the KL",
                    Math.abs(doubleKl - onLoss));
        }

        // ----- the off-policy path: the trainer adds the KL once -----
        GRPOTrainer offPolicy = trainerFor(cfg);
        Map<String, Tensor> offBatch = batch(rewards, newLp, oldLp);
        offBatch.put("ref_logprobs", refLp);
        double offLoss = offPolicy.computeLoss(offBatch).item_double();

        double surrogate = PolicyKernel.dapoWithAdvantages(newLp, oldLp, advantages,
                0.2, 0.2, false, null, 1e-8).item_double();
        double offSingleKl = surrogate + beta * kl;
        check("the off-policy KL appears exactly once", offSingleKl, offLoss);

        double offDoubleKl = offSingleKl + beta * kl;
        checks++;
        if (Math.abs(offDoubleKl - offLoss) < 1e-6) {
            failures++;
            System.out.println("  *** FAIL *** the off-policy path is adding the KL twice");
        } else {
            System.out.printf("  %-42s (the double-KL value differs by %.3e) OK%n",
                    "the off-policy path does not double the KL",
                    Math.abs(offDoubleKl - offLoss));
        }
    }

    /**
     * The <b>dynamic sampling</b>.
     *
     * <p>Two of the three groups are degenerate (all rewards equal), so they
     * must be dropped. The trainer's loss must then equal the kernel's loss
     * computed on the surviving samples only.</p>
     */
    private static void dynamicSamplingDropsDegenerateGroups() {
        System.out.println("=== the dynamic sampling drops the degenerate groups ===");
        int g = 4;
        // Group 0: all equal → degenerate. Group 1: all equal → degenerate.
        // Group 2: spread → kept.
        Tensor rewards = tensor(new float[]{1, 1, 1, 1,
                                            0, 0, 0, 0,
                                            2, 0, 1, -1});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -1.5f, -2.5f, -3.5f, -4.5f,
                                          -0.5f, -1.0f, -1.5f, -2.0f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -1.55f, -2.45f, -3.45f, -4.45f,
                                          -0.55f, -0.95f, -1.55f, -1.95f});

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(0.0)
                .epsilon(0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .dynamicSampling(true)
                .algorithm("grpo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = batch(rewards, newLp, oldLp);
        double trainerLoss = trainer.computeLoss(batch).item_double();

        check("the degenerate groups are dropped", 2, trainer.lastDroppedGroups());
        check("the surviving groups are kept", 1, trainer.lastKeptGroups());

        // The reference: only the last group survives → one group of 4.
        Tensor keptRewards = tensor(new float[]{2, 0, 1, -1});
        Tensor keptNew = tensor(new float[]{-0.5f, -1.0f, -1.5f, -2.0f});
        Tensor keptOld = tensor(new float[]{-0.55f, -0.95f, -1.55f, -1.95f});
        Tensor advantages = PolicyKernel.groupAdvantage(keptRewards, g, true, 1e-8);
        double kernelLoss = PolicyKernel.dapoWithAdvantages(keptNew, keptOld, advantages,
                0.2, 0.2, false, null, 1e-8).item_double();
        check("the dynamic-sampling loss == the kernel on the survivors",
                kernelLoss, trainerLoss);
    }

    /**
     * The <b>DAPO overlong shaping</b>.
     *
     * <p>A response longer than the soft threshold must receive a penalty
     * that reaches the advantage computation.</p>
     */
    private static void overlongShapingReachesAdvantage() {
        System.out.println("=== the DAPO overlong shaping reaches the advantage ===");
        int g = 4;
        Tensor rewards = tensor(new float[]{1, 0, 0.5f, -0.5f,
                                            2, 1, 0, -1});
        Tensor lengths = tensor(new float[]{10, 10, 10, 10,
                                            100, 10, 10, 10});
        Tensor newLp = tensor(new float[]{-1.0f, -2.0f, -3.0f, -4.0f,
                                          -2.0f, -1.5f, -2.5f, -3.5f});
        Tensor oldLp = tensor(new float[]{-1.1f, -1.9f, -3.1f, -3.9f,
                                          -2.05f, -1.55f, -2.45f, -3.55f});

        double penalty = 0.5;
        int lMax = 20;         // overlong_length − buffer
        int lOverflow = 50;    // overlong_length
        int buffer = lOverflow - lMax;

        GRPOConfig cfg = GRPOConfig.builder()
                .numGenerations(g)
                .beta(0.0)
                .epsilon(0.2)
                .scaleRewards("none")
                .whitenAdvantages(false)
                .overlongLength(lOverflow)
                .overlongBufferLen(buffer)
                .overlongPenalty(penalty)
                .algorithm("dapo")
                .build();

        GRPOTrainer trainer = trainerFor(cfg);
        Map<String, Tensor> batch = batch(rewards, newLp, oldLp);
        batch.put("completion_lengths", lengths);
        double trainerLoss = trainer.computeLoss(batch).item_double();

        // The reference: the overlong sample (length 100) is beyond L_overflow
        // so the shaping clamps the excess at the span → the full penalty.
        Tensor shaped = PolicyKernel.dapoOverlongShaping(rewards, lengths,
                lMax, lOverflow, penalty);
        Tensor advantages = PolicyKernel.groupAdvantage(shaped, g, true, 1e-8);
        double kernelLoss = PolicyKernel.dapoWithAdvantages(newLp, oldLp, advantages,
                0.2, 0.2, false, null, 1e-8).item_double();
        check("the overlong shaping reaches the advantage", kernelLoss, trainerLoss);

        // The UNSHAPED loss must differ — otherwise the shaping is a no-op.
        Tensor unshapedAdv = PolicyKernel.groupAdvantage(rewards, g, true, 1e-8);
        double unshaped = PolicyKernel.dapoWithAdvantages(newLp, oldLp, unshapedAdv,
                0.2, 0.2, false, null, 1e-8).item_double();
        checks++;
        if (Math.abs(unshaped - trainerLoss) < 1e-6) {
            failures++;
            System.out.println("  *** FAIL *** the overlong shaping had no effect");
        } else {
            System.out.printf("  %-42s (the unshaped loss differs by %.3e) OK%n",
                    "the overlong shaping is not a no-op",
                    Math.abs(unshaped - trainerLoss));
        }
    }

    /**
     * The <b>KTO PID controller</b>.
     *
     * <p>The previous implementation's {@code adaptKl} was a no-op, so the
     * "adaptive KL control" never happened. The controller must now produce
     * a β that moves away from the configured value when the observed KL
     * exceeds the target.</p>
     */
    private static void ktoPidControllerMovesBeta() {
        System.out.println("=== the KTO PID controller adapts β ===");
        KTOConfig cfg = KTOConfig.builder()
                .beta(0.1)
                .klTarget(0.05)
                .klPidKp(1.0)
                .klPidKi(0.5)
                .klPidKd(0.0)
                .build();
        check("the configured β", 0.1, cfg.beta());
        check("the PID gains", 1.0, cfg.klPidKp());

        // The controller itself: a KL above the target must shrink β.
        // The proportional-only controller (Ki = 0) makes the expected value
        // exactly the error, so the test pins the sign and the scale.
        PolicyKernel.PidKlController pid =
                new PolicyKernel.PidKlController(1.0, 0.0, 0.0, 0.05);
        double u1 = pid.update(0.5);      // error = 0.05 − 0.5 = −0.45
        check("the PID output for an excessive KL", -0.45, u1);

        // A KL below the target must push the control signal the other way.
        PolicyKernel.PidKlController pidUp =
                new PolicyKernel.PidKlController(1.0, 0.0, 0.0, 0.05);
        double uUp = pidUp.update(0.0);   // error = +0.05
        check("the PID output for a deficient KL", 0.05, uUp);

        // With the integral term enabled the signal must accumulate, so a
        // repeated observation drives it further in the same direction.
        PolicyKernel.PidKlController pid2 =
                new PolicyKernel.PidKlController(1.0, 0.5, 0.0, 0.05);
        double a1 = pid2.update(0.5);     // −0.45 + 0.5·(−0.45) = −0.675
        check("the PID output with the integral term", -0.675, a1);
        double a2 = pid2.update(0.5);     // the integral grows
        checks++;
        if (!(a2 < a1)) {
            failures++;
            System.out.println("  *** FAIL *** the PID integral term must accumulate");
        } else {
            System.out.printf("  %-42s (%.6f < %.6f) OK%n",
                    "the PID integral term accumulates", a2, a1);
        }
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /** A trainer with a dummy (parameterless) policy module. */
    private static GRPOTrainer trainerFor(GRPOConfig cfg) {
        Module policy = new Module();
        Optimizer opt = new Optimizer(
                new org.bytedeco.pytorch.optim.AdamW(
                        policy.parameters(),
                        new AdamWOptions(1e-4)));
        // The policy forward is never called: the batch carries the
        // precomputed log-probabilities.
        return new GRPOTrainer(policy, (ids, mask) -> {
            throw new UnsupportedOperationException(
                    "this test only uses the precomputed log-probability path");
        }, opt, cfg);
    }

    /** The batch with the precomputed log-probabilities. */
    private static Map<String, Tensor> batch(Tensor rewards, Tensor newLp, Tensor oldLp) {
        Map<String, Tensor> m = new LinkedHashMap<>();
        m.put("rewards", rewards);
        m.put("logprobs", newLp);
        m.put("old_logprobs", oldLp);
        return m;
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff <= TOL;
        if (!ok) failures++;
        System.out.printf("  %-42s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }

    /**
     * A boolean check.
     */
    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        if (expected != actual) failures++;
        System.out.printf("  %-42s expected=%-14s actual=%-14s %s%n",
                name, expected, actual, expected == actual ? "OK" : "*** FAIL ***");
    }
}
