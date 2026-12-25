/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.pytorch.llm.trl.config.GRPOConfig;
import org.bytedeco.pytorch.llm.trl.config.TrainerConfig;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * <b>PreflightChecks</b>: the recipes that turn a trainer's configuration
 * into a {@link PreflightReport}.
 *
 * <p>The individual checks live in {@link PreflightReport}; this class
 * knows the <b>shape</b> of the project's configurations and therefore
 * knows how to wire them together. It is pure bookkeeping: no tensors, no
 * arithmetic on model outputs.</p>
 */
public final class PreflightChecks {

    /**
     * The default stability bound on the effective adapter learning rate:
     * \( \alpha \cdot \mathrm{lr} / \sqrt{r} \le 5 \times 10^{-4} \).
     */
    public static final double DEFAULT_STABILITY_BOUND = 5e-4;

    private PreflightChecks() {}

    /**
     * Checks an online-RL (GRPO-family) configuration.
     *
     * @param report the report to fill
     * @param trainerConfig the trainer configuration
     * @param grpoConfig the GRPO configuration
     * @param hasVerifier whether a deterministic verifier is configured
     * @param hasLearnedReward whether a learned reward model is configured
     * @param rewardSources the number of reward sources
     * @param profEnabled whether the process/outcome filter is enabled
     * @return the report (for chaining)
     */
    public static PreflightReport checkOnlineRL(PreflightReport report,
                                                TrainerConfig trainerConfig,
                                                GRPOConfig grpoConfig,
                                                boolean hasVerifier,
                                                boolean hasLearnedReward,
                                                int rewardSources,
                                                boolean profEnabled) {
        if (grpoConfig == null) return report;

        report.metadata("algorithm", grpoConfig.algorithm());
        report.metadata("num_generations", grpoConfig.numGenerations());
        report.metadata("beta", grpoConfig.beta());

        report.checkAlgorithm(grpoConfig.algorithm(),
                grpoConfig.dynamicSampling(),
                grpoConfig.tokenLevelLoss(),
                grpoConfig.numGenerations());

        report.checkReward(hasVerifier, hasLearnedReward, rewardSources, profEnabled);

        // The GRPO stability bound: with the group-relative advantage the
        // effective step is amplified by the group size, so the bound is
        // tightened relative to the plain SFT case.
        if (trainerConfig != null) {
            double lr = trainerConfig.learningRate();
            double bound = DEFAULT_STABILITY_BOUND;
            Map<String, Object> d = new LinkedHashMap<>();
            d.put("effective_lr", lr);
            d.put("stability_bound", bound);
            if (lr > bound) {
                report.warn(PreflightReport.Category.STABILITY, "LR_ABOVE_BOUND",
                        String.format("the learning rate %.3g exceeds the online-RL "
                                + "stability bound %.3g", lr, bound),
                        "reduce the learning rate, or lower the KL coefficient's "
                                + "effective step by increasing beta", d);
            }
        }

        // The overlong shaping: if the completion length is capped but no
        // soft penalty is configured, the policy learns to hit the cap.
        if (grpoConfig.maxCompletionLength() > 0
                && grpoConfig.overlongLength() <= 0
                && grpoConfig.overlongPenalty() <= 0.0) {
            report.info(PreflightReport.Category.ALGORITHM, "NO_OVERLONG_SHAPING",
                    "the completion length is capped at " + grpoConfig.maxCompletionLength()
                            + " but the DAPO overlong shaping is disabled — the policy "
                            + "may learn to hit the cap");
        }

        return report;
    }

    /**
     * Checks the data pipeline configuration.
     */
    public static PreflightReport checkDataPipeline(PreflightReport report,
                                                     TrainerConfig trainerConfig,
                                                     int sequencesWithoutPositionIds,
                                                     int crossDocumentContamination) {
        if (trainerConfig == null) return report;
        boolean packing = trainerConfig.packing();
        report.metadata("packing", packing);
        report.metadata("max_seq_length", trainerConfig.maxSeqLength());
        return report.checkData(packing ? 1 : 0, sequencesWithoutPositionIds,
                crossDocumentContamination);
    }

    /**
     * Checks the device and the precision.
     */
    public static PreflightReport checkDevice(PreflightReport report,
                                              TrainerConfig trainerConfig) {
        if (trainerConfig == null) return report;
        String device = trainerConfig.deviceMap();
        boolean fp16 = trainerConfig.fp16();
        boolean bf16 = trainerConfig.bf16();
        report.metadata("device", device);
        report.metadata("precision", fp16 ? "fp16" : (bf16 ? "bf16" : "fp32"));
        boolean mps = device != null && device.toLowerCase().contains("mps");
        return report.checkDevice(device == null ? "cpu" : device, true, mps && fp16);
    }
}
