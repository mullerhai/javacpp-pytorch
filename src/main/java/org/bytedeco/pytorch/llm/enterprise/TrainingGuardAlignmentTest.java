/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.pytorch.llm.peft.PeftWarning;

/**
 * Alignment tests for the M8 guard rails: the preflight report and the
 * training health monitor.
 */
public final class TrainingGuardAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        testPreflightEmpty();
        testPreflightErrorsBlock();
        testPreflightAllowErrors();
        testPreflightAdapterAlias();
        testPreflightStabilityBound();
        testPreflightDataPacking();
        testPreflightReward();
        testPreflightDevice();
        testPreflightAlgorithm();
        testPreflightPeftWarning();
        testHealthHealthy();
        testHealthEntropyCollapse();
        testHealthLengthExploitation();
        testHealthRewardHacking();
        testHealthLossDivergence();
        testHealthRewardFlat();
        testHealthSummary();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "TRAINING GUARDS = OK" : "TRAINING GUARDS = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================
    // PreflightReport
    // =====================================================================

    private static void testPreflightEmpty() {
        PreflightReport p = new PreflightReport();
        check("preflight: no findings", 0, p.findings().size());
        check("preflight: can start", true, p.canStart());
        check("preflight: the report mentions the verdict", true,
                p.report().contains("may start"));
    }

    private static void testPreflightErrorsBlock() {
        PreflightReport p = new PreflightReport();
        p.error(PreflightReport.Category.DEVICE, "X", "boom", "fix it");
        check("preflight: one error", 1, p.errorCount());
        check("preflight: the error blocks the run", false, p.canStart());
        boolean threw = false;
        try {
            p.assertCanStart();
        } catch (IllegalStateException e) {
            threw = true;
        }
        check("preflight: assertCanStart throws", true, threw);
    }

    private static void testPreflightAllowErrors() {
        PreflightReport p = new PreflightReport();
        p.error(PreflightReport.Category.DEVICE, "X", "boom", "fix it");
        p.allowErrors();
        check("preflight: the override unblocks the run", true, p.canStart());
    }

    private static void testPreflightAdapterAlias() {
        PreflightReport p = new PreflightReport();
        p.checkAdapter("QLORA", false, 1e-4, 5e-4);
        check("preflight: the alias warns", 1, p.warningCount());
        check("preflight: the alias code", "PEFT_ALIAS",
                p.findings().get(0).code());

        // A distinct-math adapter with a safe learning rate → no warning.
        PreflightReport p2 = new PreflightReport();
        p2.checkAdapter("LORA", true, 1e-4, 5e-4);
        check("preflight: a clean adapter warns not", 0, p2.warningCount());
    }

    private static void testPreflightStabilityBound() {
        PreflightReport p = new PreflightReport();
        p.checkAdapter("LORA", true, 1e-3, 5e-4);
        check("preflight: the learning rate above the bound warns", 1, p.warningCount());
        check("preflight: the learning rate code", "LR_ABOVE_BOUND",
                p.findings().get(0).code());
        check("preflight: the finding has a remediation", true,
                p.findings().get(0).remediation() != null);
        check("preflight: the finding has the details", true,
                !p.findings().get(0).details().isEmpty());
    }

    private static void testPreflightDataPacking() {
        PreflightReport p = new PreflightReport();
        p.checkData(1, 5, 5);
        check("preflight: the packing warns twice", 2, p.warningCount());
        boolean hasNoIsolation = false, hasNoPos = false;
        for (PreflightReport.Finding f : p.findings()) {
            if ("PACKING_NO_ISOLATION".equals(f.code())) hasNoIsolation = true;
            if ("PACKING_NO_POSITION_IDS".equals(f.code())) hasNoPos = true;
        }
        check("preflight: the isolation warning", true, hasNoIsolation);
        check("preflight: the position-id warning", true, hasNoPos);

        // No packing → no warning.
        PreflightReport p2 = new PreflightReport();
        p2.checkData(0, 0, 0);
        check("preflight: no packing warns not", 0, p2.warningCount());
    }

    private static void testPreflightReward() {
        PreflightReport p = new PreflightReport();
        p.checkReward(false, true, 1, false);
        check("preflight: the learned-only reward warns", 1, p.warningCount());
        check("preflight: the learned-only code", "LEARNED_REWARD_ONLY",
                p.findings().get(0).code());

        PreflightReport p2 = new PreflightReport();
        p2.checkReward(true, true, 3, false);
        check("preflight: the missing PROF warns", 1, p2.warningCount());
        check("preflight: the PROF code", "NO_PROF", p2.findings().get(0).code());

        PreflightReport p3 = new PreflightReport();
        p3.checkReward(true, true, 3, true);
        check("preflight: a good reward setup warns not", 0, p3.warningCount());
    }

    private static void testPreflightDevice() {
        PreflightReport p = new PreflightReport();
        p.checkDevice("mps", false, false);
        check("preflight: the device mismatch errors", 1, p.errorCount());
        check("preflight: the device mismatch blocks", false, p.canStart());

        PreflightReport p2 = new PreflightReport();
        p2.checkDevice("mps", true, true);
        check("preflight: fp16 on MPS errors", 1, p2.errorCount());
        check("preflight: the fp16 code", "FP16_ON_MPS",
                p2.findings().get(0).code());

        PreflightReport p3 = new PreflightReport();
        p3.checkDevice("mps", true, false);
        check("preflight: a good device setup is clean", 0, p3.errorCount());
        check("preflight: a good device setup can start", true, p3.canStart());
    }

    private static void testPreflightAlgorithm() {
        PreflightReport p = new PreflightReport();
        p.checkAlgorithm("grpo", true, false, 8);
        check("preflight: the dynamic sampling mismatch warns", 1, p.warningCount());

        PreflightReport p2 = new PreflightReport();
        p2.checkAlgorithm("grpo", false, false, 1);
        check("preflight: the degenerate group size errors", 1, p2.errorCount());
        check("preflight: the group size code", "GROUP_SIZE_TOO_SMALL",
                p2.findings().get(0).code());

        PreflightReport p3 = new PreflightReport();
        p3.checkAlgorithm("dapo", true, true, 8);
        check("preflight: a good algorithm setup is clean", 0, p3.warningCount());
        check("preflight: a good algorithm setup can start", true, p3.canStart());
    }

    private static void testPreflightPeftWarning() {
        PreflightReport p = new PreflightReport();
        p.addPeftWarning(new PeftWarning("the init variant fell back to the default"));
        check("preflight: the peft warning is recorded", 1, p.warningCount());
        check("preflight: the peft warning code", "PEFT_WARNING",
                p.findings().get(0).code());
        check("preflight: the peft warning keeps the message", true,
                p.findings().get(0).message().contains("fell back"));
    }

    // =====================================================================
    // TrainingHealthMonitor
    // =====================================================================

    private static void testHealthHealthy() {
        TrainingHealthMonitor m = new TrainingHealthMonitor();
        TrainingHealthMonitor.Snapshot s =
                m.record(1, 2.0, 0.5, 1.5, 100.0);
        check("health: a healthy step", TrainingHealthMonitor.Status.HEALTHY, s.status());
        check("health: no diagnosis", TrainingHealthMonitor.Diagnosis.NONE, s.diagnosis());
        check("health: no recommendation", null, s.recommendation());
    }

    private static void testHealthEntropyCollapse() {
        TrainingHealthMonitor m = new TrainingHealthMonitor(
                new TrainingHealthMonitor.Config().entropyFloor(0.1));
        m.record(1, 2.0, 0.5, 1.5, 100.0);
        TrainingHealthMonitor.Snapshot s =
                m.record(2, 2.0, 0.5, 0.05, 100.0);
        check("health: the entropy collapse is detected",
                TrainingHealthMonitor.Diagnosis.ENTROPY_COLLAPSE, s.diagnosis());
        check("health: the entropy collapse is unhealthy",
                TrainingHealthMonitor.Status.UNHEALTHY, s.status());
        check("health: the entropy collapse has a recommendation", true,
                s.recommendation() != null);
    }

    private static void testHealthLengthExploitation() {
        TrainingHealthMonitor m = new TrainingHealthMonitor(
                new TrainingHealthMonitor.Config().windowSize(4)
                        .lengthGrowthRatio(1.5).minRewardImprovement(-1.0));
        // A phase where the length and the reward both grow.
        for (int i = 0; i < 4; i++) {
            m.record(i, 2.0, 0.4, 1.0, 100.0);
        }
        TrainingHealthMonitor.Snapshot s = m.record(5, 2.0, 1.5, 1.0, 300.0);
        check("health: the length exploitation is detected",
                TrainingHealthMonitor.Diagnosis.LENGTH_EXPLOITATION, s.diagnosis());
        check("health: the length exploitation is degraded",
                TrainingHealthMonitor.Status.DEGRADED, s.status());

        // The length alone growing (with a flat reward) is NOT the
        // exploitation — that is a harder task, not a reward hack.
        TrainingHealthMonitor m2 = new TrainingHealthMonitor(
                new TrainingHealthMonitor.Config().windowSize(4)
                        .lengthGrowthRatio(1.5).minRewardImprovement(-1.0));
        for (int i = 0; i < 4; i++) {
            m2.record(i, 2.0, 0.4, 1.0, 100.0);
        }
        TrainingHealthMonitor.Snapshot s2 = m2.record(5, 2.0, 0.4, 1.0, 190.0);
        check("health: a length growth without a reward growth is not exploitation",
                TrainingHealthMonitor.Diagnosis.NONE, s2.diagnosis());
    }

    private static void testHealthRewardHacking() {
        TrainingHealthMonitor m = new TrainingHealthMonitor(
                new TrainingHealthMonitor.Config().rewardHackGap(0.3));
        m.record(1, 2.0, 0.2, 1.0, 100.0, 0.1, 0.0);
        TrainingHealthMonitor.Snapshot s =
                m.record(2, 2.0, 0.8, 1.0, 100.0, 0.1, 0.0);
        check("health: the reward hacking is detected",
                TrainingHealthMonitor.Diagnosis.REWARD_HACKING, s.diagnosis());
        check("health: the reward hacking is degraded",
                TrainingHealthMonitor.Status.DEGRADED, s.status());
    }

    private static void testHealthLossDivergence() {
        TrainingHealthMonitor m = new TrainingHealthMonitor(
                new TrainingHealthMonitor.Config().windowSize(4));
        for (int i = 0; i < 4; i++) {
            m.record(i, 1.0, 0.5, 1.0, 100.0);
        }
        TrainingHealthMonitor.Snapshot s = m.record(5, 5.0, 0.5, 1.0, 100.0);
        check("health: the loss divergence is detected",
                TrainingHealthMonitor.Diagnosis.LOSS_DIVERGENCE, s.diagnosis());
        check("health: the loss divergence is unhealthy",
                TrainingHealthMonitor.Status.UNHEALTHY, s.status());

        // A non-finite loss is the most severe case.
        TrainingHealthMonitor m2 = new TrainingHealthMonitor();
        TrainingHealthMonitor.Snapshot s2 = m2.record(1, Double.NaN, 0.5, 1.0, 100.0);
        check("health: a NaN loss is a divergence",
                TrainingHealthMonitor.Diagnosis.LOSS_DIVERGENCE, s2.diagnosis());
    }

    private static void testHealthRewardFlat() {
        TrainingHealthMonitor m = new TrainingHealthMonitor(
                new TrainingHealthMonitor.Config().windowSize(4)
                        .minRewardImprovement(1e-4));
        for (int i = 0; i < 8; i++) {
            m.record(i, 2.0, 0.5, 1.0, 100.0);
        }
        TrainingHealthMonitor.Snapshot s = m.record(8, 2.0, 0.5, 1.0, 100.0);
        check("health: the flat reward is detected",
                TrainingHealthMonitor.Diagnosis.REWARD_NOT_IMPROVING, s.diagnosis());
    }

    private static void testHealthSummary() {
        TrainingHealthMonitor m = new TrainingHealthMonitor();
        m.record(1, 2.0, 0.5, 1.5, 100.0);
        m.record(2, 1.5, 0.6, 1.4, 110.0);
        java.util.Map<String, Object> s = m.summary();
        check("health: the summary has the steps", 2, s.get("steps"));
        check("health: the summary has the last loss", 1.5, s.get("last_loss"));
        check("health: the summary has the initial entropy", 1.5, s.get("initial_entropy"));
        check("health: the summary has the status",
                "HEALTHY", s.get("status"));
        check("health: the report is produced", true,
                m.report().contains("TRAINING HEALTH"));
    }

    // =====================================================================
    // Helpers
    // =====================================================================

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
