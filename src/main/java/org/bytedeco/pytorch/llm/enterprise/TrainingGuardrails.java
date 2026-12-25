/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.enterprise;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * <b>TrainingGuardrails</b>: the facade that couples the
 * <b>before</b> the run ({@link PreflightReport}) with the
 * <b>during</b> the run ({@link TrainingHealthMonitor}).
 *
 * <p>The two are deliberately separate classes but they must be used
 * <b>together</b>: the preflight catches the configuration errors that would
 * waste a run, and the health monitor catches the <b>silent</b> failures that
 * only appear once the policy starts moving.</p>
 *
 * <h2>The policy</h2>
 *
 * <ul>
 *   <li>A <b>preflight error</b> blocks the run (unless explicitly
 *       overridden).</li>
 *   <li>A <b>health status of UNHEALTHY</b> stops the run: an entropy
 *       collapse or a diverging loss makes the remaining steps a waste of
 *       compute, and — worse — a diverging run can destroy a checkpoint.</li>
 *   <li>A <b>health status of DEGRADED</b> does <b>not</b> stop the run; it
 *       raises a flag and records the recommendation so that the operator
 *       (or the callback) can act.</li>
 * </ul>
 *
 * <p>This class holds no tensors and performs no arithmetic on the model
 * output; it is pure bookkeeping so that it can be used from any trainer
 * without violating the project's "no math in Java" iron law.</p>
 */
public final class TrainingGuardrails {

    private final PreflightReport preflight = new PreflightReport();
    private final TrainingHealthMonitor health;
    private boolean halted = false;
    private String haltReason = null;
    private int haltStep = -1;
    private final Map<String, Object> counters = new LinkedHashMap<>();

    public TrainingGuardrails() {
        this(new TrainingHealthMonitor());
    }

    public TrainingGuardrails(TrainingHealthMonitor health) {
        this.health = health != null ? health : new TrainingHealthMonitor();
    }

    /**
     * Builds the guard rails from a monitor configuration.
     */
    public TrainingGuardrails(TrainingHealthMonitor.Config config) {
        this(new TrainingHealthMonitor(config));
    }

    /** The preflight report (the gate). */
    public PreflightReport preflight() { return preflight; }

    /** The health monitor (the runtime watchdog). */
    public TrainingHealthMonitor health() { return health; }

    /**
     * Runs the preflight gate.
     *
     * @throws IllegalStateException when the report contains errors
     */
    public PreflightReport gate() {
        preflight.assertCanStart();
        return preflight;
    }

    /**
     * Runs the preflight gate, printing the report to the console.
     */
    public PreflightReport gateAndPrint() {
        System.out.println(preflight.report());
        return gate();
    }

    /**
     * Observes one training step.
     *
     * @param step the global step
     * @param loss the training loss
     * @param reward the mean training reward (NaN when not measured)
     * @param entropy the policy entropy (NaN when not measured)
     * @param responseLength the mean response length (NaN when not measured)
     * @param heldOutReward the held-out reward (NaN when not measured)
     * @param kl the KL from the reference policy (NaN when not measured)
     * @return the health snapshot
     */
    public TrainingHealthMonitor.Snapshot observe(int step, double loss, double reward,
                                                 double entropy, double responseLength,
                                                 double heldOutReward, double kl) {
        TrainingHealthMonitor.Snapshot s =
                health.record(step, loss, reward, entropy, responseLength, heldOutReward, kl);
        counters.merge("steps", 1, (a, b) -> (Integer) a + (Integer) b);
        if (s.diagnosis() != TrainingHealthMonitor.Diagnosis.NONE) {
            counters.merge("diagnoses", 1, (a, b) -> (Integer) a + (Integer) b);
        }
        if (s.status() == TrainingHealthMonitor.Status.UNHEALTHY && !halted) {
            halted = true;
            haltReason = s.recommendation();
            haltStep = step;
        }
        return s;
    }

    /**
     * Observes one training step with only the loss (the supervised case).
     */
    public TrainingHealthMonitor.Snapshot observe(int step, double loss) {
        return observe(step, loss, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN);
    }

    /**
     * Observes one training step with the reward, the entropy and the
     * response length.
     */
    public TrainingHealthMonitor.Snapshot observe(int step, double loss, double reward,
                                                 double entropy, double responseLength) {
        return observe(step, loss, reward, entropy, responseLength, Double.NaN, Double.NaN);
    }

    /**
     * Whether the run must stop.
     */
    public boolean halted() { return halted; }

    /**
     * Why the run must stop (null when it must not).
     */
    public String haltReason() { return haltReason; }

    /**
     * The step at which the run was halted (-1 when it was not).
     */
    public int haltStep() { return haltStep; }

    /**
     * Resets the halt latch, so that the run can continue.
     */
    public void resume() {
        halted = false;
        haltReason = null;
        haltStep = -1;
    }

    /**
     * The counters, for the final report.
     */
    public Map<String, Object> summary() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.putAll(counters);
        m.put("halted", halted);
        m.put("halt_step", haltStep);
        m.put("health", health.summary());
        return m;
    }

    /**
     * The combined human-readable report.
     */
    public String report() {
        StringBuilder sb = new StringBuilder();
        sb.append(preflight.report());
        sb.append('\n');
        sb.append(health.report());
        if (halted) {
            sb.append("  ⛔ the run was halted at step ").append(haltStep)
              .append(": ").append(haltReason).append("\n");
        }
        return sb.toString();
    }
}
