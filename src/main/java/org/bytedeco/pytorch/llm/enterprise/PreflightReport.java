/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.enterprise;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>PreflightReport</b>: the gate that runs <b>before</b> a training job
 * starts.
 *
 * <p>The project's fourth iron law is "no silent degradation": any
 * behaviour change — a fallback, a disabled feature, an inferred default —
 * must be <b>explicitly reported</b> and queryable. This class is where
 * those reports accumulate.</p>
 *
 * <p>The design principle is that a preflight report must be
 * <b>actionable</b>, not merely informative. A report that lists forty
 * warnings the operator cannot act on is noise; a report that says "the
 * adapter type X fell back to standard LoRA" and "the effective adapter
 * learning rate is 4e-4, above the 5e-4 stability bound" is a report that
 * prevents a wasted run.</p>
 *
 * <h2>The severity levels</h2>
 *
 * <ul>
 *   <li>{@link Severity#INFO} — an observation. Nothing is wrong.</li>
 *   <li>{@link Severity#WARNING} — a degradation is in effect. The run
 *       will proceed but will not be what the config says.</li>
 *   <li>{@link Severity#ERROR} — the run will not produce a usable model
 *       (or will crash). The gate refuses to start unless
 *       {@link #allowErrors()} was set.</li>
 * </ul>
 */
public final class PreflightReport {

    /** The severity of a finding. */
    public enum Severity {
        INFO,
        WARNING,
        ERROR
    }

    /** The category of a finding. */
    public enum Category {
        /** The adapter / PEFT configuration. */
        ADAPTER,
        /** The learning rate and the stability bound. */
        STABILITY,
        /** The data pipeline. */
        DATA,
        /** The device and the precision. */
        DEVICE,
        /** The reward / preference configuration. */
        REWARD,
        /** The online-RL algorithm configuration. */
        ALGORITHM,
        /** The checkpointing and the resumability. */
        CHECKPOINT,
        /** Anything else. */
        OTHER
    }

    /**
     * One finding.
     */
    public static final class Finding {
        private final Severity severity;
        private final Category category;
        private final String code;
        private final String message;
        private final String remediation;
        private final Map<String, Object> details;

        Finding(Severity severity, Category category, String code, String message,
                String remediation, Map<String, Object> details) {
            this.severity = severity;
            this.category = category;
            this.code = code;
            this.message = message;
            this.remediation = remediation;
            this.details = details != null ? details : new LinkedHashMap<>();
        }

        public Severity severity() { return severity; }
        public Category category() { return category; }
        /** A stable machine-readable code, e.g. {@code PEFT_FALLBACK}. */
        public String code() { return code; }
        public String message() { return message; }
        /** What the operator should do about it (null when nothing to do). */
        public String remediation() { return remediation; }
        /** The structured details. */
        public Map<String, Object> details() { return details; }

        @Override
        public String toString() {
            return String.format("[%s/%s] %s — %s", severity, category, code, message);
        }
    }

    private final List<Finding> findings = new ArrayList<>();
    private boolean allowErrors = false;
    private final Map<String, Object> metadata = new LinkedHashMap<>();

    /**
     * Adds a finding.
     */
    public PreflightReport add(Severity severity, Category category, String code,
                               String message, String remediation) {
        findings.add(new Finding(severity, category, code, message, remediation, null));
        return this;
    }

    /**
     * Adds a finding with structured details.
     */
    public PreflightReport add(Severity severity, Category category, String code,
                               String message, String remediation,
                               Map<String, Object> details) {
        findings.add(new Finding(severity, category, code, message, remediation, details));
        return this;
    }

    public PreflightReport info(Category c, String code, String message) {
        return add(Severity.INFO, c, code, message, null);
    }

    public PreflightReport warn(Category c, String code, String message, String remediation) {
        return add(Severity.WARNING, c, code, message, remediation);
    }

    /**
     * Adds a warning with structured details.
     */
    public PreflightReport warn(Category c, String code, String message, String remediation,
                                Map<String, Object> details) {
        return add(Severity.WARNING, c, code, message, remediation, details);
    }

    public PreflightReport error(Category c, String code, String message, String remediation) {
        return add(Severity.ERROR, c, code, message, remediation);
    }

    /**
     * Records a caught {@link org.bytedeco.pytorch.llm.peft.PeftWarning}.
     *
     * <p>This is the mechanism that satisfies "no silent degradation": every
     * fallback in the adapter layer raises a {@code PeftWarning}, and the
     * preflight collects them all so that they can be printed as a summary
     * before the run starts.</p>
     */
    public PreflightReport addPeftWarning(Throwable t) {
        if (t == null) return this;
        String msg = t.getMessage() == null ? t.toString() : t.getMessage();
        return warn(Category.ADAPTER, "PEFT_WARNING", msg,
                "the adapter configuration was not applied as written — "
                        + "check the variant's capability declaration");
    }

    /**
     * Drains every {@link org.bytedeco.pytorch.llm.peft.PeftWarning} recorded
     * on this thread into the report.
     *
     * <p><b>This is the method that makes AC-6 satisfiable.</b> The adapter
     * layer signals every degradation by constructing a {@code PeftWarning},
     * which the warning class records in a thread-local log. Nothing in the
     * training loop looked at that log, so the degradations were invisible —
     * the user saw a clean run and a score attributed to a method that had
     * silently fallen back to a different one.</p>
     *
     * <p>Calling this before the run starts turns every one of them into a
     * visible finding. The log is drained (not copied), so a report built
     * this way does not double-count the same warning.</p>
     */
    public PreflightReport drainPeftWarnings() {
        for (org.bytedeco.pytorch.llm.peft.PeftWarning w
                : org.bytedeco.pytorch.llm.peft.PeftWarning.drain()) {
            addPeftWarning(w);
        }
        return this;
    }

    /**
     * Attaches the run metadata (the model, the dataset, the output dir).
     */
    public PreflightReport metadata(String key, Object value) {
        metadata.put(key, value);
        return this;
    }

    public Map<String, Object> metadata() { return metadata; }

    /**
     * Allows the run to start despite the errors.
     *
     * <p>This is an explicit override — the caller must have decided that
     * the errors are acceptable.</p>
     */
    public PreflightReport allowErrors() {
        this.allowErrors = true;
        return this;
    }

    public List<Finding> findings() { return findings; }

    /** The findings of a given severity. */
    public List<Finding> findings(Severity s) {
        List<Finding> out = new ArrayList<>();
        for (Finding f : findings) if (f.severity() == s) out.add(f);
        return out;
    }

    public int errorCount() { return findings(Severity.ERROR).size(); }
    public int warningCount() { return findings(Severity.WARNING).size(); }
    public int infoCount() { return findings(Severity.INFO).size(); }

    /**
     * Whether the run may start.
     *
     * <p>Errors block the run unless {@link #allowErrors()} was called.</p>
     */
    public boolean canStart() {
        return allowErrors || errorCount() == 0;
    }

    /**
     * Throws if the run must not start.
     */
    public void assertCanStart() {
        if (!canStart()) {
            throw new IllegalStateException("the preflight found "
                    + errorCount() + " error(s):\n" + report());
        }
    }

    /**
     * The full human-readable report.
     */
    public String report() {
        StringBuilder sb = new StringBuilder();
        sb.append("================ PREFLIGHT REPORT ================\n");
        if (!metadata.isEmpty()) {
            sb.append("--- metadata ---\n");
            for (Map.Entry<String, Object> e : metadata.entrySet()) {
                sb.append("  ").append(e.getKey()).append(": ").append(e.getValue()).append("\n");
            }
        }
        sb.append("--- findings (").append(findings.size())
          .append(" total, ").append(errorCount()).append(" error, ")
          .append(warningCount()).append(" warning, ")
          .append(infoCount()).append(" info) ---\n");
        if (findings.isEmpty()) {
            sb.append("  (none)\n");
        }
        for (Finding f : findings) {
            sb.append("  ").append(f).append("\n");
            if (f.remediation() != null && !f.remediation().isEmpty()) {
                sb.append("      → ").append(f.remediation()).append("\n");
            }
            if (!f.details().isEmpty()) {
                sb.append("      ").append(f.details()).append("\n");
            }
        }
        sb.append("--- verdict ---\n");
        sb.append(canStart()
                ? "  ✅ the run may start"
                : "  ⛔ the run is BLOCKED by " + errorCount() + " error(s)");
        sb.append("\n==================================================\n");
        return sb.toString();
    }

    @Override
    public String toString() { return report(); }

    // =====================================================================
    // The concrete checks
    // =====================================================================

    /**
     * Checks the adapter configuration.
     *
     * @param adapterType the requested adapter type
     * @param distinctMath whether the variant has its own real mathematics
     * @param effectiveLr the effective adapter learning rate
     * @param stabilityBound the stability bound of the probe
     */
    public PreflightReport checkAdapter(String adapterType, boolean distinctMath,
                                         double effectiveLr, double stabilityBound) {
        if (!distinctMath) {
            warn(Category.ADAPTER, "PEFT_ALIAS",
                    "the adapter type '" + adapterType + "' is an alias — it does not "
                            + "implement its own mathematics",
                    "the run trains standard LoRA; the metric differences against the "
                            + "named variant will be within the noise band");
        }
        if (effectiveLr > stabilityBound) {
            Map<String, Object> d = new LinkedHashMap<>();
            d.put("effective_lr", effectiveLr);
            d.put("stability_bound", stabilityBound);
            warn(Category.STABILITY, "LR_ABOVE_BOUND",
                    String.format("the effective adapter learning rate %.3g exceeds the "
                            + "stability bound %.3g", effectiveLr, stabilityBound),
                    "reduce the learning rate, or increase the LoRA alpha / sqrt(rank) "
                            + "scaling so that the effective rate stays below the bound",
                    d);
        }
        return this;
    }

    /**
     * Checks the data pipeline.
     */
    public PreflightReport checkData(int packingEnabled, int sequencesWithoutPositionIds,
                                     int crossDocumentContamination) {
        if (packingEnabled > 0 && crossDocumentContamination > 0) {
            warn(Category.DATA, "PACKING_NO_ISOLATION",
                    "the sequences are packed but " + crossDocumentContamination
                            + " of them have no cross-document attention isolation",
                    "use the DataPacker with the BOTH isolation (position-id reset "
                            + "plus a block-diagonal mask), or disable the packing");
        }
        if (packingEnabled > 0 && sequencesWithoutPositionIds > 0) {
            warn(Category.DATA, "PACKING_NO_POSITION_IDS",
                    sequencesWithoutPositionIds
                            + " packed sequences do not reset their position ids",
                    "the model will learn a positional dependence on the window "
                            + "layout; pass an explicit position_ids tensor");
        }
        return this;
    }

    /**
     * Checks the reward configuration.
     */
    public PreflightReport checkReward(boolean hasVerifier, boolean hasLearnedReward,
                                       int rewardSources, boolean profEnabled) {
        if (!hasVerifier && hasLearnedReward) {
            warn(Category.REWARD, "LEARNED_REWARD_ONLY",
                    "the reward comes only from a learned reward model, with no "
                            + "verifiable reward as a baseline",
                    "a learned reward can be hacked; add a deterministic verifier "
                            + "and the reward-hack gate");
        }
        if (rewardSources > 1 && !profEnabled) {
            warn(Category.REWARD, "NO_PROF",
                    "several reward sources are combined but the process/outcome "
                            + "consistency filter is disabled",
                    "without the filter, a sample whose outcome is right for the wrong "
                            + "reason is kept and teaches the wrong lesson");
        }
        return this;
    }

    /**
     * Checks the device and the precision.
     */
    public PreflightReport checkDevice(String device, boolean sameDeviceForAll,
                                       boolean fp16OnMps) {
        if (fp16OnMps) {
            error(Category.DEVICE, "FP16_ON_MPS",
                    "fp16 is not supported on the MPS backend",
                    "use bf16 on MPS — the project's performance baseline is entirely bf16");
        }
        if (!sameDeviceForAll) {
            error(Category.DEVICE, "DEVICE_MISMATCH",
                    "the model parameters and the input tensors are on different devices",
                    "load the model with LoadOptions.device(\"" + device
                            + "\") so that everything is on one device");
        }
        return this;
    }

    /**
     * Checks the online-RL algorithm configuration.
     */
    public PreflightReport checkAlgorithm(String algorithm, boolean dynamicSampling,
                                          boolean tokenLevelLoss, int groupSize) {
        if (groupSize < 2) {
            error(Category.ALGORITHM, "GROUP_SIZE_TOO_SMALL",
                    "the group size is " + groupSize + " — the group-relative advantage "
                            + "is identically zero",
                    "use a group size of at least 2 (8 is the usual choice)");
        }
        if ("grpo".equalsIgnoreCase(algorithm) && dynamicSampling) {
            warn(Category.ALGORITHM, "DYNAMIC_SAMPLING_NOT_GRPO",
                    "the dynamic sampling is enabled but the algorithm is plain GRPO",
                    "the dynamic sampling is a DAPO feature; set the algorithm to "
                            + "\"dapo\" so that the degenerate groups are actually dropped");
        }
        if ("dapo".equalsIgnoreCase(algorithm) && !tokenLevelLoss) {
            info(Category.ALGORITHM, "DAPO_NO_TOKEN_LEVEL_LOSS",
                    "DAPO is running with the sequence-mean loss aggregation");
        }
        return this;
    }
}
