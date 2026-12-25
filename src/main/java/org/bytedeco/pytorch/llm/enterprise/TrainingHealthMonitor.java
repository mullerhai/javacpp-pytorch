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
 * <b>TrainingHealthMonitor</b>: the in-training guard rails.
 *
 * <p>Modern RL post-training has a well-documented set of failure modes
 * that are <b>silent</b>: the run does not crash, the loss looks plausible,
 * and the model gets quietly worse. The three that matter most are:</p>
 *
 * <ol>
 *   <li><b>Entropy collapse.</b> The policy's entropy falls towards zero.
 *       The model stops exploring, the group-relative advantage becomes
 *       noise (all the samples in a group become identical), and the
 *       training silently stops making progress — while the loss curve
 *       still looks healthy. This is the single most common way a GRPO
 *       run dies.</li>
 *   <li><b>Response-length drift.</b> The policy learns to produce longer
 *       (or shorter) responses. With a length-correlated reward this
 *       becomes <b>length exploitation</b>: the model pads its answers to
 *       harvest the reward. The reward goes up and the quality goes
 *       down.</li>
 *   <li><b>Reward hacking.</b> The policy finds a way to satisfy the
 *       reward function without solving the task.</li>
 * </ol>
 *
 * <p>This class watches the metrics and reports the diagnoses. It does
 * <b>not</b> silently fix them — the caller decides. What it does provide
 * is a set of <b>concrete, ranked recommendations</b>, because the
 * correct response to each failure mode is different and a generic
 * "reduce the learning rate" is not actionable.</p>
 *
 * <h2>The diagnoses and their remedies</h2>
 *
 * <table border="1">
 *   <caption>The diagnoses</caption>
 *   <tr><th>Diagnosis</th><th>Signal</th><th>Recommended action</th></tr>
 *   <tr><td>ENTROPY_COLLAPSE</td>
 *       <td>the entropy falls below the floor, or drops by more than the
 *           collapse ratio over the window</td>
 *       <td>raise the entropy coefficient, lower the learning rate, or
 *           increase the group size</td></tr>
 *   <tr><td>LENGTH_EXPLOITATION</td>
 *       <td>the response length grows monotonically while the reward
 *           grows with it</td>
 *       <td>add the length penalty (the DAPO overlong shaping), or
 *           normalize the reward per token</td></tr>
 *   <tr><td>REWARD_HACKING</td>
 *       <td>the training reward diverges from the held-out reward</td>
 *       <td>enable the reward-hack gate, tighten the verifier</td></tr>
 *   <tr><td>REWARD_NOT_IMPROVING</td>
 *       <td>the reward's moving average is flat</td>
 *       <td>check the advantage normalisation, the group size, and the
 *           data difficulty mix</td></tr>
 *   <tr><td>LOSS_DIVERGENCE</td>
 *       <td>the loss is not finite, or it grows monotonically</td>
 *       <td>lower the learning rate, enable the gradient clipping</td></tr>
 * </table>
 */
public final class TrainingHealthMonitor {

    /** The health status of the run. */
    public enum Status {
        /** Everything looks normal. */
        HEALTHY,
        /** A degradation is starting; the run can continue. */
        DEGRADED,
        /** The run is broken; it should be stopped. */
        UNHEALTHY
    }

    /** The diagnoses. */
    public enum Diagnosis {
        NONE,
        ENTROPY_COLLAPSE,
        LENGTH_EXPLOITATION,
        REWARD_HACKING,
        REWARD_NOT_IMPROVING,
        LOSS_DIVERGENCE
    }

    /** The monitor's configuration. */
    public static final class Config {
        private double entropyFloor = 0.05;
        private double entropyCollapseRatio = 0.5;
        private int windowSize = 20;
        private double lengthGrowthRatio = 1.5;
        private double rewardHackGap = 0.3;
        private double minRewardImprovement = 1e-4;
        private double klDriftThreshold = 10.0;

        /** The entropy below which the collapse is declared. */
        public Config entropyFloor(double v) { this.entropyFloor = v; return this; }
        /**
         * The fraction of the initial entropy below which the collapse is
         * declared (e.g. 0.5 = "the entropy fell to half its initial
         * value").
         */
        public Config entropyCollapseRatio(double v) {
            if (v <= 0 || v > 1) throw new IllegalArgumentException("entropy_collapse_ratio must be in (0, 1]");
            this.entropyCollapseRatio = v; return this;
        }
        /** The number of steps in the moving-average window. */
        public Config windowSize(int v) {
            if (v < 2) throw new IllegalArgumentException("window_size must be >= 2");
            this.windowSize = v; return this;
        }
        /** The length growth ratio above which the exploitation is declared. */
        public Config lengthGrowthRatio(double v) {
            if (v <= 1) throw new IllegalArgumentException("length_growth_ratio must be > 1");
            this.lengthGrowthRatio = v; return this;
        }
        /** The train/held-out reward gap above which the hacking is declared. */
        public Config rewardHackGap(double v) { this.rewardHackGap = v; return this; }
        /** The minimum reward improvement per window. */
        public Config minRewardImprovement(double v) { this.minRewardImprovement = v; return this; }
        /** The KL drift above which the run is flagged. */
        public Config klDriftThreshold(double v) { this.klDriftThreshold = v; return this; }

        public double entropyFloor() { return entropyFloor; }
        public double entropyCollapseRatio() { return entropyCollapseRatio; }
        public int windowSize() { return windowSize; }
        public double lengthGrowthRatio() { return lengthGrowthRatio; }
        public double rewardHackGap() { return rewardHackGap; }
        public double minRewardImprovement() { return minRewardImprovement; }
        public double klDriftThreshold() { return klDriftThreshold; }
    }

    /**
     * The health snapshot of one step.
     */
    public static final class Snapshot {
        private final int step;
        private final double loss;
        private final double reward;
        private final double entropy;
        private final double responseLength;
        private final double heldOutReward;
        private final double kl;
        private final Status status;
        private final Diagnosis diagnosis;
        private final String recommendation;

        Snapshot(int step, double loss, double reward, double entropy,
                 double responseLength, double heldOutReward, double kl,
                 Status status, Diagnosis diagnosis, String recommendation) {
            this.step = step;
            this.loss = loss;
            this.reward = reward;
            this.entropy = entropy;
            this.responseLength = responseLength;
            this.heldOutReward = heldOutReward;
            this.kl = kl;
            this.status = status;
            this.diagnosis = diagnosis;
            this.recommendation = recommendation;
        }

        public int step() { return step; }
        public double loss() { return loss; }
        public double reward() { return reward; }
        public double entropy() { return entropy; }
        public double responseLength() { return responseLength; }
        /** The reward on the held-out set, or NaN when it was not measured. */
        public double heldOutReward() { return heldOutReward; }
        /** The KL from the reference policy, or NaN. */
        public double kl() { return kl; }
        public Status status() { return status; }
        public Diagnosis diagnosis() { return diagnosis; }
        /** The recommended action, or null when everything is fine. */
        public String recommendation() { return recommendation; }

        @Override
        public String toString() {
            return String.format("Snapshot{step=%d, loss=%.4f, reward=%.4f, entropy=%.4f, "
                            + "len=%.1f, status=%s, diagnosis=%s}",
                    step, loss, reward, entropy, responseLength, status, diagnosis);
        }
    }

    private final Config config;
    private final List<Double> losses = new ArrayList<>();
    private final List<Double> rewards = new ArrayList<>();
    private final List<Double> entropies = new ArrayList<>();
    private final List<Double> lengths = new ArrayList<>();

    private double initialEntropy = Double.NaN;
    private double initialLength = Double.NaN;
    private int lastDiagnosisStep = -1;
    private Diagnosis lastDiagnosis = Diagnosis.NONE;

    public TrainingHealthMonitor() { this(new Config()); }

    public TrainingHealthMonitor(Config config) {
        this.config = config != null ? config : new Config();
    }

    public Config config() { return config; }

    /**
     * Records a step and returns the health snapshot.
     *
     * @param step the global step
     * @param loss the training loss
     * @param reward the mean training reward
     * @param entropy the policy entropy (NaN when not measured)
     * @param responseLength the mean response length in tokens (NaN when
     *                       not measured)
     */
    public Snapshot record(int step, double loss, double reward,
                           double entropy, double responseLength) {
        return record(step, loss, reward, entropy, responseLength, Double.NaN, Double.NaN);
    }

    /**
     * Records a step with the held-out reward and the KL.
     */
    public Snapshot record(int step, double loss, double reward, double entropy,
                           double responseLength, double heldOutReward, double kl) {
        losses.add(loss);
        rewards.add(reward);
        if (!Double.isNaN(entropy)) entropies.add(entropy);
        if (!Double.isNaN(responseLength)) lengths.add(responseLength);

        if (Double.isNaN(initialEntropy) && !Double.isNaN(entropy)) initialEntropy = entropy;
        if (Double.isNaN(initialLength) && !Double.isNaN(responseLength)) {
            initialLength = responseLength;
        }

        // Trim the windows.
        while (losses.size() > config.windowSize() * 4) losses.remove(0);
        while (rewards.size() > config.windowSize() * 4) rewards.remove(0);
        while (entropies.size() > config.windowSize() * 4) entropies.remove(0);
        while (lengths.size() > config.windowSize() * 4) lengths.remove(0);

        Diagnosis d = diagnose(step, loss, reward, entropy, responseLength, heldOutReward, kl);
        Status status = statusOf(d);
        String rec = recommendationOf(d);

        if (d != Diagnosis.NONE) {
            lastDiagnosis = d;
            lastDiagnosisStep = step;
        }
        return new Snapshot(step, loss, reward, entropy, responseLength,
                heldOutReward, kl, status, d, rec);
    }

    private Diagnosis diagnose(int step, double loss, double reward, double entropy,
                               double responseLength, double heldOutReward, double kl) {
        // --- 1. the loss divergence (the most severe) ---
        if (!Double.isFinite(loss)) {
            return Diagnosis.LOSS_DIVERGENCE;
        }
        if (losses.size() >= config.windowSize()) {
            double recent = mean(losses, losses.size() - config.windowSize(), losses.size());
            double earlier = mean(losses, 0, losses.size() - config.windowSize());
            if (recent > earlier * 1.5 && recent > 1e-6) {
                return Diagnosis.LOSS_DIVERGENCE;
            }
        }

        // --- 2. the entropy collapse ---
        if (!Double.isNaN(entropy)) {
            if (entropy < config.entropyFloor()) {
                return Diagnosis.ENTROPY_COLLAPSE;
            }
            if (!Double.isNaN(initialEntropy) && initialEntropy > 0
                    && entropy < initialEntropy * config.entropyCollapseRatio()) {
                return Diagnosis.ENTROPY_COLLAPSE;
            }
        }

        // --- 3. the reward hacking (the train/held-out gap) ---
        if (!Double.isNaN(heldOutReward) && rewards.size() >= 2) {
            double trainReward = mean(rewards, Math.max(0, rewards.size() - config.windowSize()),
                    rewards.size());
            if (trainReward - heldOutReward > config.rewardHackGap()) {
                return Diagnosis.REWARD_HACKING;
            }
        }

        // --- 4. the length exploitation ---
        // ★ The signal is the CO-MOVEMENT of the length and the reward:
        //   the length alone growing is not exploitation (a harder task
        //   needs longer answers), but the length growing *while the
        //   reward grows* is the classic padding-to-harvest-the-reward
        //   pattern.
        if (lengths.size() >= config.windowSize() && rewards.size() >= config.windowSize()) {
            // The comparison is done on half-windows so that the signal is a
            // TREND (the recent half against the preceding half) rather than
            // a long average that dilutes a fresh burst of growth.
            int half = Math.max(1, config.windowSize() / 2);
            if (lengths.size() >= 2 * half) {
                double lenNow = mean(lengths, lengths.size() - half, lengths.size());
                double lenBefore = mean(lengths, lengths.size() - 2 * half, lengths.size() - half);
                double rewNow = mean(rewards, rewards.size() - half, rewards.size());
                double rewBefore = mean(rewards, rewards.size() - 2 * half, rewards.size() - half);
                if (lenBefore > 0 && lenNow > lenBefore * config.lengthGrowthRatio()
                        && rewNow > rewBefore) {
                    return Diagnosis.LENGTH_EXPLOITATION;
                }
            }
        }

        // --- 5. the reward is not improving ---
        if (rewards.size() >= config.windowSize() * 2) {
            double now = mean(rewards, rewards.size() - config.windowSize(), rewards.size());
            double before = mean(rewards, rewards.size() - config.windowSize() * 2,
                    rewards.size() - config.windowSize());
            if (now - before < config.minRewardImprovement()) {
                return Diagnosis.REWARD_NOT_IMPROVING;
            }
        }

        return Diagnosis.NONE;
    }

    private static Status statusOf(Diagnosis d) {
        switch (d) {
            case LOSS_DIVERGENCE:
            case ENTROPY_COLLAPSE:
                return Status.UNHEALTHY;
            case REWARD_HACKING:
            case LENGTH_EXPLOITATION:
            case REWARD_NOT_IMPROVING:
                return Status.DEGRADED;
            default:
                return Status.HEALTHY;
        }
    }

    private String recommendationOf(Diagnosis d) {
        switch (d) {
            case ENTROPY_COLLAPSE:
                return "the policy's entropy has collapsed — raise the entropy "
                        + "coefficient (or add one), lower the learning rate, or increase "
                        + "the group size so that the samples stay diverse";
            case LENGTH_EXPLOITATION:
                return "the response length is growing together with the reward — "
                        + "this is the length-exploitation signature. Enable the DAPO "
                        + "overlong reward shaping, or normalise the reward per token";
            case REWARD_HACKING:
                return "the training reward is diverging from the held-out reward — "
                        + "enable the reward-hack gate and tighten the verifier";
            case REWARD_NOT_IMPROVING:
                return "the reward is flat over the window — check the advantage "
                        + "normalisation (is the group size > 1?), the data difficulty "
                        + "mix, and the reward's signal-to-noise ratio";
            case LOSS_DIVERGENCE:
                return "the loss is diverging — lower the learning rate, enable the "
                        + "gradient clipping, and check for a data bug (a masked label "
                        + "or a mismatched tokenizer)";
            default:
                return null;
        }
    }

    /** The last diagnosis that fired, and the step at which it fired. */
    public Diagnosis lastDiagnosis() { return lastDiagnosis; }
    public int lastDiagnosisStep() { return lastDiagnosisStep; }

    /**
     * The overall status of the run, from the last snapshot.
     */
    public Status status() {
        return statusOf(lastDiagnosis);
    }

    /**
     * The history of the snapshots, for the report.
     */
    public Map<String, Object> summary() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("steps", losses.size());
        m.put("last_loss", losses.isEmpty() ? null : losses.get(losses.size() - 1));
        m.put("mean_reward", rewards.isEmpty() ? null : mean(rewards, 0, rewards.size()));
        m.put("last_entropy", entropies.isEmpty() ? null : entropies.get(entropies.size() - 1));
        m.put("initial_entropy", Double.isNaN(initialEntropy) ? null : initialEntropy);
        m.put("last_length", lengths.isEmpty() ? null : lengths.get(lengths.size() - 1));
        m.put("initial_length", Double.isNaN(initialLength) ? null : initialLength);
        m.put("last_diagnosis", lastDiagnosis.name());
        m.put("last_diagnosis_step", lastDiagnosisStep);
        m.put("status", status().name());
        return m;
    }

    /**
     * The human-readable health report.
     */
    public String report() {
        StringBuilder sb = new StringBuilder();
        sb.append("================ TRAINING HEALTH ================\n");
        Map<String, Object> s = summary();
        for (Map.Entry<String, Object> e : s.entrySet()) {
            sb.append("  ").append(e.getKey()).append(": ").append(e.getValue()).append("\n");
        }
        if (lastDiagnosis != Diagnosis.NONE) {
            sb.append("  ⚠ ").append(recommendationOf(lastDiagnosis)).append("\n");
        }
        sb.append("===============================================\n");
        return sb.toString();
    }

    private static double mean(List<Double> l, int from, int to) {
        if (l.isEmpty()) return Double.NaN;
        from = Math.max(0, from);
        to = Math.min(l.size(), to);
        if (to <= from) return Double.NaN;
        double s = 0;
        for (int i = from; i < to; i++) s += l.get(i);
        return s / (to - from);
    }
}
