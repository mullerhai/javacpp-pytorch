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
 * or in the "license" file accompanying this file.
 */
package org.bytedeco.pytorch.llm.trl.online;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * The online-RL advantage estimators and the importance-ratio taxonomy.
 *
 * <p>This is the Java port of the upstream {@code scalallms} module
 * {@code llmmind-train/online/OnlineRL.scala}. The upstream implementation
 * provides a family of advantage estimators and a family of importance-ratio
 * types that are chosen independently of each other, which is what makes the
 * REINFORCE / RLOO / PPO / GRPO / GSPO / CISPO / DAPO variants fall out of a
 * single implementation.</p>
 *
 * <table border="1">
 *   <caption>The estimators</caption>
 *   <tr><th>Estimator</th><th>Advantage</th><th>Needs</th></tr>
 *   <tr><td>{@link Estimator#NO_BASELINE}</td><td>{@code r}</td><td>nothing</td></tr>
 *   <tr><td>{@link Estimator#GROUP_MEAN}</td><td>{@code r − mean_G(r)}</td><td>nothing</td></tr>
 *   <tr><td>{@link Estimator#GROUP_NORMALIZED}</td>
 *       <td>{@code (r − mean_G(r)) / std_G(r)}</td><td>nothing</td></tr>
 *   <tr><td>{@link Estimator#GRPO}</td>
 *       <td>{@code (r − mean_G(r)) / std_G(r)}</td><td>nothing</td></tr>
 *   <tr><td>{@link Estimator#RLOO}</td>
 *       <td>{@code r − mean_{j≠i}(r_j)}</td><td>{@code G ≥ 2}</td></tr>
 *   <tr><td>{@link Estimator#GAE}</td>
 *       <td>generalised advantage estimation</td><td>a critic</td></tr>
 * </table>
 *
 * <p><b>Note on the standard deviation.</b> The upstream uses the
 * <i>unbiased</i> (n − 1) estimator. The upstream {@code scalallms} code and
 * the reference PyTorch implementations agree on this point, so it is
 * reproduced exactly here.</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class OnlineRL {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private OnlineRL() {}

    /**
     * The advantage estimators.
     */
    public enum Estimator {
        /** No baseline: {@code A = r}. Pure REINFORCE. */
        NO_BASELINE("none"),
        /** Group mean: {@code A = r − mean_G(r)}. */
        GROUP_MEAN("group_mean"),
        /** Group standardised: {@code A = (r − mean_G(r)) / std_G(r)}. */
        GROUP_NORMALIZED("group_normalized"),
        /** GRPO: the group-standardised advantage. */
        GRPO("grpo"),
        /** RLOO: the leave-one-out baseline. */
        RLOO("rloo"),
        /** GAE: generalised advantage estimation (needs a critic). */
        GAE("gae");

        private final String label;

        Estimator(String label) { this.label = label; }

        /** The wire label of this estimator. */
        public String label() { return label; }

        /** Parses an estimator name, defaulting to {@link #GRPO}. */
        public static Estimator parse(String s) {
            if (s == null) return GRPO;
            String k = s.trim().toLowerCase().replace('-', '_');
            switch (k) {
                case "none": return NO_BASELINE;
                case "group_mean": return GROUP_MEAN;
                case "group_normalized": return GROUP_NORMALIZED;
                case "grpo": return GRPO;
                case "rloo": return RLOO;
                case "gae": return GAE;
                default: return GRPO;
            }
        }
    }

    /**
     * The importance-ratio types.
     */
    public enum RatioType {
        /** No importance ratio — pure on-policy REINFORCE. */
        NONE("none"),
        /** The token-level ratio {@code π_θ(y_t) / π_old(y_t)}. */
        TOKEN("token"),
        /** The sequence-level ratio {@code exp(mean_t log r_t)} (GSPO). */
        SEQUENCE("sequence");

        private final String label;

        RatioType(String label) { this.label = label; }

        /** The wire label of this ratio type. */
        public String label() { return label; }

        /** Parses a ratio type, defaulting to {@link #TOKEN}. */
        public static RatioType parse(String s) {
            if (s == null) return TOKEN;
            String k = s.trim().toLowerCase().replace('-', '_');
            switch (k) {
                case "none": return NONE;
                case "token": return TOKEN;
                case "sequence": return SEQUENCE;
                default: return TOKEN;
            }
        }
    }

    /**
     * The advantages of one group of {@code G} rollouts.
     *
     * @param values the per-rollout advantages (length G)
     */
    public static double[] computeAdvantages(double[] rewards, Estimator estimator) {
        if (rewards == null || rewards.length == 0) return new double[0];
        int g = rewards.length;
        double sum = 0.0;
        for (double r : rewards) sum += r;
        double mean = sum / g;
        // The unbiased (n − 1) variance, as in the upstream implementation.
        double variance = 0.0;
        if (g > 1) {
            for (double r : rewards) {
                double d = r - mean;
                variance += d * d;
            }
            variance /= (g - 1);
        }
        double std = Math.sqrt(variance);

        double[] out = new double[g];
        switch (estimator == null ? Estimator.GRPO : estimator) {
            case NO_BASELINE:
                System.arraycopy(rewards, 0, out, 0, g);
                break;
            case GROUP_MEAN:
                for (int i = 0; i < g; i++) out[i] = rewards[i] - mean;
                break;
            case GROUP_NORMALIZED:
            case GRPO:
                // ★ When the group is degenerate (std ≈ 0) the standardised
                //   advantage would divide by ~0. The upstream falls back to
                //   the centred (not scaled) advantage, which is exactly zero
                //   for a degenerate group — the same behaviour as the
                //   dynamic-sampling drop, but without dropping the group.
                if (g > 1 && std > 1e-6) {
                    for (int i = 0; i < g; i++) out[i] = (rewards[i] - mean) / std;
                } else {
                    for (int i = 0; i < g; i++) out[i] = rewards[i] - mean;
                }
                break;
            case RLOO: {
                if (g > 1) {
                    for (int i = 0; i < g; i++) {
                        double others = (sum - rewards[i]) / (g - 1);
                        out[i] = rewards[i] - others;
                    }
                } else {
                    for (int i = 0; i < g; i++) out[i] = rewards[i] - mean;
                }
                break;
            }
            case GAE:
            default:
                // Without a critic the GAE degenerates to the group mean.
                for (int i = 0; i < g; i++) out[i] = rewards[i] - mean;
                break;
        }
        return out;
    }

    /**
     * The number of correct rollouts in each group — the group success
     * statistic {@code c} that {@link org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyKernel#gapo}
     * uses to adapt its clipping boundary.
     *
     * <p>For a binary (verifiable) reward the success statistic is the count
     * of the rollouts whose reward exceeds {@code threshold}. For a
     * continuous reward the upstream-style interpretation is "the reward is
     * above the group mean", which is used as a fallback.</p>
     *
     * @param rewards   the flat {@code [B*G]} rewards
     * @param groupSize G
     * @param threshold the reward above which a rollout counts as successful
     * @return the per-rollout {@code c} values (length B*G; the same c for
     *         every member of a group)
     */
    public static double[] groupSuccessCounts(double[] rewards, int groupSize,
                                               double threshold) {
        if (rewards == null || rewards.length == 0) return new double[0];
        int groups = rewards.length / groupSize;
        double[] out = new double[rewards.length];
        for (int g = 0; g < groups; g++) {
            int count = 0;
            for (int j = 0; j < groupSize; j++) {
                if (rewards[g * groupSize + j] > threshold) count++;
            }
            for (int j = 0; j < groupSize; j++) {
                out[g * groupSize + j] = count;
            }
        }
        return out;
    }

    /**
     * The group success statistic using the <b>group mean</b> as the
     * threshold — the fallback for a continuous reward.
     *
     * @param rewards   the flat {@code [B*G]} rewards
     * @param groupSize G
     */
    public static double[] groupSuccessCountsByMean(double[] rewards, int groupSize) {
        if (rewards == null || rewards.length == 0) return new double[0];
        int groups = rewards.length / groupSize;
        double[] out = new double[rewards.length];
        for (int g = 0; g < groups; g++) {
            double sum = 0.0;
            for (int j = 0; j < groupSize; j++) sum += rewards[g * groupSize + j];
            double mean = sum / groupSize;
            int count = 0;
            for (int j = 0; j < groupSize; j++) {
                if (rewards[g * groupSize + j] > mean) count++;
            }
            for (int j = 0; j < groupSize; j++) {
                out[g * groupSize + j] = count;
            }
        }
        return out;
    }

    /**
     * The per-rollout advantage of a group, as a tensor.
     *
     * @param rewards   the flat {@code [B*G]} rewards
     * @param groupSize G
     * @param estimator the estimator
     * @return the {@code [B*G]} advantages
     */
    public static Tensor advantages(double[] rewards, int groupSize, Estimator estimator) {
        int groups = rewards.length / groupSize;
        double[] flat = new double[rewards.length];
        for (int g = 0; g < groups; g++) {
            double[] group = new double[groupSize];
            System.arraycopy(rewards, g * groupSize, group, 0, groupSize);
            double[] adv = computeAdvantages(group, estimator);
            System.arraycopy(adv, 0, flat, g * groupSize, groupSize);
        }
        float[] f = new float[flat.length];
        for (int i = 0; i < f.length; i++) f[i] = (float) flat[i];
        return org.bytedeco.pytorch.global.torch.tensor(f);
    }

    /**
     * One rollout: a sampled response together with the log-probabilities
     * the sampling policy assigned to it.
     */
    public static final class Rollout {
        /** The generated token ids (without the prompt). */
        public final long[] tokenIds;
        /** The per-token log-probabilities under the sampling policy. */
        public final double[] logProbs;
        /** The scalar reward. */
        public final double reward;
        /** The decoded text (optional). */
        public final String text;

        public Rollout(long[] tokenIds, double[] logProbs, double reward, String text) {
            this.tokenIds = tokenIds == null ? new long[0] : tokenIds;
            this.logProbs = logProbs == null ? new double[0] : logProbs;
            this.reward = reward;
            this.text = text == null ? "" : text;
        }

        /** The number of generated tokens. */
        public int length() { return tokenIds.length; }
    }

    /**
     * A group of {@code G} rollouts for one prompt.
     */
    public static final class Group {
        /** The prompt token ids. */
        public final long[] promptIds;
        /** The rollouts of the group. */
        public final List<Rollout> rollouts;

        public Group(long[] promptIds, List<Rollout> rollouts) {
            this.promptIds = promptIds == null ? new long[0] : promptIds;
            this.rollouts = rollouts == null ? new ArrayList<>() : rollouts;
        }

        /** The rewards of the group. */
        public double[] rewards() {
            double[] r = new double[rollouts.size()];
            for (int i = 0; i < r.length; i++) r[i] = rollouts.get(i).reward;
            return r;
        }

        /** The advantages of the group under the given estimator. */
        public double[] advantages(Estimator estimator) {
            return computeAdvantages(rewards(), estimator);
        }
    }
}
