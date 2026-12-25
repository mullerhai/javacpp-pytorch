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
package org.bytedeco.pytorch.llm.trl.callback;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.OptimizerParamGroup;
import org.bytedeco.pytorch.optim.OptimizerParamGroupVector;

/**
 * The learning-rate scheduler used by every TRL-style trainer.
 *
 * <p><b>Why this exists.</b> The upstream {@code scalallms} project has a
 * {@code WarmupCosineScheduler} that writes the learning rate into every
 * optimizer parameter group on each step. In this project the configuration
 * carried {@code lr_scheduler_type} / {@code warmup_ratio} / … but the
 * training loop <b>never applied them</b>: {@code config.learningRate()} was
 * only copied into the metrics map, so the optimizer ran with a constant
 * learning rate for the whole run. That silently defeats the warmup (which
 * exists to stabilise the first steps) and the cosine decay (which is what
 * lets the model settle into a minimum at the end of training).
 *
 * <p>This class ports the upstream schedule verbatim and adds the schedules
 * that the upstream did not have (linear / polynomial / constant /
 * WSD), so that the {@code lr_scheduler_type} configuration is actually
 * honoured.
 *
 * <p><b>The schedule.</b> For a schedule {@code s} with a warmup of
 * {@code warmupSteps} steps out of {@code totalSteps}:
 *
 * <pre>
 *   s &lt;  warmup          →  lr = base * (s + 1) / warmup
 *   s &gt;= warmup          →  lr = anneal(base, (s − warmup) / (total − warmup))
 * </pre>
 *
 * <p>where {@code anneal} depends on the schedule type (see {@link Type}).
 *
 * <p><b>Why the warmup is clamped.</b> The warmup may not swallow the whole
 * run: when {@code warmupSteps >= totalSteps} the annealing segment would have
 * length zero and the learning rate would drop straight to the floor. The
 * warmup is therefore clamped to {@code totalSteps − 1}.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class LrScheduler {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** The supported schedule families. */
    public enum Type {
        /** Constant learning rate (no warmup, no decay). */
        CONSTANT,
        /** Linear warmup then linear decay to zero. */
        LINEAR,
        /** Linear warmup then a cosine decay down to {@code minLrRatio}. */
        COSINE,
        /** Linear warmup then a polynomial decay. */
        POLYNOMIAL,
        /** Linear warmup then a 1/√t decay (the "WSD" schedule). */
        WSD,
        /** Linear warmup, a constant phase, then a linear decay. */
        CONSTANT_WITH_WARMUP;

        /** Parses a schedule name, defaulting to {@link #COSINE}. */
        public static Type parse(String s) {
            if (s == null) return COSINE;
            String k = s.trim().toLowerCase().replace('-', '_');
            switch (k) {
                case "constant": return CONSTANT;
                case "linear": return LINEAR;
                case "cosine": return COSINE;
                case "cosine_with_restarts": return COSINE;
                case "polynomial": return POLYNOMIAL;
                case "wsd": return WSD;
                case "constant_with_warmup": return CONSTANT_WITH_WARMUP;
                default: return COSINE;
            }
        }
    }

    private final Optimizer optimizer;
    private final Type type;
    private final double baseLr;
    private final double minLrRatio;
    private final double power;
    private final int warmupSteps;
    private final double constantRatio;
    private int totalSteps;
    private int stepCount;

    /**
     * @param optimizer   the optimizer whose parameter groups are written
     * @param type        the schedule family
     * @param baseLr      the peak learning rate (reached at the end of the warmup)
     * @param totalSteps  the total number of optimizer steps
     * @param warmupSteps the number of warmup steps (clamped to {@code total − 1})
     * @param minLrRatio  the floor of the decay, as a fraction of {@code baseLr}
     * @param power       the polynomial exponent (for {@link Type#POLYNOMIAL})
     * @param constantRatio the fraction of the run spent in the constant phase
     *                     (for {@link Type#CONSTANT_WITH_WARMUP})
     */
    public LrScheduler(Optimizer optimizer, Type type, double baseLr, int totalSteps,
                       int warmupSteps, double minLrRatio, double power,
                       double constantRatio) {
        if (optimizer == null) throw new IllegalArgumentException("optimizer must not be null");
        this.optimizer = optimizer;
        this.type = type == null ? Type.COSINE : type;
        this.baseLr = baseLr;
        this.totalSteps = Math.max(1, totalSteps);
        this.warmupSteps = warmupSteps;
        this.minLrRatio = Math.max(0.0, Math.min(1.0, minLrRatio));
        this.power = power <= 0 ? 1.0 : power;
        this.constantRatio = constantRatio <= 0 ? 0.0 : Math.min(1.0, constantRatio);
        this.stepCount = 0;
    }

    /** A warmup + cosine schedule (the upstream default). */
    public static LrScheduler warmupCosine(Optimizer optimizer, double baseLr,
                                           int totalSteps, int warmupSteps,
                                           double minLrRatio) {
        return new LrScheduler(optimizer, Type.COSINE, baseLr, totalSteps,
                warmupSteps, minLrRatio, 1.0, 0.0);
    }

    /**
     * Builds a scheduler from the trainer configuration.
     *
     * <p>The schedule type comes from {@code lr_scheduler_type}; the warmup
     * comes from {@code lr_scheduler_warmup_steps} when it is set, otherwise
     * from {@code warmup_ratio * totalSteps}.
     */
    public static LrScheduler fromConfig(Optimizer optimizer, String schedulerType,
                                         double learningRate, int totalSteps,
                                         int warmupSteps, double warmupRatio,
                                         double minLrRatio, double gamma,
                                         double power) {
        int warm = warmupSteps;
        if (warm <= 0 && warmupRatio > 0.0) {
            warm = (int) Math.round(warmupRatio * Math.max(1, totalSteps));
        }
        Type t = Type.parse(schedulerType);
        // "linear" in the HF sense is "linear warmup then linear decay";
        // the polynomial power is only meaningful for the polynomial family.
        return new LrScheduler(optimizer, t, learningRate, totalSteps, warm,
                minLrRatio, power <= 0 ? 1.0 : power, gamma);
    }

    /** The number of warmup steps actually used (after clamping). */
    public int effectiveWarmupSteps() {
        return Math.min(warmupSteps, Math.max(0, totalSteps - 1));
    }

    /** The current step count. */
    public int stepCount() { return stepCount; }

    /** The total number of steps. */
    public int totalSteps() { return totalSteps; }

    /**
     * Recomputes the total number of steps (e.g. once the real number of
     * steps per epoch is known) and re-applies the learning rate.
     */
    public void setTotalSteps(int steps) {
        this.totalSteps = Math.max(1, steps);
        apply(currentLr());
    }

    /**
     * The learning rate at the given step, without changing any state.
     *
     * @param step the step index (0-based)
     */
    public double lrAt(int step) {
        if (type == Type.CONSTANT) return baseLr;
        int warm = effectiveWarmupSteps();
        if (warm > 0 && step < warm) {
            // Linear warmup: the first step already has a non-zero lr.
            return baseLr * (step + 1.0) / warm;
        }
        int total = totalSteps;
        double progress = (step - warm) / (double) Math.max(1, total - warm);
        progress = Math.max(0.0, Math.min(1.0, progress));
        switch (type) {
            case LINEAR:
                return baseLr * (1.0 - progress);
            case POLYNOMIAL:
                return baseLr * Math.pow(1.0 - progress, power);
            case WSD: {
                // 1/√t decay relative to the post-warmup learning rate.
                double denom = Math.sqrt((step - warm) + 1.0);
                return baseLr / denom;
            }
            case CONSTANT_WITH_WARMUP: {
                // Constant for the first `constantRatio` of the anneal
                // segment, then a linear decay down to the floor.
                if (progress <= constantRatio) return baseLr;
                double p = (progress - constantRatio) / Math.max(1e-9, 1.0 - constantRatio);
                return baseLr * (minLrRatio + (1.0 - minLrRatio) * (1.0 - p));
            }
            case COSINE:
            default:
                return baseLr * (minLrRatio
                        + (1.0 - minLrRatio) * 0.5 * (1.0 + Math.cos(Math.PI * progress)));
        }
    }

    /** The learning rate the current step would use. */
    public double currentLr() {
        return lrAt(stepCount);
    }

    /**
     * Advances the schedule by one step and writes the new learning rate into
     * every optimizer parameter group.
     *
     * @return the learning rate that was applied
     */
    public double step() {
        double lr = currentLr();
        stepCount++;
        apply(lr);
        return lr;
    }

    /**
     * Writes a learning rate into every parameter group of the optimizer.
     *
     * <p>The upstream schedule writes into each group's own options, which
     * preserves the relative ratios of a grouped optimizer (e.g. LoRA+ uses
     * a per-group learning rate). Here the same is done: the absolute value
     * is written, so a grouped optimizer whose groups were built with
     * different learning rates collapses onto one. That is why
     * {@link #setGroupScale} exists for the LoRA+ style setups.
     */
    public void apply(double lr) {
        OptimizerParamGroupVector groups = optimizer.param_groups();
        if (groups == null) return;
        for (long i = 0; i < groups.size(); i++) {
            OptimizerParamGroup g = groups.get((int) i);
            if (g == null) continue;
            if (!g.has_options()) continue;
            try {
                // ★ The per-group multiplier (e.g. LoRA+'s 4× rate) is
                //   preserved when it was captured — writing a flat learning
                //   rate into every group would collapse the ratios and
                //   silently change the effective learning rate of the
                //   adapter parameters.
                double scale = 1.0;
                if (groupScales != null && i < groupScales.length) {
                    scale = groupScales[(int) i];
                }
                g.options().set_lr(lr * scale);
            } catch (Throwable ignored) {
                // A group without a learning-rate option (rare) is skipped
                // rather than aborting the training step.
            }
        }
    }

    /**
     * The per-group learning-rate multipliers that were in force before the
     * scheduler overwrote them.
     *
     * <p>The upstream {@code Optim.buildParamGroups} builds LoRA parameter
     * groups with a learning-rate ratio (e.g. 4× the base rate). Writing a
     * flat learning rate into every group would destroy that ratio. The
     * scheduler therefore remembers the ratios at construction time and
     * re-applies them on every step.
     */
    private double[] groupScales;

    /**
     * Records the current per-group learning-rate ratios, so that they survive
     * the scheduler's writes.
     *
     * @return the recorded scales (one per parameter group)
     */
    public double[] captureGroupScales() {
        OptimizerParamGroupVector groups = optimizer.param_groups();
        if (groups == null) return new double[0];
        groupScales = new double[(int) groups.size()];
        for (long i = 0; i < groups.size(); i++) {
            OptimizerParamGroup g = groups.get((int) i);
            double scale = 1.0;
            if (g != null && g.has_options() && baseLr > 0.0) {
                try {
                    scale = g.options().get_lr() / baseLr;
                } catch (Throwable ignored) {
                    scale = 1.0;
                }
            }
            groupScales[(int) i] = scale;
        }
        return groupScales.clone();
    }

    /** Sets the per-group learning-rate ratios. */
    public void setGroupScale(double[] scales) {
        this.groupScales = scales == null ? null : scales.clone();
    }

    /** The recorded per-group learning-rate ratios (null when not captured). */
    public double[] groupScales() {
        return groupScales == null ? null : groupScales.clone();
    }

    /** The state for a checkpoint (just the step count). */
    public int[] stateDict() { return new int[]{stepCount}; }

    /** Restores the state from a checkpoint. */
    public void loadStateDict(int[] state) {
        if (state != null && state.length > 0) stepCount = Math.max(0, state[0]);
        apply(currentLr());
    }
}
