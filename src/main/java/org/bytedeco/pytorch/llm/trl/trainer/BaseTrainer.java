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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl.trainer;
import org.bytedeco.pytorch.llm.trl.callback.TrainerCallback;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.trl.config.TrainerConfig;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.clip_grad_norm_;

/**
 * Shared training loop utilities for TRL-style LLM trainers (HF TRL-inspired).
 *
 * <p>Handles gradient accumulation, grad clipping, step counters, and callbacks.
 * Subclasses implement a single {@link #computeLoss} (and optionally generation).
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public abstract class BaseTrainer implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    protected final TrainerConfig config;
    protected final Optimizer optimizer;
    protected final List<TrainerCallback> callbacks = new ArrayList<>();

    /**
     * The in-training guard rails (the preflight gate + the health
     * monitor). It is optional: a trainer that does not set it simply runs
     * unguarded.
     */
    protected org.bytedeco.pytorch.llm.enterprise.TrainingGuardrails guardrails;

    private int globalStep;
    private int microStep;
    protected volatile boolean training;
    private volatile boolean closed;
    private double runningLoss;
    private int runningLossCount;
    private boolean tokenWeightedPhase;
    private final java.util.List<Tensor> pendingTokenLosses = new java.util.ArrayList<>();
    private long pendingTokenCount;

    // Performance metrics
    private long totalForwardTimeMs;
    private long totalBackwardTimeMs;
    private long totalOptimizerTimeMs;
    private int totalBatchesProcessed;

    protected BaseTrainer(TrainerConfig config, Optimizer optimizer) {
        this.config = Objects.requireNonNull(config, "config");
        this.optimizer = Objects.requireNonNull(optimizer, "optimizer");
    }

    /**
     * The learning-rate scheduler (null when the trainer runs with a constant
     * learning rate).
     *
     * <p>It is created lazily by {@link #lrScheduler()} on the first call,
     * so that the total step count can be corrected by
     * {@link #setTotalSteps(int)} once the real number of steps per epoch is
     * known.</p>
     */
    private org.bytedeco.pytorch.llm.trl.callback.LrScheduler lrScheduler;

    /**
     * The learning-rate scheduler of this trainer.
     *
     * <p><b>Why this matters.</b> The configuration carries a learning rate,
     * a schedule type and a warmup, but until now the training loop never
     * applied them: {@code config.learningRate()} was only copied into the
     * metrics map, so the optimizer ran at a constant learning rate for the
     * whole run. The warmup exists to stabilise the first steps and the
     * cosine decay is what lets the model settle into a minimum at the end —
     * without them a long run frequently diverges or oscillates.</p>
     */
    public org.bytedeco.pytorch.llm.trl.callback.LrScheduler lrScheduler() {
        if (lrScheduler == null) {
            int total = Math.max(1, config.maxSteps() > 0
                    ? config.maxSteps()
                    : config.numTrainEpochs() * 100);
            lrScheduler = org.bytedeco.pytorch.llm.trl.callback.LrScheduler.fromConfig(
                    optimizer,
                    config.lrSchedulerType(),
                    config.learningRate(),
                    total,
                    config.lrSchedulerWarmupSteps(),
                    config.warmupRatio(),
                    // The floor of the decay. A cosine schedule that decays
                    // all the way to zero leaves the policy unable to
                    // escape a sharp minimum at the end of training.
                    config.lrSchedulerLinear() ? 0.0 : 0.1,
                    config.lrSchedulerGamma(),
                    config.lrSchedulerPower());
            // Remember the per-group learning-rate ratios (LoRA+ style
            // grouped optimizers) before the first write.
            lrScheduler.captureGroupScales();
        }
        return lrScheduler;
    }

    /**
     * Corrects the total number of steps of the learning-rate schedule.
     *
     * <p>The number of optimizer steps per epoch is usually only known after
     * the data loader has been built. Without this correction the annealing
     * segment of the cosine schedule would be advanced at the wrong rate.</p>
     */
    public void setTotalSteps(int totalSteps) {
        lrScheduler().setTotalSteps(totalSteps);
    }

    /** Installs a learning-rate scheduler (replacing the automatic one). */
    public BaseTrainer lrScheduler(org.bytedeco.pytorch.llm.trl.callback.LrScheduler s) {
        this.lrScheduler = s;
        return this;
    }

    public TrainerConfig config() { return config; }
    public Optimizer optimizer() { return optimizer; }
    public int globalStep() { return globalStep; }
    public boolean isTraining() { return training; }

    /**
     * Installs the guard rails.
     */
    public BaseTrainer guardrails(org.bytedeco.pytorch.llm.enterprise.TrainingGuardrails g) {
        this.guardrails = g;
        return this;
    }

    /** The installed guard rails (null when the trainer runs unguarded). */
    public org.bytedeco.pytorch.llm.enterprise.TrainingGuardrails guardrails() {
        return guardrails;
    }

    /**
     * The reward observed in this batch, for the health monitor.
     *
     * <p>The default returns NaN (not measured). The RL trainers override
     * it so that the entropy-collapse and the length-exploitation
     * detectors can fire.</p>
     */
    protected double observedReward(Map<String, Tensor> batch) { return Double.NaN; }

    /**
     * The policy entropy observed in this batch (NaN when not measured).
     */
    protected double observedEntropy(Map<String, Tensor> batch) { return Double.NaN; }

    /**
     * The mean response length observed in this batch (NaN when not
     * measured).
     */
    protected double observedResponseLength(Map<String, Tensor> batch) { return Double.NaN; }

//    public String algorithm()
    public BaseTrainer addCallback(TrainerCallback cb) {
        if (cb != null) {
            callbacks.add(cb);
        }
        return this;
    }

    /**
     * Parameters used for gradient clipping. Subclasses that wrap PEFT / only
     * train adapters should override this.
     */
    protected abstract TensorVector trainableParameters();

    /**
     * Whether gradient accumulation normalises by the total number of
     * supervised tokens in the window (HF Trainer + model_accepts_loss_kwargs
     * path: num_items_in_batch). Default false = per-micro-batch mean / K.
     */
    protected boolean tokenWeightedAccumulation() { return false; }

    /** Supervised token count of one micro-batch: labels[...,1:] != ignore. */
    protected long lossTokenCount(Map<String, Tensor> batch) { return 1L; }

    protected boolean inTokenWeightedPhase() { return tokenWeightedPhase; }

    /**
     * Compute scalar loss for one micro-batch. Gradients should flow through
     * the returned tensor; do not call {@code backward} here.
     */
    public abstract Tensor computeLoss(Map<String, Tensor> batch);

    /**
     * One optimizer micro-step with gradient accumulation.
     *
     * @return detached scalar loss value for this micro-batch
     */
    public double trainingStep(Map<String, Tensor> batch) {
        Objects.requireNonNull(batch, "batch");
        if (closed) throw new IllegalStateException("Trainer is closed");
        if (!training) {
            train();
        }

        int accum = Math.max(1, config.gradientAccumulationSteps());
        boolean tokenMode = tokenWeightedAccumulation() && accum > 1;
        long stepTokens = tokenMode ? Math.max(1L, lossTokenCount(batch)) : 1L;

        long fwdStart = System.currentTimeMillis();
        tokenWeightedPhase = tokenMode;
        Tensor loss;
        try {
            loss = computeLoss(batch);
        } finally {
            tokenWeightedPhase = false;
        }
        long fwdEnd = System.currentTimeMillis();
        totalForwardTimeMs += (fwdEnd - fwdStart);

        // HF semantics (transformers Trainer.training_step):
        //  - model_accepts_loss_kwargs: loss already normalised by
        //    num_items_in_batch over the WHOLE accumulation window, and
        //    training_step returns sum_i(loss_i) without dividing by K.
        //    The graph for every micro-batch in the window must therefore
        //    be retained until the token total is known; backward runs once
        //    on sum_i(sumCE_i)/totalTokens.
        //  - otherwise: loss/K per micro-batch, backward per micro-batch.
        double lossValue;
        double windowLossValue = Double.NaN;
        if (tokenMode) {
            // loss is the per-token CE *sum* for this micro-batch.
            pendingTokenLosses.add(loss);
            pendingTokenCount += stepTokens;
            lossValue = loss.item_double() / (double) stepTokens;
        } else {
            Tensor scaled = accum > 1
                    ? loss.div(new org.bytedeco.pytorch.Scalar((double) accum))
                    : loss;
            long bwdStart = System.currentTimeMillis();
            scaled.backward();
            long bwdEnd = System.currentTimeMillis();
            totalBackwardTimeMs += (bwdEnd - bwdStart);
            lossValue = loss.item_double();
        }

        microStep++;

        if (!tokenMode) {
            runningLoss += lossValue;
            runningLossCount++;
        }

        if (microStep % accum == 0) {
            long optStart = System.currentTimeMillis();
            if (tokenMode) {
                long bwdStart = System.currentTimeMillis();
                Tensor totalLoss = null;
                for (Tensor t : pendingTokenLosses) {
                    totalLoss = totalLoss == null ? t : totalLoss.add(t);
                }
                totalLoss = totalLoss.div(new org.bytedeco.pytorch.Scalar((double) pendingTokenCount));
                totalLoss.backward();
                windowLossValue = totalLoss.item_double();
                pendingTokenLosses.clear();
                pendingTokenCount = 0L;
                long bwdEnd = System.currentTimeMillis();
                totalBackwardTimeMs += (bwdEnd - bwdStart);
                // Logged loss = one window value per optimizer step.
                runningLoss += windowLossValue;
                runningLossCount++;
            } else {
                windowLossValue = lossValue;
            }
            if (config.maxGradNorm() > 0.0) {
                TensorVector params = trainableParameters();
                if (params != null && params.size() > 0) {
                    clip_grad_norm_(params, config.maxGradNorm());
                }
            }
            optimizer.step();
            optimizer.zero_grad();
            double appliedLr = lrScheduler().step();
            long optEnd = System.currentTimeMillis();
            totalOptimizerTimeMs += (optEnd - optStart);

            globalStep++;
            totalBatchesProcessed++;

            if (guardrails != null) {
                guardrails.observe(globalStep, windowLossValue,
                        observedReward(batch), observedEntropy(batch),
                        observedResponseLength(batch), Double.NaN, Double.NaN);
                if (guardrails.halted()) {
                    throw new TrainingHaltedException(guardrails.haltReason(),
                            guardrails.haltStep());
                }
            }

            Map<String, Double> metrics = new LinkedHashMap<>();
            // HF _inner_training_loop: _tr_loss accumulates the (already
            // window-normalised) loss returned by training_step, and the
            // logged loss is _tr_loss / steps_since_last_log. With
            // logging_steps=1 that is exactly this window's loss. The old
            // code reported only the LAST micro-batch's loss here.
            metrics.put("loss", windowLossValue);
            metrics.put("lr", appliedLr);
            metrics.put("fwd_time_ms", (double) (fwdEnd - fwdStart));
            metrics.put("opt_time_ms", (double) (optEnd - optStart));
            fireStepEnd(metrics);

            if (config.loggingSteps() > 0 && globalStep % config.loggingSteps() == 0) {
                double avg = runningLossCount > 0 ? runningLoss / runningLossCount : windowLossValue;
                metrics.put("loss_avg", avg);
                fireLog(metrics);
                runningLoss = 0.0;
                runningLossCount = 0;
            }
        }
        return lossValue;
    }

    /**
     * Run up to {@code config.maxSteps()} optimizer steps, pulling batches from
     * the given supplier. Stops early if the supplier returns {@code null}.
     */
    public void train(BatchSupplier supplier) {
        Objects.requireNonNull(supplier, "supplier");
        train();
        fireTrainBegin();
        int target = Math.max(1, config.maxSteps());
        while (globalStep < target) {
            Map<String, Tensor> batch = supplier.next();
            if (batch == null) {
                break;
            }
            trainingStep(batch);
        }
        fireTrainEnd();
    }

    public void train() {
        training = true;
        optimizer.zero_grad();
    }

    public void eval() {
        training = false;
    }

    protected void fireTrainBegin() {
        for (TrainerCallback cb : callbacks) {
            cb.onTrainBegin(this);
        }
    }

    protected void fireTrainEnd() {
        for (TrainerCallback cb : callbacks) {
            cb.onTrainEnd(this);
        }
    }

    protected void fireStepEnd(Map<String, Double> metrics) {
        Map<String, Double> view = Collections.unmodifiableMap(metrics);
        for (TrainerCallback cb : callbacks) {
            cb.onStepEnd(this, globalStep, view);
        }
    }

    protected void fireLog(Map<String, Double> metrics) {
        Map<String, Double> view = Collections.unmodifiableMap(metrics);
        for (TrainerCallback cb : callbacks) {
            cb.onLog(this, globalStep, view);
        }
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;

        // Fire end callbacks
        fireTrainEnd();

        // Clear callbacks
        callbacks.clear();

        System.out.printf(
                "[BaseTrainer] Closed: globalStep=%d, batches=%d, " +
                "fwdTime=%.2fs, bwdTime=%.2fs, optTime=%.2fs%n",
                globalStep, totalBatchesProcessed,
                totalForwardTimeMs / 1000.0,
                totalBackwardTimeMs / 1000.0,
                totalOptimizerTimeMs / 1000.0);
    }

    /**
     * Check if trainer is closed.
     */
    public boolean isClosed() { return closed; }

    /** Supplies preference / SFT / RLHF micro-batches as named tensors. */
    @FunctionalInterface
    public interface BatchSupplier {
        /**
         * @return next batch map, or {@code null} when the epoch/dataset is exhausted
         */
        Map<String, Tensor> next();
    }
}
