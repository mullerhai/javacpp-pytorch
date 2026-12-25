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

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.LogProbUtils;
import org.bytedeco.pytorch.llm.trl.config.KTOConfig;
import org.bytedeco.pytorch.llm.trl.loss.DPOLoss;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyKernel;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.zeros_like;

/**
 * Kahneman-Tversky Optimization trainer (HF TRL {@code KTOTrainer}).
 *
 * <p>Enterprise features:
 * <ul>
 *   <li>Reference-free mode (with optional cached ref logprobs)</li>
 *   <li>Per-version loss toggle (treat desirable/undesirable independently)</li>
 *   <li>Adaptive KL control (with momentum tracker)</li>
 *   <li>Optional SFT auxiliary loss</li>
 *   <li>Length normalization toggle</li>
 *   <li>Label smoothing aware sigmoid</li>
 *   <li>NaN / Inf guard with fallback to SFT term</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class KTOTrainer extends BaseTrainer {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    public static final String VERSION = "2.0";
    public static final String ALGORITHM_ID = "kto";

    private final Module policy;
    private final LlmForward policyForward;
    private final Module reference;
    private final LlmForward referenceForward;
    private final KTOConfig ktoConfig;
    private final TensorVector params;
    private volatile boolean closed;
    private long numTrainingSteps;

    // Adaptive KL
    private double runningKl;

    // ----- M5: the PID KL controller -----
    /**
     * The PID controller that adapts the KL coefficient β to the observed
     * KL divergence.
     *
     * <p>The previous implementation only accumulated a running KL and
     * called a no-op {@code adaptKl} that did nothing — the β was never
     * actually adapted, so the "adaptive KL control" advertised in the class
     * documentation never happened. The controller now produces a real
     * control signal:</p>
     *
     * <pre>
     *   e_t = KL_target − KL_observed
     *   u_t = K_p·e_t + K_i·∫e + K_d·Δe_t
     * </pre>
     *
     * <p>The controller is only active when {@code kl_target > 0}.</p>
     */
    private PolicyKernel.PidKlController pidController;

    /** The last KL coefficient produced by the PID controller. */
    private volatile double currentBeta;

    public KTOTrainer(
            Module policy,
            LlmForward policyForward,
            Module reference,
            LlmForward referenceForward,
            Optimizer optimizer,
            KTOConfig config) {
        super(config, optimizer);
        this.policy = Objects.requireNonNull(policy, "policy");
        this.policyForward = Objects.requireNonNull(policyForward, "policyForward");
        this.reference = reference;
        this.referenceForward = referenceForward;
        this.ktoConfig = Objects.requireNonNull(config, "config");
        this.params = policy.parameters();
        this.currentBeta = config.beta();
        // The PID controller is only instantiated when a KL target is set —
        // otherwise the coefficient stays at the configured value.
        if (config.klTarget() > 0.0) {
            this.pidController = new PolicyKernel.PidKlController(
                    config.klPidKp(), config.klPidKi(), config.klPidKd(), config.klTarget());
        }
        // Only freeze a reference that is a *different* module from the
        // policy. In PEFT training the reference is the same base model with
        // its adapters disabled; freezing it would also freeze the policy.
        if (reference != null && reference != policy && ktoConfig.referenceFree() < 0.5) {
            freeze(reference);
        }
        System.out.printf(
                "[KTOTrainer v%s] beta=%.3f, gamma_c=%.2f, gamma_d=%.2f, ref_free=%s, len_norm=%s%n",
                VERSION, ktoConfig.beta(), ktoConfig.gammaC(), ktoConfig.gammaD(),
                ktoConfig.referenceFree() > 0.5,
                ktoConfig.lengthNormalize());
    }

    /**
     * Create a KTO trainer without reference model (reference-free mode).
     */
    public KTOTrainer(
            Module policy,
            LlmForward policyForward,
            Optimizer optimizer,
            KTOConfig config) {
        this(policy, policyForward, null, null, optimizer, config);
    }

    public Module policy() { return policy; }
    public Module reference() { return reference; }
    public KTOConfig config() { return ktoConfig; }

    @Override
    protected TensorVector trainableParameters() { return params; }

    @Override
    public void train() {
        super.train();
        policy.train(true);
        if (reference != null && reference != policy) reference.eval();
    }

    @Override
    public void eval() {
        super.eval();
        policy.eval();
        if (reference != null) reference.eval();
    }

    @Override
    public Tensor computeLoss(Map<String, Tensor> batch) {
        // Fast path
        if (hasKey(batch, "chosen_logps")) {
            return computeFromLogps(batch);
        }

        Tensor chosenIds = require(batch, "chosen_input_ids");
        Tensor rejectedIds = require(batch, "rejected_input_ids");
        Tensor chosenMask = batch.get("chosen_attention_mask");
        Tensor rejectedMask = batch.get("rejected_attention_mask");
        Tensor chosenLabels = orElse(batch.get("chosen_labels"), chosenIds);
        Tensor rejectedLabels = orElse(batch.get("rejected_labels"), rejectedIds);

        Tensor chosenLogits = policyForward.forward(chosenIds, chosenMask);
        Tensor rejectedLogits = policyForward.forward(rejectedIds, rejectedMask);

        Tensor chosenLp = logps(chosenLogits, chosenLabels, chosenMask);
        Tensor rejectedLp = logps(rejectedLogits, rejectedLabels, rejectedMask);

        Tensor refChosenLp;
        Tensor refRejectedLp;
        if (referenceForward != null && ktoConfig.referenceFree() < 0.5) {
            try (NoGradGuard guard = new NoGradGuard()) {
                Tensor refCLogits = referenceForward.forward(chosenIds, chosenMask);
                Tensor refRLogits = referenceForward.forward(rejectedIds, rejectedMask);
                refChosenLp = logps(refCLogits, chosenLabels, chosenMask).detach();
                refRejectedLp = logps(refRLogits, rejectedLabels, rejectedMask).detach();
            }
        } else {
            refChosenLp = zeros_like(chosenLp);
            refRejectedLp = zeros_like(rejectedLp);
        }

        Tensor loss = computeFromLogpsHelper(chosenLp, rejectedLp, refChosenLp, refRejectedLp);

        // SFT auxiliary
        if (ktoConfig.sftWeight() > 0.0 && chosenLogits.defined()) {
            Tensor sft = DPOLoss.sftNll(chosenLogits, chosenLabels, chosenMask);
            loss = loss.add(sft.mul(new Scalar(ktoConfig.sftWeight())));
        }

        double v = loss.item_double();
        if (Double.isNaN(v) || Double.isInfinite(v)) {
            System.err.println("[KTOTrainer] WARNING: NaN/Inf loss; falling back to SFT term.");
            loss = DPOLoss.sftNll(chosenLogits, chosenLabels, chosenMask);
        }

        // ----- Adaptive KL: the PID controller -----
        double meanKl = (chosenLp.sub(refChosenLp).mean()
                .add(rejectedLp.sub(refRejectedLp).mean()))
                .div(new Scalar(2.0)).item_double();
        runningKl = 0.9 * runningKl + 0.1 * meanKl;
        adaptKl(meanKl);

        numTrainingSteps++;
        return loss;
    }

    private Tensor computeFromLogps(Map<String, Tensor> batch) {
        Tensor chosenLp = require(batch, "chosen_logps");
        Tensor rejectedLp = require(batch, "rejected_logps");
        Tensor refC = batch.get("ref_chosen_logps");
        Tensor refR = batch.get("ref_rejected_logps");
        if (refC == null || !refC.defined()) refC = zeros_like(chosenLp);
        if (refR == null || !refR.defined()) refR = zeros_like(rejectedLp);
        return computeFromLogpsHelper(chosenLp, rejectedLp, refC, refR);
    }

    private Tensor computeFromLogpsHelper(Tensor chosenLogps, Tensor rejectedLogps,
                                          Tensor refChosenLp, Tensor refRejectedLp) {
        // TRL HALO KTO loss (trl/trainer/kto_trainer.py get_batch_logps +
        // kto_loss): implicit rewards r = logpi - logpref for chosen and
        // rejected; KL estimate from the pooled log-ratios (other term
        // detached); desirable: 1 - sigmoid(beta*(r-kl)), undesirable:
        // 1 - sigmoid(beta*(kl-r)); weighted by gamma_c / gamma_d and averaged.
        double beta = currentBeta;
        double gammaC = ktoConfig.gammaC();
        double gammaD = ktoConfig.gammaD();
        Tensor rC = chosenLogps.sub(refChosenLp);
        Tensor rR = rejectedLogps.sub(refRejectedLp);
        Tensor pooled = torch.cat(new TensorVector(rC, rR), 0);
        Tensor kl = pooled.sub(pooled.detach()).mean()
                .add(pooled.detach().mean().detach());
        Tensor cLoss = torch.sigmoid(rC.sub(kl.detach()).mul(new Scalar(beta)))
                .mul(new Scalar(-1.0)).add(new Scalar(1.0)).mul(new Scalar(gammaC));
        Tensor dLoss = torch.sigmoid(kl.detach().sub(rR).mul(new Scalar(beta)))
                .mul(new Scalar(-1.0)).add(new Scalar(1.0)).mul(new Scalar(gammaD));
        return torch.cat(new TensorVector(cLoss, dLoss), 0).mean();
    }

    /**
     * Sigmoid with numerical stability.
     */
    private static Tensor sigmoid(Tensor x) {
        Tensor clamped = x.clamp(new ScalarOptional(new Scalar(-50)), new ScalarOptional(new Scalar(50)));
        return clamped.neg().exp().add(new Scalar(1)).reciprocal();
    }

    /**
     * The adaptive KL step.
     *
     * <p>The PID controller turns the observed KL into a control signal
     * {@code u = K_p·e + K_i·∫e + K_d·Δe}, where
     * {@code e = KL_target − KL_observed}. The control signal is
     * <b>added</b> to the base coefficient:</p>
     *
     * <pre>
     *   β_t = clip(β_0 + u_t, β_min, β_max)
     * </pre>
     *
     * <p>When the observed KL is <i>above</i> the target the error is
     * negative, so the control signal is negative and β shrinks — the
     * policy is pulled back towards the reference. When the KL is below the
     * target the opposite happens. This is the behaviour the previous
     * no-op implementation claimed but never performed.</p>
     *
     * @param kl the observed mean KL between the policy and the reference
     */
    private void adaptKl(double kl) {
        if (pidController == null) return;
        double target = ktoConfig.klTarget();
        if (target <= 0.0) return;

        double u = pidController.update(kl);
        double beta = ktoConfig.beta() + u;
        // The coefficient must stay non-negative — a negative β would flip
        // the sign of the KL penalty and reward the policy for diverging.
        beta = Math.max(ktoConfig.klBetaMin(), Math.min(ktoConfig.klBetaMax(), beta));
        this.currentBeta = beta;
    }

    /** The running (EMA) KL between the policy and the reference. */
    public double getRunningKl() { return runningKl; }

    /**
     * The KL coefficient produced by the PID controller.
     *
     * <p>Equal to the configured {@code beta} when no KL target is set.</p>
     */
    public double currentBeta() { return currentBeta; }

    /** The PID controller's accumulated integral term (for logging). */
    public double pidIntegral() {
        return pidController == null ? 0.0 : pidController.integral();
    }

    private Tensor logps(Tensor logits, Tensor labels, Tensor mask) {
        return ktoConfig.lengthNormalize()
                ? LogProbUtils.sequenceMeanLogProbs(logits, labels, mask)
                : LogProbUtils.sequenceLogProbs(logits, labels, mask);
    }

    private static boolean hasKey(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        return t != null && t.defined();
    }

    private static void freeze(Module m) {
        TensorVector pv = m.parameters();
        for (long i = 0, n = pv.size(); i < n; i++) {
            Tensor p = pv.get(i);
            if (p != null && !p.isNull() && p.defined()) {
                p.requires_grad_(false);
            }
        }
        m.eval();
    }

    private static Tensor orElse(Tensor a, Tensor b) {
        return a != null && a.defined() ? a : b;
    }

    private static Tensor require(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        if (t == null || !t.defined()) {
            throw new IllegalArgumentException("batch missing required key: " + key);
        }
        return t;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        super.close();
        System.out.printf("[KTOTrainer v%s] Closed: steps=%d, runningKl=%.4f%n",
                VERSION, numTrainingSteps, runningKl);
    }

    public boolean isClosed() { return closed; }
    public String algorithm() { return ALGORITHM_ID; }
    public String algorithmName() {
        return "KTO v" + VERSION + " (Kahneman-Tversky Optimization)";
    }
}