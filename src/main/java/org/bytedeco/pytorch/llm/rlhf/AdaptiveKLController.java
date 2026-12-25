/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

/**
 * Mirror of TRL 0.11 {@code AdaptiveKLController} (Ziegler et al.):
 * <pre>
 *   proportional_error = clip(current / target - 1, -0.2, 0.2)
 *   value *= 1 + proportional_error * n_steps / horizon
 * </pre>
 */
public final class AdaptiveKLController {
    public double value;
    public final double target;
    public final double horizon;

    public AdaptiveKLController(double initKlCoef, double target, double horizon) {
        this.value = initKlCoef;
        this.target = target;
        this.horizon = horizon;
    }

    public void update(double current, double nSteps) {
        double proportionalError = current / target - 1.0;
        proportionalError = Math.max(-0.2, Math.min(0.2, proportionalError));
        double mult = 1.0 + proportionalError * nSteps / horizon;
        this.value *= mult;
    }

    public void update(double current, int nSteps) {
        update(current, (double) nSteps);
    }
}
