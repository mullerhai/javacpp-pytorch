/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

/** Mirror of TRL 0.11 {@code FixedKLController}: constant KL coefficient. */
public final class FixedKLController {
    public double value;

    public FixedKLController(double initKlCoef) {
        this.value = initKlCoef;
    }

    public void update(double current, int nSteps) {
        // fixed: no-op
    }
}
