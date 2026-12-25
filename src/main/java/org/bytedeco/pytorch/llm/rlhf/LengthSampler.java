/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

import java.util.Random;

/**
 * Mirror of TRL 0.11 {@code trl.core.LengthSampler}: uniform integer in
 * {@code [minValue, maxValue)} (Python {@code np.random.choice(range(min, max))}).
 */
public final class LengthSampler {
    private final int minValue;
    private final int maxValue;
    private final Random random;

    public LengthSampler(int minValue, int maxValue) {
        this(minValue, maxValue, 42L);
    }

    public LengthSampler(int minValue, int maxValue, long seed) {
        if (maxValue <= minValue) throw new IllegalArgumentException("maxValue must be > minValue");
        this.minValue = minValue;
        this.maxValue = maxValue;
        this.random = new Random(seed);
    }

    public synchronized int sample() {
        return minValue + random.nextInt(maxValue - minValue);
    }

    /** Python-style {@code __call__} alias. */
    public int call() { return sample(); }

    public int minValue() { return minValue; }
    public int maxValue() { return maxValue; }
}
