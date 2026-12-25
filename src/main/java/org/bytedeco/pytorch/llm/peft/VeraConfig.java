/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The configuration of a <b>VeRA</b> (Vector-based Random Matrix Adaptation)
 * adapter.
 *
 * <p>VeRA freezes one pair of random projections {@code A, B} shared by every
 * layer and learns only two diagonal scalings per layer:</p>
 *
 * <pre>
 *   ΔW = (λ_b ⊙ B) · (λ_d ⊙ A)
 * </pre>
 *
 * <p>The trainable parameter count per layer is {@code r + out_features},
 * far below LoRA's {@code r(in+out)} — which is why VeRA uses a much larger
 * rank (the paper's default is {@code r=256}).</p>
 */
public final class VeraConfig extends PeftConfig {

    private final int r;
    private final double alpha;
    private final double dropout;
    private final List<String> targetModules;
    private final List<String> excludeModules;
    private final boolean initWeights;
    private final double dInitial;
    private final long projectionPrngKey;
    private final boolean saveProjection;

    private VeraConfig(Builder b) {
        super(b);
        if (b.r <= 0) throw new IllegalArgumentException("r must be > 0");
        if (b.alpha <= 0) throw new IllegalArgumentException("alpha must be > 0");
        if (b.dropout < 0.0 || b.dropout > 1.0) throw new IllegalArgumentException("dropout must be in [0, 1]");
        this.r = b.r;
        this.alpha = b.alpha;
        this.dropout = b.dropout;
        this.targetModules = List.copyOf(b.targetModules);
        this.excludeModules = List.copyOf(b.excludeModules);
        this.initWeights = b.initWeights;
        this.dInitial = b.dInitial;
        this.projectionPrngKey = b.projectionPrngKey;
        this.saveProjection = b.saveProjection;
    }

    public int r() { return r; }
    public double alpha() { return alpha; }
    public double dropout() { return dropout; }
    public List<String> targetModules() { return targetModules; }
    public List<String> excludeModules() { return excludeModules; }
    public boolean initWeights() { return initWeights; }
    /** The initial value of {@code λ_d}; the paper recommends ≤ 0.1. */
    public double dInitial() { return dInitial; }
    /** The PRNG key used to initialise the shared random projections. */
    public long projectionPrngKey() { return projectionPrngKey; }
    /** Whether the shared projections are written into the checkpoint. */
    public boolean saveProjection() { return saveProjection; }

    public double scaling() { return alpha / (double) r; }

    public boolean isAllLinear() {
        return targetModules.isEmpty() || targetModules.contains("all-linear");
    }

    @Override
    public Map<String, Object> toDict() {
        Map<String, Object> m = new LinkedHashMap<>(super.toDict());
        m.put("r", r);
        m.put("lora_alpha", alpha);
        m.put("lora_dropout", dropout);
        m.put("target_modules", new ArrayList<>(targetModules));
        m.put("exclude_modules", new ArrayList<>(excludeModules));
        m.put("init_weights", initWeights);
        m.put("d_initial", dInitial);
        m.put("projection_prng_key", projectionPrngKey);
        m.put("save_projection", saveProjection);
        return m;
    }

    public static Builder builder() { return new Builder(); }

    public static final class Builder extends PeftConfig.Builder<Builder> {
        private int r = 256;
        private double alpha = 256.0;
        private double dropout = 0.0;
        private List<String> targetModules = new ArrayList<>(
                Arrays.asList("q_proj", "v_proj", "k_proj", "o_proj"));
        private List<String> excludeModules = new ArrayList<>();
        private boolean initWeights = true;
        private double dInitial = 0.1;
        private long projectionPrngKey = 0L;
        private boolean saveProjection = true;

        public Builder() { peftType(PeftType.VERA); }

        public Builder r(int v) { this.r = v; return this; }
        public Builder alpha(double v) { this.alpha = v; return this; }
        public Builder lora_alpha(double v) { return alpha(v); }
        public Builder dropout(double v) { this.dropout = v; return this; }
        public Builder lora_dropout(double v) { return dropout(v); }
        public Builder targetModules(String... v) {
            this.targetModules = v == null ? new ArrayList<>() : new ArrayList<>(Arrays.asList(v));
            return this;
        }
        public Builder targetModules(List<String> v) {
            this.targetModules = v == null ? new ArrayList<>() : new ArrayList<>(v);
            return this;
        }
        public Builder target_modules(String... v) { return targetModules(v); }
        public Builder target_modules(List<String> v) { return targetModules(v); }
        public Builder excludeModules(String... v) {
            this.excludeModules = v == null ? new ArrayList<>() : new ArrayList<>(Arrays.asList(v));
            return this;
        }
        public Builder exclude_modules(String... v) { return excludeModules(v); }
        public Builder initWeights(boolean v) { this.initWeights = v; return this; }
        public Builder init_weights(boolean v) { return initWeights(v); }
        public Builder dInitial(double v) { this.dInitial = v; return this; }
        public Builder d_initial(double v) { return dInitial(v); }
        public Builder projectionPrngKey(long v) { this.projectionPrngKey = v; return this; }
        public Builder projection_prng_key(long v) { return projectionPrngKey(v); }
        public Builder saveProjection(boolean v) { this.saveProjection = v; return this; }
        public Builder save_projection(boolean v) { return saveProjection(v); }

        @Override
        public VeraConfig build() { return new VeraConfig(this); }
    }

    /** Build a config from a parsed {@code adapter_config.json}. */
    @SuppressWarnings("unchecked")
    public static VeraConfig fromDict(Map<String, Object> d) {
        Builder b = builder();
        PeftConfig.applyBaseDict(b, d);
        if (d.get("r") instanceof Number n) b.r(n.intValue());
        if (d.get("lora_alpha") instanceof Number n) b.alpha(n.doubleValue());
        if (d.get("lora_dropout") instanceof Number n) b.dropout(n.doubleValue());
        if (d.get("target_modules") instanceof String s) b.targetModules(s);
        else if (d.get("target_modules") instanceof List<?> l) {
            List<String> names = new ArrayList<>();
            for (Object o : l) if (o != null) names.add(String.valueOf(o));
            b.targetModules(names);
        }
        if (d.get("exclude_modules") instanceof List<?> l) {
            List<String> names = new ArrayList<>();
            for (Object o : l) if (o != null) names.add(String.valueOf(o));
            b.excludeModules(names.toArray(new String[0]));
        }
        if (d.get("init_weights") instanceof Boolean v) b.initWeights(v);
        if (d.get("d_initial") instanceof Number n) b.dInitial(n.doubleValue());
        if (d.get("projection_prng_key") instanceof Number n) b.projectionPrngKey(n.longValue());
        if (d.get("save_projection") instanceof Boolean v) b.saveProjection(v);
        return b.build();
    }
}
