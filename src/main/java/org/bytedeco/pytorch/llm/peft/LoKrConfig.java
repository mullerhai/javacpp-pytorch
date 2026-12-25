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
 * The configuration of a <b>LoKr</b> (Lycoris Kronecker) adapter.
 *
 * <p>LoKr factorises the base weight's dimensions into two parts each and
 * expresses the delta as the <b>Kronecker product</b> of the resulting
 * blocks:</p>
 *
 * <pre>
 *   out_dim = out_l · out_k      in_dim = in_m · in_n
 *   ΔW = s · (W1 ⊗ W2)
 * </pre>
 *
 * <p>The parameter count is {@code out_l·in_m + out_k·in_n}, which is far
 * smaller than a rank-{@code r} LoRA's {@code r(out+in)} while the delta is
 * still <b>full rank</b>.</p>
 */
public final class LoKrConfig extends PeftConfig {

    private final int r;
    private final double alpha;
    private final double dropout;
    private final List<String> targetModules;
    private final List<String> excludeModules;
    private final boolean initWeights;
    private final boolean decomposeBoth;
    private final int decomposeFactor;

    private LoKrConfig(Builder b) {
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
        this.decomposeBoth = b.decomposeBoth;
        this.decomposeFactor = b.decomposeFactor;
    }

    public int r() { return r; }
    public double alpha() { return alpha; }
    public double dropout() { return dropout; }
    public List<String> targetModules() { return targetModules; }
    public List<String> excludeModules() { return excludeModules; }
    public boolean initWeights() { return initWeights; }
    public boolean decomposeBoth() { return decomposeBoth; }
    /** The Kronecker factorisation divisor; {@code -1} searches near √dim. */
    public int decomposeFactor() { return decomposeFactor; }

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
        m.put("decompose_both", decomposeBoth);
        m.put("decompose_factor", decomposeFactor);
        return m;
    }

    public static Builder builder() { return new Builder(); }

    public static final class Builder extends PeftConfig.Builder<Builder> {
        private int r = 8;
        private double alpha = 16.0;
        private double dropout = 0.0;
        private List<String> targetModules = new ArrayList<>(
                Arrays.asList("q_proj", "v_proj", "k_proj", "o_proj"));
        private List<String> excludeModules = new ArrayList<>();
        private boolean initWeights = true;
        private boolean decomposeBoth = false;
        private int decomposeFactor = -1;

        public Builder() { peftType(PeftType.LOKR); }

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
        public Builder decomposeBoth(boolean v) { this.decomposeBoth = v; return this; }
        public Builder decompose_both(boolean v) { return decomposeBoth(v); }
        public Builder decomposeFactor(int v) { this.decomposeFactor = v; return this; }
        public Builder decompose_factor(int v) { return decomposeFactor(v); }

        @Override
        public LoKrConfig build() { return new LoKrConfig(this); }
    }

    /** Build a config from a parsed {@code adapter_config.json}. */
    @SuppressWarnings("unchecked")
    public static LoKrConfig fromDict(Map<String, Object> d) {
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
        if (d.get("decompose_both") instanceof Boolean v) b.decomposeBoth(v);
        if (d.get("decompose_factor") instanceof Number n) b.decomposeFactor(n.intValue());
        return b.build();
    }
}
