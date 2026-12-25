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
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.peft;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The configuration of an <b>OFT</b> (Orthogonal Fine-Tuning) adapter.
 *
 * <p>OFT (Qiu et al., ICLR 2024, "Fine-Tuning Language Models with Just
 * Forward Passes") learns an <i>orthogonal</i> transformation of the weight
 * matrix instead of a low-rank update. The delta is parameterised by a
 * skew-symmetric matrix {@code Q} through the Cayley transform:</p>
 *
 * <pre>
 *   R = (I + Q)(I − Q)⁻¹,      Q = −Qᵀ
 *   ΔW = R · W₀ − W₀
 * </pre>
 *
 * <p>Because {@code R} is orthogonal by construction, the update preserves
 * the norm of the transformed activations — which is the property that makes
 * OFT stable at high learning rates, where LoRA can drift.</p>
 *
 * <p>The parameters mirror the upstream LLaMA-Factory {@code OFTArguments}:</p>
 * <ul>
 *   <li>{@code oft_rank} — the rank of the OFT update (upstream default 16)</li>
 *   <li>{@code oft_block_size} — the granularity of the orthogonality
 *       constraint; {@code 0} means "one block for the whole matrix", which
 *       is the full-matrix OFT</li>
 *   <li>{@code oft_target} — the target modules</li>
 *   <li>{@code module_dropout} — the adapter module dropout</li>
 * </ul>
 */
public final class OFTConfig extends PeftConfig {

    /** The OFT rank. */
    private final int rank;
    /** The orthogonality block size (0 = the whole matrix is one block). */
    private final int blockSize;
    /** The target modules. */
    private final List<String> targetModules;
    /** The adapter module dropout probability. */
    private final double moduleDropout;
    /** Whether the orthogonality constraint is applied after each step. */
    private final boolean useOftConstraint;
    /** The BOFT (block-diagonal OFT) scaling factor. */
    private final double coftScale;

    private OFTConfig(Builder b) {
        super(b);
        this.rank = b.rank;
        this.blockSize = b.blockSize;
        this.targetModules = List.copyOf(b.targetModules);
        this.moduleDropout = b.moduleDropout;
        this.useOftConstraint = b.useOftConstraint;
        this.coftScale = b.coftScale;
    }

    /** The OFT rank. */
    public int rank() { return rank; }
    /** The orthogonality block size (0 = one block for the whole matrix). */
    public int blockSize() { return blockSize; }
    /** The target modules. */
    public List<String> targetModules() { return targetModules; }
    /** The adapter module dropout probability. */
    public double moduleDropout() { return moduleDropout; }
    /** Whether the orthogonality constraint is applied after each step. */
    public boolean useOftConstraint() { return useOftConstraint; }
    /** The BOFT scaling factor. */
    public double coftScale() { return coftScale; }

    /** Whether the configuration targets every linear layer. */
    public boolean isAllLinear() {
        return targetModules.isEmpty() || targetModules.contains("all-linear");
    }

    @Override
    public Map<String, Object> toDict() {
        Map<String, Object> m = new LinkedHashMap<>(super.toDict());
        m.put("rank", rank);
        m.put("block_size", blockSize);
        m.put("target_modules", new ArrayList<>(targetModules));
        m.put("module_dropout", moduleDropout);
        m.put("use_oft_constraint", useOftConstraint);
        m.put("coft_scale", coftScale);
        return m;
    }

    public static Builder builder() { return new Builder(); }

    public static final class Builder extends PeftConfig.Builder<Builder> {

        private int rank = 16;
        private int blockSize = 0;
        private List<String> targetModules = new ArrayList<>();
        private double moduleDropout = 0.0;
        private boolean useOftConstraint = true;
        private double coftScale = 1.0;

        public Builder() {
            peftType(PeftType.OFT);
        }

        public Builder rank(int v) {
            if (v <= 0) throw new IllegalArgumentException("oft_rank must be > 0");
            this.rank = v;
            return this;
        }
        public Builder oft_rank(int v) { return rank(v); }

        public Builder blockSize(int v) {
            if (v < 0) throw new IllegalArgumentException("oft_block_size must be >= 0");
            this.blockSize = v;
            return this;
        }
        public Builder oft_block_size(int v) { return blockSize(v); }

        public Builder targetModules(List<String> v) {
            this.targetModules = v == null ? new ArrayList<>() : new ArrayList<>(v);
            return this;
        }
        public Builder targetModules(String... v) {
            this.targetModules = v == null ? new ArrayList<>() : new ArrayList<>(Arrays.asList(v));
            return this;
        }
        public Builder target_modules(List<String> v) { return targetModules(v); }
        public Builder target_modules(String... v) { return targetModules(v); }

        public Builder moduleDropout(double v) {
            if (v < 0.0 || v >= 1.0) {
                throw new IllegalArgumentException("module_dropout must be in [0, 1)");
            }
            this.moduleDropout = v;
            return this;
        }
        public Builder module_dropout(double v) { return moduleDropout(v); }

        public Builder useOftConstraint(boolean v) { this.useOftConstraint = v; return this; }
        public Builder use_oft_constraint(boolean v) { return useOftConstraint(v); }

        public Builder coftScale(double v) {
            if (v <= 0.0) throw new IllegalArgumentException("coft_scale must be > 0");
            this.coftScale = v;
            return this;
        }
        public Builder coft_scale(double v) { return coftScale(v); }

        @Override
        public OFTConfig build() { return new OFTConfig(this); }
    }

    /** Build a config from a parsed {@code adapter_config.json}. */
    public static OFTConfig fromDict(Map<String, Object> d) {
        Builder b = builder();
        PeftConfig.applyBaseDict(b, d);
        if (d.get("rank") instanceof Number n) b.rank(n.intValue());
        if (d.get("oft_rank") instanceof Number n) b.rank(n.intValue());
        if (d.get("block_size") instanceof Number n) b.blockSize(n.intValue());
        if (d.get("oft_block_size") instanceof Number n) b.blockSize(n.intValue());
        if (d.get("target_modules") instanceof String s) b.targetModules(s);
        else if (d.get("target_modules") instanceof List<?> l) {
            List<String> names = new ArrayList<>();
            for (Object o : l) if (o != null) names.add(String.valueOf(o));
            b.targetModules(names);
        }
        if (d.get("module_dropout") instanceof Number n) b.moduleDropout(n.doubleValue());
        if (d.get("use_oft_constraint") instanceof Boolean v) b.useOftConstraint(v);
        if (d.get("coft_scale") instanceof Number n) b.coftScale(n.doubleValue());
        return b.build();
    }
}
