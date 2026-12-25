/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
 * or as published in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.configuration;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;


/** HF {@code Glm4MoeConfig} (model_types {@code glm4_moe} / {@code glm4_moe_lite}). */
public final class Glm4MoeConfig extends Config {
    public static final String MODEL_TYPE = "glm4_moe";
    public Glm4MoeConfig(PretrainedConfig base) { super(base); }
    public int moeIntermediateSize() { return intKey("moe_intermediate_size", base().intermediateSize()); }
    public int nRoutedExperts() { return intKey("n_routed_experts", base().numLocalExperts()); }
    public int nSharedExperts() { return intKey("n_shared_experts", 0); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", base().numExpertsPerTok()); }
    public int nGroup() { return intKey("n_group", 1); }
    public int topkGroup() { return intKey("topk_group", 1); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 1.0); }
    public boolean normTopkProb() { Object v = base().extra().get("norm_topk_prob"); return v instanceof Boolean b ? b : true; }
    private int intKey(String k, int fb) { Object v = base().extra().get(k); return v instanceof Number n ? n.intValue() : fb; }
    private double doubleKey(String k, double fb) { Object v = base().extra().get(k); return v instanceof Number n ? n.doubleValue() : fb; }
    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return Glm4MoeConfig.class; }
}
