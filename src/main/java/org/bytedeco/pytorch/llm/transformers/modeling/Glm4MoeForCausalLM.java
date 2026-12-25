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
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.Objects;

/**
 * GLM-4-MoE causal LM (HF {@code Glm4MoeForCausalLM}, model_type
 * {@code glm4_moe} / {@code glm4_moe_lite}).
 *
 * <p>Extends the GLM-4 dense tower with MoE metadata from
 * {@code config.json}: {@code n_routed_experts}, {@code moe_intermediate_size},
 * shared experts ({@code n_shared_experts}), group-limited routing
 * ({@code n_group}/{@code topk_group}) and {@code routed_scaling_factor}.
 * A diagnostic top-level router ({@code gate}) backs
 * {@link #routerAuxLoss(Tensor)} for load-balancing loss logging; per-layer
 * expert execution follows the same documented scope as
 * {@link DeepseekV3ForCausalLM} (dense GLM tower forward).</p>
 */
public class Glm4MoeForCausalLM extends Glm4ForCausalLM {

    private final int nRoutedExperts;
    private final int moeIntermediateSize;
    private final int nSharedExperts;
    private final double routedScalingFactor;
    private final LinearImpl gate;

    public Glm4MoeForCausalLM(PretrainedConfig config) {
        super(config);
        this.nRoutedExperts = Math.max(1, intExtra(config, "n_routed_experts",
                config.numLocalExperts() > 0 ? config.numLocalExperts() : 1));
        this.moeIntermediateSize = intExtra(config, "moe_intermediate_size", config.intermediateSize());
        this.nSharedExperts = intExtra(config, "n_shared_experts", 0);
        this.routedScalingFactor = doubleExtra(config, "routed_scaling_factor", 1.0);
        this.gate = register_module("gate",
                new LinearImpl(new LinearOptions(config.hiddenSize(), nRoutedExperts).bias(false)));
    }

    public static Glm4MoeForCausalLM fromConfig(PretrainedConfig config) {
        return new Glm4MoeForCausalLM(config);
    }

    public int nRoutedExperts() { return nRoutedExperts; }
    public int moeIntermediateSize() { return moeIntermediateSize; }
    public int nSharedExperts() { return nSharedExperts; }
    public double routedScalingFactor() { return routedScalingFactor; }
    public int numExpertsPerTok() {
        int k = config().numExpertsPerTok();
        return k > 0 ? k : intExtra(config(), "num_experts_per_tok", 1);
    }
    public LinearImpl router() { return gate; }

    /** Router load-balancing diagnostic (variance proxy), as in DeepSeek. */
    public Tensor routerAuxLoss(Tensor hiddenStates) {
        Tensor logits = gate.forward(hiddenStates);
        Tensor probs = logits.softmax(-1);
        Tensor mean = probs.mean(0L, 1L);
        Tensor balanced = probs.sub(mean);
        return balanced.mul(balanced).mean(0L, 1L).sum();
    }

    static int intExtra(PretrainedConfig c, String k, int fb) {
        Object v = c.extra().get(k);
        if (v instanceof Number n) return n.intValue();
        if (v != null) try { return Integer.parseInt(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fb;
    }
    static double doubleExtra(PretrainedConfig c, String k, double fb) {
        Object v = c.extra().get(k);
        if (v instanceof Number n) return n.doubleValue();
        if (v != null) try { return Double.parseDouble(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fb;
    }
}
