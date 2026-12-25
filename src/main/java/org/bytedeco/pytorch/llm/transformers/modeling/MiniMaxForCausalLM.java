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
import org.bytedeco.pytorch.llm.transformers.configuration.MiniMaxConfig;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.Objects;

/**
 * MiniMax (Text-01 / M2 family) causal LM (HF {@code MiniMaxForCausalLM},
 * model_type {@code minimax}).
 *
 * <p>Typed by {@link MiniMaxConfig}: hybrid full/linear attention layer types
 * ({@code layer_types}), MoE routing ({@code num_local_experts},
 * {@code num_experts_per_tok}, shared experts), and per-block scaling factors
 * ({@code *_alpha_factor}/{@code *_beta_factor}). The forward graph runs the
 * HF-identical Llama-layout tower (inherited); linear-attention layers and
 * expert execution are metadata/config-driven until their kernels are wired
 * per-layer — see {@link DeepseekV3ForCausalLM} for the scope contract.</p>
 */
public class MiniMaxForCausalLM extends LlamaForCausalLM {

    private final MiniMaxConfig vendorConfig;
    private final LinearImpl gate;

    public MiniMaxForCausalLM(PretrainedConfig config) {
        super(config);
        this.vendorConfig = new MiniMaxConfig(config);
        int experts = Math.max(1, vendorConfig.numLocalExperts());
        this.gate = register_module("gate",
                new LinearImpl(new LinearOptions(config.hiddenSize(), experts).bias(false)));
    }

    public static MiniMaxForCausalLM fromConfig(PretrainedConfig config) {
        return new MiniMaxForCausalLM(config);
    }

    public MiniMaxConfig vendorConfig() { return vendorConfig; }
    public java.util.List<String> layerTypes() { return vendorConfig.layerTypes(); }
    public boolean isLinearAttentionLayer(int layerIdx) {
        java.util.List<String> lt = vendorConfig.layerTypes();
        return layerIdx >= 0 && layerIdx < lt.size() && lt.get(layerIdx).contains("linear");
    }
    public LinearImpl router() { return gate; }
    public double routerAuxLossCoef() { return vendorConfig.routerAuxLossCoef(); }

    /** Router load-balancing diagnostic (variance proxy). */
    public Tensor routerAuxLoss(Tensor hiddenStates) {
        Tensor probs = gate.forward(hiddenStates).softmax(-1);
        Tensor mean = probs.mean(0L, 1L);
        Tensor balanced = probs.sub(mean);
        return balanced.mul(balanced).mean(0L, 1L).sum();
    }
}
