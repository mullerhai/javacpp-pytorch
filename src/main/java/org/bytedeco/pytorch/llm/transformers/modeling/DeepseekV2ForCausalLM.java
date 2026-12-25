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
import org.bytedeco.pytorch.llm.transformers.configuration.DeepSeekV2Config;

import java.util.Objects;

/**
 * DeepSeek-V2 causal LM (HF {@code DeepseekV2ForCausalLM}, model_type {@code deepseek_v2}).
 *
 * <p>Architecture: MLA (multi-head latent attention, {@code kv_lora_rank}/
 * {@code q_lora_rank} + {@code qk_nope_head_dim}/{@code qk_rope_head_dim}/
 * {@code v_head_dim}) + device-limited MoE ({@code n_group}/{@code topk_group},
 * {@code routed_scaling_factor}) with shared experts ({@code n_shared_experts})
 * and dense replacement of the first {@code first_k_dense_replace} layers.</p>
 *
 * <p>Execution note (honest scope): the text tower reuses the HF-identical
 * Llama-layout backbone ({@code model.*} / {@code lm_head}) so checkpoint
 * tensors bind by name; MLA latent projections and per-layer expert weights
 * are exposed through {@link DeepSeekV2Config} accessors and the router
 * auxiliary loss, while the forward graph runs the dense SwiGLU tower until
 * the MLA/expert kernels are wired per-layer. This mirrors the pre-existing
 * {@link DeepSeekForCausalLM} contract — no silent claim of full MLA numerics.</p>
 */
public class DeepseekV2ForCausalLM extends DeepSeekForCausalLM {

    private final DeepSeekV2Config vendorConfig;

    public DeepseekV2ForCausalLM(PretrainedConfig config) {
        super(config);
        this.vendorConfig = new DeepSeekV2Config(config);
    }

    public static DeepseekV2ForCausalLM fromConfig(PretrainedConfig config) {
        return new DeepseekV2ForCausalLM(config);
    }

    public DeepSeekV2Config vendorConfig() { return vendorConfig; }
    public int kvLoraRank() { return vendorConfig.kvLoraRank(); }
    public int qLoraRank() { return vendorConfig.qLoraRank(); }
    public int qkNopeHeadDim() { return vendorConfig.qkNopeHeadDim(); }
    public int qkRopeHeadDim() { return vendorConfig.qkRopeHeadDim(); }
    public int vHeadDim() { return vendorConfig.vHeadDim(); }
    public int nGroup() { return vendorConfig.nGroup(); }
    public int topkGroup() { return vendorConfig.topkGroup(); }
    public int firstKDenseReplace() { return vendorConfig.firstKDenseReplace(); }
    public boolean isDenseLayer(int layerIdx) { return layerIdx < vendorConfig.firstKDenseReplace(); }
}
