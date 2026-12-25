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

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.configuration.KimiConfig;

import java.util.Objects;

/**
 * Kimi (Moonshot) text causal LM — Kimi K2/K2.5 text tower
 * (model_types {@code kimi_k25} text / {@code kimi_linear}).
 *
 * <p>Kimi's language tower is DeepSeek-V3-family MLA + fine-grained MoE
 * (typed by {@link KimiConfig}: {@code kv_lora_rank}, {@code q_lora_rank},
 * {@code qk_nope_head_dim}/{@code qk_rope_head_dim}, grouped top-k routing,
 * shared experts, {@code first_k_dense_replace}). It therefore extends
 * {@link DeepseekV3ForCausalLM} and inherits its execution scope; the vision
 * tower of Kimi-VL checkpoints stays in the multimodal classes.</p>
 */
public class KimiForCausalLM extends DeepseekV3ForCausalLM {

    private final KimiConfig vendorConfig;

    public KimiForCausalLM(PretrainedConfig config) {
        super(config);
        this.vendorConfig = new KimiConfig(config);
    }

    public static KimiForCausalLM fromConfig(PretrainedConfig config) {
        return new KimiForCausalLM(config);
    }

    public KimiConfig kimiConfig() { return vendorConfig; }
    public int kvLoraRank() { return vendorConfig.kvLoraRank(); }
    public int qkHeadDim() { return vendorConfig.qkHeadDim(); }
    public boolean ropeInterleave() { return vendorConfig.ropeInterleave(); }
}
