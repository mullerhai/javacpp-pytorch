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
import org.bytedeco.pytorch.llm.transformers.configuration.DeepSeekV3Config;

import java.util.Objects;

/**
 * DeepSeek-V3 causal LM (HF {@code DeepseekV3ForCausalLM}, model_type {@code deepseek_v3}).
 *
 * <p>Same MLA + fine-grained MoE family as V2 with sigmoid gating
 * ({@code norm_topk_prob}), {@code rope_interleave}, aux-loss-free balancing
 * bias and multi-token prediction ({@code num_nextn_predict_layers} in the
 * full V3 config). See {@link DeepseekV2ForCausalLM} for the execution scope:
 * HF-identical Llama-layout text tower + typed MLA/MoE config accessors +
 * router auxiliary loss.</p>
 */
public class DeepseekV3ForCausalLM extends DeepSeekForCausalLM {

    private final DeepSeekV3Config vendorConfig;

    public DeepseekV3ForCausalLM(PretrainedConfig config) {
        super(config);
        this.vendorConfig = new DeepSeekV3Config(config);
    }

    public static DeepseekV3ForCausalLM fromConfig(PretrainedConfig config) {
        return new DeepseekV3ForCausalLM(config);
    }

    public DeepSeekV3Config vendorConfig() { return vendorConfig; }
    public int kvLoraRank() { return vendorConfig.kvLoraRank(); }
    public int qLoraRank() { return vendorConfig.qLoraRank(); }
    public int qkNopeHeadDim() { return vendorConfig.qkNopeHeadDim(); }
    public int qkRopeHeadDim() { return vendorConfig.qkRopeHeadDim(); }
    public int vHeadDim() { return vendorConfig.vHeadDim(); }
    public int nGroup() { return vendorConfig.nGroup(); }
    public int topkGroup() { return vendorConfig.topkGroup(); }
    public int firstKDenseReplace() { return vendorConfig.firstKDenseReplace(); }
    public boolean ropeInterleave() { return vendorConfig.ropeInterleave(); }
    public boolean isDenseLayer(int layerIdx) { return layerIdx < vendorConfig.firstKDenseReplace(); }
}
