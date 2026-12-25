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
import org.bytedeco.pytorch.llm.transformers.configuration.GlmConfig;

import java.util.Objects;

/**
 * GLM-4 causal LM (HF {@code Glm4ForCausalLM}, model_type {@code glm4}).
 *
 * <p>GLM-4 keeps the ChatGLM/GLM-Edge parameter layout already implemented by
 * {@link GlmForCausalLM}: fused {@code mlp.gate_up_proj} + {@code down_proj},
 * RMSNorm pre-norm, separate q/k/v/o projections, optional
 * {@code tie_word_embeddings}. This class is the GLM-4-typed entry point
 * (HF checkpoints declare {@code architectures: ["Glm4ForCausalLM"]}) and
 * inherits the full forward / forwardCached / LoRA surface unchanged.</p>
 */
public class Glm4ForCausalLM extends GlmForCausalLM {

    private final GlmConfig vendorConfig;

    public Glm4ForCausalLM(PretrainedConfig config) {
        super(config);
        this.vendorConfig = new GlmConfig(config);
    }

    public static Glm4ForCausalLM fromConfig(PretrainedConfig config) {
        return new Glm4ForCausalLM(config);
    }

    public GlmConfig vendorConfig() { return vendorConfig; }
}
