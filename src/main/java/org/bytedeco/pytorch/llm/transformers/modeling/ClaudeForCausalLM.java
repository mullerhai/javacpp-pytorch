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
import org.bytedeco.pytorch.llm.transformers.configuration.ClaudeConfig;

import java.util.Objects;

/**
 * Claude-shaped causal LM (local {@code model_type: "claude"}).
 *
 * <p>Anthropic publishes no open Claude weights in HF format; this class
 * exists so local/serving stacks that describe a Claude-compatible tower in
 * {@code config.json} (typed by {@link ClaudeConfig}: long context
 * {@code max_sequence_length}, sliding window, partial rotary factor,
 * optional MoE fields) resolve to a real {@code ForCausalLM} instead of the
 * generic fallback. Execution reuses the HF-identical Llama-layout tower;
 * {@code partial_rotary_factor < 1} is exposed via the vendor config for
 * attention implementations that honour partial RoPE.</p>
 */
public class ClaudeForCausalLM extends LlamaForCausalLM {

    private final ClaudeConfig vendorConfig;

    public ClaudeForCausalLM(PretrainedConfig config) {
        super(config);
        this.vendorConfig = new ClaudeConfig(config);
    }

    public static ClaudeForCausalLM fromConfig(PretrainedConfig config) {
        return new ClaudeForCausalLM(config);
    }

    public ClaudeConfig vendorConfig() { return vendorConfig; }
    public int maxSequenceLength() {
        int m = vendorConfig.maxSequenceLength();
        return m > 0 ? m : config().maxPositionEmbeddings();
    }
    public double partialRotaryFactor() { return vendorConfig.partialRotaryFactor(); }
}
