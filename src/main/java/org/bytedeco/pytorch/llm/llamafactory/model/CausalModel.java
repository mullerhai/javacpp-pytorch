/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.model;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.transformers.CausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;

import java.util.List;
import java.util.Objects;

/**
 * A uniform façade over the <b>architecture-specific</b> causal language
 * models.
 *
 * <h2>Why this exists</h2>
 * <p>The LLaMA-Factory layer was written against one concrete class,
 * {@link CausalLM}. But {@code CausalLM} is the <i>GPT-2 style</i> backbone
 * (fused {@code c_attn}/{@code c_proj}, learned position embeddings, GELU
 * MLP). It is <b>not</b> the Qwen2/Qwen3 backbone: those use separate
 * {@code q_proj}/{@code k_proj}/{@code v_proj}/{@code o_proj}, RMSNorm, a
 * SwiGLU MLP and RoPE.</p>
 *
 * <p>The consequence was severe and silent: loading a real Qwen checkpoint
 * through the factory produced a {@code CausalLM} with the <i>Qwen config</i>
 * (hidden size, layer count, vocabulary) but the <i>GPT-2 architecture</i>.
 * The weight names did not line up, so nothing was bound and the model
 * trained on random weights — while the logs said "model loaded".</p>
 *
 * <p>This façade makes the architecture explicit and routes every operation
 * to the concrete implementation that actually supports it.</p>
 */
public final class CausalModel {

    /** The concrete backbones this façade understands. */
    public enum Kind {
        /** {@link CausalLM} — the GPT-2 style backbone. */
        GENERIC,
        /** {@link Qwen2ForCausalLM} — Qwen2 / Qwen2.5 text tower. */
        QWEN2,
        /** {@link Qwen3ForCausalLM} — Qwen3 text tower. */
        QWEN3
    }

    private final Kind kind;
    private final Module module;
    private final CausalLM generic;
    private final Qwen2ForCausalLM qwen2;
    private final Qwen3ForCausalLM qwen3;

    private CausalModel(Kind kind, Module module, CausalLM generic,
                         Qwen2ForCausalLM qwen2, Qwen3ForCausalLM qwen3) {
        this.kind = Objects.requireNonNull(kind, "kind");
        this.module = Objects.requireNonNull(module, "module");
        this.generic = generic;
        this.qwen2 = qwen2;
        this.qwen3 = qwen3;
    }

    // =====================================================================
    //  Factories
    // =====================================================================

    public static CausalModel of(CausalLM m) {
        return new CausalModel(Kind.GENERIC, m, m, null, null);
    }

    public static CausalModel of(Qwen2ForCausalLM m) {
        return new CausalModel(Kind.QWEN2, m, null, m, null);
    }

    public static CausalModel of(Qwen3ForCausalLM m) {
        return new CausalModel(Kind.QWEN3, m, null, null, m);
    }

    /** Wraps any module that this façade does not model explicitly. */
    public static CausalModel other(Module m) {
        return new CausalModel(Kind.GENERIC, m, null, null, null);
    }

    // =====================================================================
    //  Accessors
    // =====================================================================

    public Kind kind() { return kind; }
    public Module module() { return module; }
    public CausalLM generic() { return generic; }
    public Qwen2ForCausalLM qwen2() { return qwen2; }
    public Qwen3ForCausalLM qwen3() { return qwen3; }

    /** The legacy {@link CausalLM} view, or {@code null} for other architectures. */
    public CausalLM causalLM() { return generic; }

    // =====================================================================
    //  Operations
    // =====================================================================

    /**
     * The logits {@code [B, T, V]} for the given token ids.
     */
    public Tensor forward(Tensor inputIds) {
        if (qwen2 != null) return qwen2.forward(inputIds);
        if (qwen3 != null) return qwen3.forward(inputIds);
        if (generic != null) return generic.forward(inputIds);
        return module.forward(inputIds);
    }

    /**
     * The final hidden states {@code [B, T, C]} — what an embedding or a
     * value head needs.
     */
    public Tensor hiddenStates(Tensor inputIds) {
        if (qwen2 != null) return qwen2.hiddenStates(inputIds);
        if (qwen3 != null) return qwen3.model().forward(
                inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds);
        if (generic != null) return generic.hiddenStates(inputIds);
        return module.forward(inputIds);
    }

    /**
     * Whether the attached adapters contribute to the forward pass.
     *
     * <p>This is the switch that separates the policy from the reference
     * policy. When it is {@code false} the module computes the base model —
     * the model the policy started from.</p>
     */
    public boolean adaptersEnabled() {
        if (generic != null) return generic.adaptersEnabled();
        // The Qwen towers do not keep a global flag: the adapter's
        // contribution is switched off by disabling the adapter map itself.
        return true;
    }

    /**
     * Enables or disables the adapter contribution.
     *
     * <p>For the generic backbone this toggles the flag the forward pass
     * consults. For the Qwen towers the LoRA adapters are temporarily
     * detached from the layers — the layers themselves are not modified, so
     * the change is fully reversible.</p>
     */
    public void setAdaptersEnabled(boolean enabled) {
        if (generic != null) {
            generic.setAdaptersEnabled(enabled);
            return;
        }
        if (qwen2 != null) {
            qwen2.setAdaptersEnabled(enabled);
            return;
        }
        if (qwen3 != null) {
            qwen3.setAdaptersEnabled(enabled);
        }
    }

    /**
     * Greedy / sampled generation.
     */
    public int[] generate(int[] promptIds, int maxNewTokens,
                          org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig gen) {
        if (generic != null) return generic.generate(promptIds, maxNewTokens,
                toGenericConfig(gen));
        if (qwen2 != null) return qwen2.generate(promptIds, maxNewTokens, gen);
        if (qwen3 != null) return qwen3.generate(promptIds, maxNewTokens, gen);
        throw new UnsupportedOperationException(
                "generation is not supported for " + kind);
    }

    /** Translates the unified generation config into the generic one. */
    private static CausalLM.GenerationConfig toGenericConfig(
            org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig gen) {
        if (gen == null) return CausalLM.GenerationConfig.greedy();
        return CausalLM.GenerationConfig.builder()
                .maxNewTokens(gen.maxNewTokens)
                .temperature(gen.temperature)
                .topK(gen.topK)
                .eosStop(gen.eosStop)
                .build();
    }

    /**
     * Attaches the LoRA adapters to the layers of this backbone.
     *
     * @return the number of adapters attached
     */
    public int attachLora(LoraConfig config) {
        if (generic != null) {
            generic.attachLora(config);
            return generic.loraAdapters().size();
        }
        if (qwen2 != null) {
            List<?> adapters = qwen2.attachLora(config);
            return adapters.size();
        }
        if (qwen3 != null) {
            List<?> adapters = qwen3.attachLora(config);
            return adapters.size();
        }
        return 0;
    }

    /** Freezes the base parameters, keeping only the adapters trainable. */
    public void freezeBaseModelParameters() {
        if (generic != null) {
            generic.freezeBaseModelParameters();
            return;
        }
        if (qwen2 != null) {
            qwen2.freezeBaseModelParameters();
            return;
        }
        if (qwen3 != null) {
            qwen3.freezeBaseModelParameters();
        }
    }
}
