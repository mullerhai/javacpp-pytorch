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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.mapping;

import org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;

/**
 * Built-in weight maps. Qwen2 / Llama modules use HF-identical parameter names,
 * so their maps are identity.
 *
 * <p>GPT-2 needs Conv1D-style transpose ({@code [in,out]} → {@code [out,in]}) on
 * {@code c_attn}/{@code c_proj}/{@code c_fc} weights.
 */
public final class WeightMaps {

    private WeightMaps() {}

    public static WeightMap identity() {
        return WeightMap.identity();
    }

    public static WeightMap qwen2() {
        return WeightMap.identity();
    }

    /** Plain Qwen3 text LM — HF keys already match {@link Qwen3ForCausalLM}. */
    public static WeightMap qwen3() {
        return WeightMap.identity();
    }

    /**
     * Qwen3-VL / Qwen2-VL language tower: HF stores text under
     * {@code model.language_model.*} while our module is {@code model.*}.
     * Strip the {@code language_model.} segment after {@code model.}.
     */
    public static WeightMap qwen3Vl() {
        return WeightMap.builder()
                // model.language_model.X → model.X  (embed_tokens / layers / norm)
                .rule(new WeightMap.Rule(
                        "^model\\.language_model\\.(.+)$",
                        "model.$1", true, WeightMap.Transform.NONE))
                // lm_head stays as-is
                .rule(new WeightMap.Rule(
                        "^lm_head\\.(.+)$",
                        "lm_head.$1", true, WeightMap.Transform.NONE))
                .build();
    }

    /**
     * Qwen-VL family (<b>full</b> multimodal checkpoints: Qwen2-VL, Qwen2.5-VL,
     * Qwen3-VL, Qwen-Omni).
     *
     * <p>HF layout:
     * <pre>
     *   model.language_model.layers.{i}.*   text tower
     *   model.visual.blocks.{i}.*            vision tower
     *   lm_head.weight                      output head
     * </pre>
     *
     * <p>Our layout:
     * <pre>
     *   model.language_model.layers/{i}.*
     *   model.visual.blocks/{i}.*
     *   lm_head.weight
     * </pre>
     *
     * <p>The layer-index dot→slash conversion is applied automatically by
     * {@link WeightMap#dotBeforeDigitToSlash}, so only the prefixes need
     * rewriting.  Keys that already use the {@code model.*} layout (older
     * checkpoints) are passed through unchanged.
     */
    public static WeightMap qwenVl() {
        return WeightMap.builder()
                // model.language_model.X → model.language_model.X (unchanged; the
                // language tower is registered as "model/language_model")
                .rule(new WeightMap.Rule(
                        "^model\\.language_model\\.(.+)$",
                        "model.language_model.$1", true, WeightMap.Transform.NONE))
                // model.visual.X → model.visual.X
                .rule(new WeightMap.Rule(
                        "^model\\.visual\\.(.+)$",
                        "model.visual.$1", true, WeightMap.Transform.NONE))
                // bare visual.X → model.visual.X (some exports drop the prefix)
                .rule(new WeightMap.Rule(
                        "^visual\\.(.+)$",
                        "model.visual.$1", true, WeightMap.Transform.NONE))
                // bare language_model.X → model.language_model.X
                .rule(new WeightMap.Rule(
                        "^language_model\\.(.+)$",
                        "model.language_model.$1", true, WeightMap.Transform.NONE))
                // think / visual tokens
                .rule(new WeightMap.Rule(
                        "^lm_head\\.(.+)$",
                        "lm_head.$1", true, WeightMap.Transform.NONE))
                .build();
    }

    /**
     * Qwen2-VL / Qwen2.5-VL multimodal checkpoints.
     *
     * <p>HF layout (verified against {@code Qwen/Qwen2.5-VL-3B-Instruct}):
     * <pre>
     *   model.embed_tokens.weight
     *   model.layers.{i}.*
     *   model.norm.weight
     *   visual.patch_embed.proj.weight
     *   visual.blocks.{i}.*
     *   visual.merger.*
     *   (lm_head.weight is tied and therefore absent)
     * </pre>
     *
     * <p>Our layout:
     * <pre>
     *   model.language_model.embed_tokens.weight
     *   model.language_model.layers/{i}.*
     *   model.language_model.norm.weight
     *   model.visual.patch_embed.proj.weight
     *   model.visual.blocks/{i}.*
     *   model.visual.merger.*
     *   lm_head.weight
     * </pre>
     *
     * <p>So the text tower needs a {@code model. → model.language_model.} prefix
     * and the vision tower a {@code visual. → model.visual.} prefix.
     */
    public static WeightMap qwen2VlCheckpoint() {
        return WeightMap.builder()
                // Vision tower first — "model.visual." must not be captured by
                // the generic "model." rule below.
                .rule(new WeightMap.Rule(
                        "^model\\.visual\\.(.+)$",
                        "model.visual.$1", true, WeightMap.Transform.NONE))
                .rule(new WeightMap.Rule(
                        "^visual\\.(.+)$",
                        "model.visual.$1", true, WeightMap.Transform.NONE))
                // Text tower: model.X → model.language_model.X
                .rule(new WeightMap.Rule(
                        "^model\\.(?!language_model\\.|visual\\.)(.+)$",
                        "model.language_model.$1", true, WeightMap.Transform.NONE))
                .rule(new WeightMap.Rule(
                        "^language_model\\.(.+)$",
                        "model.language_model.$1", true, WeightMap.Transform.NONE))
                .rule(new WeightMap.Rule(
                        "^lm_head\\.(.+)$",
                        "lm_head.$1", true, WeightMap.Transform.NONE))
                .build();
    }

    /**
     * Qwen3.5 hybrid checkpoint → Java module keys.
     * HF uses {@code linear_attn.conv1d.weight} while libtorch forbids dots
     * in registered parameter names, so the module registers {@code conv1d_weight}.
     */
    public static WeightMap qwen3_5() {
        return WeightMap.builder()
                .rule(new WeightMap.Rule(
                        "^(.+)\\.linear_attn\\.conv1d\\.weight$",
                        "$1.linear_attn.conv1d_weight", true, WeightMap.Transform.NONE))
                .build();
    }

    public static WeightMap llama() {
        return WeightMap.identity();
    }

    public static WeightMap mistral() {
        return WeightMap.identity();
    }

    /**
     * GLM-Edge / ChatGLM: HF names already match {@link GlmForCausalLM}
     * ({@code model.layers.N.*}, fused {@code gate_up_proj}). Identity map converts
     * {@code layers.0} → {@code layers/0} via {@link WeightMap#dotBeforeDigitToSlash}.
     */
    public static WeightMap glm() {
        return WeightMap.identity();
    }

    /**
     * GPT-2 HF → CausalLM module keys.
     *
     * <p>HF uses Conv1D layout {@code [in, out]} and names
     * {@code h.N.attn.c_attn} / {@code h.N.mlp.c_fc} / {@code h.N.mlp.c_proj}.
     * Our {@code CausalLM} registers {@code h/N.attn.c_attn},
     * {@code h/N.mlp.fc_in}, {@code h/N.mlp.fc_out} as Linear {@code [out, in]}.
     *
     * <p>Rules must rewrite both the layer-index slash and the MLP names;
     * a bare {@code $1} keep-HF-key rule leaves dots and never matches modules.
     */
    public static WeightMap gpt2() {
        return WeightMap.builder()
                // attention qkv / out (Conv1D → Linear transpose)
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.attn\\.c_attn\\.weight$",
                        "h/$1.attn.c_attn.weight", true, WeightMap.Transform.TRANSPOSE))
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.attn\\.c_attn\\.bias$",
                        "h/$1.attn.c_attn.bias", true, WeightMap.Transform.NONE))
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.attn\\.c_proj\\.weight$",
                        "h/$1.attn.c_proj.weight", true, WeightMap.Transform.TRANSPOSE))
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.attn\\.c_proj\\.bias$",
                        "h/$1.attn.c_proj.bias", true, WeightMap.Transform.NONE))
                // MLP: HF c_fc/c_proj → module fc_in/fc_out
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.mlp\\.c_fc\\.weight$",
                        "h/$1.mlp.fc_in.weight", true, WeightMap.Transform.TRANSPOSE))
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.mlp\\.c_fc\\.bias$",
                        "h/$1.mlp.fc_in.bias", true, WeightMap.Transform.NONE))
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.mlp\\.c_proj\\.weight$",
                        "h/$1.mlp.fc_out.weight", true, WeightMap.Transform.TRANSPOSE))
                .rule(new WeightMap.Rule(
                        "^h\\.(\\d+)\\.mlp\\.c_proj\\.bias$",
                        "h/$1.mlp.fc_out.bias", true, WeightMap.Transform.NONE))
                .build();
    }

    /** Prefer classpath resource; fall back to built-in. */
    public static WeightMap forModelType(String modelType) {
        if (modelType == null) return identity();
        String t = modelType.toLowerCase();
        String res = "org/bytedeco/pytorch/llm/transformers/weight_maps/" + t + "_hf.json";
        try {
            return WeightMap.fromResource(res);
        } catch (Exception ignored) {
            // fall through
        }
        return switch (t) {
            case "qwen2", "qwen" -> qwen2();
            case "qwen3" -> qwen3();
            case "qwen3_vl", "qwen3_vl_text", "qwen2_vl", "qwen2_vl_text" -> qwen3Vl();
            case "llama", "llama2", "llama3" -> llama();
            case "mistral" -> mistral();
            case "glm", "chatglm", "glm-edge" -> glm();
            case "gpt2", "gpt" -> gpt2();
            default -> identity();
        };
    }
}
