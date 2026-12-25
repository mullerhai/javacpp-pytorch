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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.configuration;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Configuration for the MiniMax-H3 audio/video diffusion transformer
 * (diffusers {@code MiniMaxH3Transformer3DModel} / {@code MiniMaxH3DiTModel},
 * plus community {@code model_type: "minimax_h3"} checkpoints).
 *
 * <p>Source: MiniMaxAI/MiniMax-H3 transformer/config.json (_class_name
 * {@code MiniMaxH3Transformer3DModel}, diffusers 0.36.0.dev0) and
 * FL2VA/transformer/config.json ({@code MiniMaxH3DiTModel}).</p>
 */
public final class MiniMaxH3Config extends Config {

    public static final String MODEL_TYPE = "minimax_h3";

    public MiniMaxH3Config(PretrainedConfig base) {
        super(base);
    }

    public int numLayers() { return intKey("num_layers", 50); }
    public int numRefinerLayers() { return intKey("num_refiner_layers", 2); }
    public int tokenRefinerNumLayers() { return intKey("token_refiner_num_layers", 2); }
    public int ffnDim() { return intKey("ffn_dim", 14336); }
    public int attentionHeadDim() { return intKey("attention_head_dim", 128); }
    public int inChannels() { return intKey("in_channels", 24); }
    public int outChannels() { return intKey("out_channels", inChannels()); }
    public int audioInChannels() { return intKey("audio_in_channels", 32); }
    public int textDim() { return intKey("text_dim", 5120); }
    public int freqDim() { return intKey("freq_dim", 256); }
    public int timeEmbedHiddenDim() { return intKey("time_embed_hidden_dim", 5376); }
    public int timeEmbedHiddenSize() { return intKey("time_embed_hidden_size", 5376); }
    public int timeEmbedDim() { return intKey("time_embed_dim", 2688); }
    public int ropeFreqDim() { return intKey("rope_freq_dim", 16); }
    public int ropeInvFreqLen() { return intKey("rope_inv_freq_len", 16); }
    public double ropeTheta() { return doubleKey("rope_theta", 10000.0); }
    public double normEps() { return doubleKey("norm_eps", 1e-5); }
    public double qkNormEps() { return doubleKey("qk_norm_eps", 1e-5); }
    public double finalNormEps() { return doubleKey("final_norm_eps", 1e-5); }
    public int latentDim() { return intKey("latents_dim", 24); }
    public int audioLatentDim() { return intKey("audio_latents_dim", 32); }
    public String partition() { return strKey("partition", null); }
    public int fps() { return intKey("fps", 24); }

    public List<Integer> patchSize() { return intList("patch_size", new int[]{1, 2, 2}); }
    public List<String> tasks() { return strList("tasks"); }

    /** Inner transformer width: hidden_size if published, else heads * attention_head_dim. */
    public int hiddenSize() {
        int h = super.hiddenSize();
        if (h > 0) return h;
        Map<String, Object> tr = subMap("transformer");
        if (tr != null && tr.get("hidden_size") instanceof Number n) return n.intValue();
        return numAttentionHeads() * attentionHeadDim();
    }

    public int numAttentionHeads() {
        if (base().numAttentionHeads() > 0) return base().numAttentionHeads();
        Map<String, Object> tr = subMap("transformer");
        if (tr != null && tr.get("num_attention_heads") instanceof Number n) return n.intValue();
        return 56;
    }

    public int numHiddenLayers() {
        if (base().numHiddenLayers() > 0) return base().numHiddenLayers();
        return numLayers();
    }

    private Map<String, Object> subMap(String key) {
        Object v = base().extra().get(key);
        return v instanceof Map<?, ?> raw ? toStringMap(raw) : null;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> toStringMap(Map<?, ?> raw) {
        Map<String, Object> out = new java.util.LinkedHashMap<>();
        for (Map.Entry<?, ?> e : raw.entrySet()) {
            if (e.getKey() != null) out.put(String.valueOf(e.getKey()), e.getValue());
        }
        return out;
    }

    private List<Integer> intList(String k, int[] fallback) {
        Object v = base().extra().get(k);
        if (v instanceof List<?> list && !list.isEmpty()) {
            List<Integer> out = new ArrayList<>();
            for (Object o : list) if (o instanceof Number n) out.add(n.intValue());
            if (!out.isEmpty()) return out;
        }
        List<Integer> out = new ArrayList<>();
        for (int x : fallback) out.add(x);
        return out;
    }

    private List<String> strList(String k) {
        Object v = base().extra().get(k);
        List<String> out = new ArrayList<>();
        if (v instanceof List<?> list) for (Object o : list) out.add(String.valueOf(o));
        return out;
    }

    private int intKey(String k, int fallback) {
        Object v = base().extra().get(k);
        if (v instanceof Number n) return n.intValue();
        if (v != null) try { return Integer.parseInt(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fallback;
    }

    private double doubleKey(String k, double fallback) {
        Object v = base().extra().get(k);
        if (v instanceof Number n) return n.doubleValue();
        if (v != null) try { return Double.parseDouble(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fallback;
    }

    private String strKey(String k, String fallback) {
        Object v = base().extra().get(k);
        return v == null ? fallback : String.valueOf(v);
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return MiniMaxH3Config.class; }
}
