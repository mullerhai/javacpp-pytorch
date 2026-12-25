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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.omni;

import org.bytedeco.pytorch.Tensor;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Stage 之间的载荷。
 *
 * <p>对应 vLLM-Omni 的跨阶段数据面：AR 阶段把 KV cache / 语义 token 交给
 * 生成阶段，生成阶段把 latent / 音频码交给输出阶段。
 */
public final class OmniStageInput {

    /** 载荷类型。 */
    public enum Type {
        /** 纯文本 token id 序列。 */
        TOKEN_IDS,
        /** 文本 + 图像（多模态 AR 输入）。 */
        MULTIMODAL_TOKENS,
        /** AR 阶段产出的语义 token / 隐藏状态（交给 DiT）。 */
        SEMANTIC,
        /** 扩散 latent（交给 VAE 解码）。 */
        LATENT,
        /** 已解码的音频 / 视频 / 图像张量。 */
        MEDIA,
        /** 直接透传的原始载荷。 */
        RAW
    }

    private final Type type;
    private final int[] tokenIds;
    private final Tensor tensor;
    private final Map<String, Object> attributes;

    private OmniStageInput(Type type, int[] tokenIds, Tensor tensor, Map<String, Object> attributes) {
        this.type = type;
        this.tokenIds = tokenIds;
        this.tensor = tensor;
        this.attributes = attributes == null ? Collections.emptyMap()
                : Collections.unmodifiableMap(new LinkedHashMap<>(attributes));
    }

    public static OmniStageInput ofTokens(int[] tokenIds) {
        return new OmniStageInput(Type.TOKEN_IDS, tokenIds, null, null);
    }

    public static OmniStageInput ofMultimodal(int[] tokenIds, Map<String, Object> attrs) {
        return new OmniStageInput(Type.MULTIMODAL_TOKENS, tokenIds, null, attrs);
    }

    public static OmniStageInput ofTensor(Type type, Tensor tensor, Map<String, Object> attrs) {
        return new OmniStageInput(type, null, tensor, attrs);
    }

    public static OmniStageInput ofRaw(Object payload, Map<String, Object> attrs) {
        Map<String, Object> m = attrs == null ? new LinkedHashMap<>() : new LinkedHashMap<>(attrs);
        m.put("payload", payload);
        return new OmniStageInput(Type.RAW, null, null, m);
    }

    public Type type() { return type; }
    public int[] tokenIds() { return tokenIds; }
    public Tensor tensor() { return tensor; }
    public Map<String, Object> attributes() { return attributes; }

    /** 在原载荷上叠加额外属性，返回新实例。 */
    public OmniStageInput with(Map<String, Object> extra) {
        Map<String, Object> m = new LinkedHashMap<>(attributes);
        if (extra != null) m.putAll(extra);
        return new OmniStageInput(type, tokenIds, tensor, m);
    }

    /** 复制一份，把 token ids 换成新的。 */
    public OmniStageInput withTokens(int[] newTokens, Map<String, Object> extra) {
        Map<String, Object> m = new LinkedHashMap<>(attributes);
        if (extra != null) m.putAll(extra);
        return new OmniStageInput(type, newTokens, tensor, m);
    }

    @Override
    public String toString() {
        return "OmniStageInput{type=" + type
                + ", tokens=" + (tokenIds == null ? "-" : tokenIds.length)
                + ", tensor=" + (tensor == null ? "-" : tensor.shape())
                + ", attrs=" + attributes.keySet() + '}';
    }
}
