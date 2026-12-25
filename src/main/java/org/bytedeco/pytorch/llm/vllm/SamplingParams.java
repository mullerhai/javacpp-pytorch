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
package org.bytedeco.pytorch.llm.vllm;

import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * nano-vLLM / vLLM style sampling parameters for one generation request.
 *
 * <p>Maps cleanly to {@link GenerationConfig} when needed.
 */
public final class SamplingParams {

    public final double temperature;
    public final double topP;
    public final int topK;
    public final double repetitionPenalty;
    public final int maxTokens;
    public final boolean ignoreEos;
    public final List<Integer> stopTokenIds;
    public final Integer seed;
    public final boolean doSample;

    // ---- 企业级扩展采样参数（对齐 HF GenerationConfig）----

    /** Min-P 采样阈值（0 = 关闭）。 */
    public final double minP;

    /** Typical-P 采样阈值（0 = 关闭）。 */
    public final double typicalP;

    /** 存在惩罚（OpenAI 风格）。 */
    public final double presencePenalty;

    /** 频率惩罚（OpenAI 风格）。 */
    public final double frequencyPenalty;

    /** 禁止重复的 n-gram 长度（0 = 关闭）。 */
    public final int noRepeatNgramSize;

    /** 禁止词（token id 序列）。 */
    public final List<List<Integer>> badWordsIds;

    /** 强制输出的首个 token id（-1 = 不强制）。 */
    public final int forcedBosTokenId;

    /** 强制输出的末个 token id（-1 = 不强制）。 */
    public final int forcedEosTokenId;

    private SamplingParams(Builder b) {
        this.temperature = b.temperature;
        this.topP = b.topP;
        this.topK = b.topK;
        this.repetitionPenalty = b.repetitionPenalty;
        this.maxTokens = b.maxTokens;
        this.ignoreEos = b.ignoreEos;
        this.stopTokenIds = Collections.unmodifiableList(new ArrayList<>(b.stopTokenIds));
        this.seed = b.seed;
        this.doSample = b.doSample;
        this.minP = b.minP;
        this.typicalP = b.typicalP;
        this.presencePenalty = b.presencePenalty;
        this.frequencyPenalty = b.frequencyPenalty;
        this.noRepeatNgramSize = b.noRepeatNgramSize;
        this.badWordsIds = b.badWordsIds == null ? null
                : Collections.unmodifiableList(new ArrayList<>(b.badWordsIds));
        this.forcedBosTokenId = b.forcedBosTokenId;
        this.forcedEosTokenId = b.forcedEosTokenId;
    }

    public static Builder builder() {
        return new Builder();
    }

    public static SamplingParams greedy(int maxTokens) {
        return builder().temperature(0).doSample(false).maxTokens(maxTokens).build();
    }

    public static SamplingParams defaults() {
        return builder().build();
    }

    public static SamplingParams fromGenerationConfig(GenerationConfig gen) {
        Objects.requireNonNull(gen, "gen");
        Builder b = builder()
                .temperature(gen.temperature)
                .topP(gen.topP)
                .topK(gen.topK)
                .repetitionPenalty(gen.repetitionPenalty)
                .maxTokens(gen.maxNewTokens)
                .doSample(gen.doSample)
                .ignoreEos(!gen.eosStop)
                .minP(gen.minP)
                .typicalP(gen.typicalP)
                .noRepeatNgramSize(gen.noRepeatNgramSize);
        for (int id : gen.eosTokenIds) b.stopTokenId(id);
        if (gen.badWordsIds != null) {
            for (List<Integer> w : gen.badWordsIds) b.badWords(w);
        }
        return b.build();
    }

    public GenerationConfig toGenerationConfig() {
        GenerationConfig.Builder b = GenerationConfig.builder()
                .temperature(temperature)
                .topP(topP)
                .topK(topK)
                .repetitionPenalty(repetitionPenalty)
                .maxNewTokens(maxTokens)
                .doSample(doSample)
                .eosStop(!ignoreEos)
                .minP(minP)
                .typicalP(typicalP)
                .noRepeatNgramSize(noRepeatNgramSize);
        for (int id : stopTokenIds) b.eosTokenId(id);
        if (badWordsIds != null) {
            b.badWordsIds(badWordsIds);
        }
        return b.build();
    }

    public Builder toBuilder() {
        Builder b = builder()
                .temperature(temperature)
                .topP(topP)
                .topK(topK)
                .repetitionPenalty(repetitionPenalty)
                .maxTokens(maxTokens)
                .ignoreEos(ignoreEos)
                .doSample(doSample)
                .seed(seed)
                .minP(minP)
                .typicalP(typicalP)
                .presencePenalty(presencePenalty)
                .frequencyPenalty(frequencyPenalty)
                .noRepeatNgramSize(noRepeatNgramSize)
                .forcedBosTokenId(forcedBosTokenId)
                .forcedEosTokenId(forcedEosTokenId);
        for (int id : stopTokenIds) b.stopTokenId(id);
        if (badWordsIds != null) {
            for (List<Integer> w : badWordsIds) b.badWords(w);
        }
        return b;
    }
    @Override
    public String toString() {
        return "SamplingParams{temp=" + temperature + ", topP=" + topP + ", topK=" + topK
                + ", minP=" + minP + ", typicalP=" + typicalP
                + ", maxTokens=" + maxTokens + ", doSample=" + doSample + "}";
    }

    public static final class Builder {
        private double temperature = 1.0;
        private double topP = 1.0;
        private int topK = 0;
        private double repetitionPenalty = 1.0;
        private int maxTokens = 64;
        private boolean ignoreEos = false;
        private final List<Integer> stopTokenIds = new ArrayList<>();
        private Integer seed = null;
        private boolean doSample = false;
        private double minP = 0.0;
        private double typicalP = 0.0;
        private double presencePenalty = 0.0;
        private double frequencyPenalty = 0.0;
        private int noRepeatNgramSize = 0;
        private final List<List<Integer>> badWordsIds = new ArrayList<>();
        private int forcedBosTokenId = -1;
        private int forcedEosTokenId = -1;

        public Builder temperature(double v) { this.temperature = v; return this; }
        public Builder topP(double v) { this.topP = v; return this; }
        public Builder topK(int v) { this.topK = v; return this; }
        public Builder repetitionPenalty(double v) { this.repetitionPenalty = v; return this; }
        public Builder maxTokens(int v) { this.maxTokens = v; return this; }
        public Builder ignoreEos(boolean v) { this.ignoreEos = v; return this; }
        public Builder stopTokenId(int id) { this.stopTokenIds.add(id); return this; }
        public Builder stopTokenIds(List<Integer> ids) {
            this.stopTokenIds.clear();
            if (ids != null) this.stopTokenIds.addAll(ids);
            return this;
        }
        public Builder seed(Integer v) { this.seed = v; return this; }
        public Builder doSample(boolean v) { this.doSample = v; return this; }

        /** Min-P 采样阈值（0 = 关闭）。 */
        public Builder minP(double v) { this.minP = v; return this; }
        /** Typical-P 采样阈值（0 = 关闭）。 */
        public Builder typicalP(double v) { this.typicalP = v; return this; }
        /** 存在惩罚。 */
        public Builder presencePenalty(double v) { this.presencePenalty = v; return this; }
        /** 频率惩罚。 */
        public Builder frequencyPenalty(double v) { this.frequencyPenalty = v; return this; }
        /** 禁止重复的 n-gram 长度。 */
        public Builder noRepeatNgramSize(int v) { this.noRepeatNgramSize = v; return this; }
        /** 禁止词（单个 token id 序列）。 */
        public Builder badWords(List<Integer> ids) {
            if (ids != null && !ids.isEmpty()) this.badWordsIds.add(new ArrayList<>(ids));
            return this;
        }
        /** 禁止词（多组 token id 序列）。 */
        public Builder badWordsList(List<List<Integer>> ids) {
            if (ids != null) {
                for (List<Integer> w : ids) {
                    if (w != null && !w.isEmpty()) this.badWordsIds.add(new ArrayList<>(w));
                }
            }
            return this;
        }
        public Builder forcedBosTokenId(int v) { this.forcedBosTokenId = v; return this; }
        public Builder forcedEosTokenId(int v) { this.forcedEosTokenId = v; return this; }

        public SamplingParams build() {
            if (maxTokens <= 0) throw new IllegalArgumentException("maxTokens must be > 0");
            if (temperature < 0) throw new IllegalArgumentException("temperature must be >= 0");
            if (minP < 0 || minP > 1) throw new IllegalArgumentException("minP must be in [0,1]");
            if (typicalP < 0 || typicalP > 1) throw new IllegalArgumentException("typicalP must be in [0,1]");
            if (noRepeatNgramSize < 0) throw new IllegalArgumentException("noRepeatNgramSize must be >= 0");
            // temperature==0 implies greedy
            if (temperature == 0) doSample = false;
            return new SamplingParams(this);
        }
    }
}
