/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.llm.sglang;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * SGLang 的采样参数 —— 对齐 Python {@code sglang.SamplingParams}。
 *
 * <p>覆盖：温度、top-k、top-p（nucleus）、min-p、repetition penalty、
 * frequency/presence penalty、max 新 token 数、stop 序列与 stop token、
 * 以及 SGLang 的<b>结构化输出</b>（JSON schema / 正则约束）。</p>
 *
 * <p>结构化输出用 {@link StructuredOutputConstraint} 表达 —— 它把「合法的
 * 下一个 token 集合」算出来，采样时直接屏蔽非法 token。这比「生成完再
 * 解析修复」快得多，也是 SGLang 的主打能力之一。</p>
 */
public final class SGLangSamplingParams {

    public final float temperature;
    public final int topK;
    public final float topP;
    public final float minP;
    public final float repetitionPenalty;
    public final float frequencyPenalty;
    public final float presencePenalty;
    public final int maxNewTokens;
    public final int minNewTokens;
    public final String[] stopStrings;
    public final int[] stopTokenIds;
    public final boolean ignoreEos;
    public final String seed;
    public final StructuredOutputConstraint structuredOutput;

    private SGLangSamplingParams(Builder b) {
        this.temperature = b.temperature;
        this.topK = b.topK;
        this.topP = b.topP;
        this.minP = b.minP;
        this.repetitionPenalty = b.repetitionPenalty;
        this.frequencyPenalty = b.frequencyPenalty;
        this.presencePenalty = b.presencePenalty;
        this.maxNewTokens = b.maxNewTokens;
        this.minNewTokens = b.minNewTokens;
        this.stopStrings = b.stopStrings;
        this.stopTokenIds = b.stopTokenIds;
        this.ignoreEos = b.ignoreEos;
        this.seed = b.seed;
        this.structuredOutput = b.structuredOutput;
    }

    public static Builder builder() { return new Builder(); }

    /** 贪心解码。 */
    public static SGLangSamplingParams greedy() {
        return builder().temperature(0f).build();
    }

    /** 确定性采样（固定 seed）。 */
    public static SGLangSamplingParams deterministic(long seed) {
        return builder().temperature(1.0f).seed(Long.toString(seed)).build();
    }

    /** 默认采样（temperature=1.0，top_p=1.0）。 */
    public static SGLangSamplingParams defaults() {
        return builder().build();
    }

    public boolean hasStructuredOutput() {
        return structuredOutput != null;
    }

    @Override
    public String toString() {
        return "SGLangSamplingParams{temp=" + temperature
                + ", topK=" + topK + ", topP=" + topP + ", minP=" + minP
                + ", repPenalty=" + repetitionPenalty
                + ", maxNew=" + maxNewTokens
                + (structuredOutput != null ? ", structured=" + structuredOutput.kind() : "")
                + "}";
    }

    public static final class Builder {
        private float temperature = 1.0f;
        private int topK = -1;
        private float topP = 1.0f;
        private float minP = 0.0f;
        private float repetitionPenalty = 1.0f;
        private float frequencyPenalty = 0.0f;
        private float presencePenalty = 0.0f;
        private int maxNewTokens = 256;
        private int minNewTokens = 0;
        private String[] stopStrings = new String[0];
        private int[] stopTokenIds = new int[0];
        private boolean ignoreEos = false;
        private String seed = null;
        private StructuredOutputConstraint structuredOutput = null;

        public Builder temperature(float v) { this.temperature = v; return this; }
        public Builder topK(int v) { this.topK = v; return this; }
        public Builder topP(float v) { this.topP = v; return this; }
        public Builder minP(float v) { this.minP = v; return this; }
        public Builder repetitionPenalty(float v) { this.repetitionPenalty = v; return this; }
        public Builder frequencyPenalty(float v) { this.frequencyPenalty = v; return this; }
        public Builder presencePenalty(float v) { this.presencePenalty = v; return this; }
        public Builder maxNewTokens(int v) { this.maxNewTokens = v; return this; }
        public Builder minNewTokens(int v) { this.minNewTokens = v; return this; }
        public Builder stopStrings(String... v) { this.stopStrings = v == null ? new String[0] : v; return this; }
        public Builder stopTokenIds(int... v) { this.stopTokenIds = v == null ? new int[0] : v; return this; }
        public Builder ignoreEos(boolean v) { this.ignoreEos = v; return this; }
        public Builder seed(String v) { this.seed = v; return this; }
        public Builder structuredOutput(StructuredOutputConstraint v) { this.structuredOutput = v; return this; }

        /** 挂一个 JSON schema 约束。 */
        public Builder jsonSchema(Map<String, Object> schema) {
            this.structuredOutput = StructuredOutputConstraint.jsonSchema(schema);
            return this;
        }

        /** 挂一个正则约束。 */
        public Builder regex(String pattern) {
            this.structuredOutput = StructuredOutputConstraint.regex(pattern);
            return this;
        }

        /** 挂一个「只能从这些选项里选」的约束。 */
        public Builder choice(Set<String> options) {
            this.structuredOutput = StructuredOutputConstraint.choice(options);
            return this;
        }

        public SGLangSamplingParams build() {
            if (temperature < 0) {
                throw new IllegalArgumentException("temperature must be >= 0");
            }
            if (topP <= 0 || topP > 1) {
                throw new IllegalArgumentException("topP must be in (0, 1]");
            }
            if (minP < 0 || minP > 1) {
                throw new IllegalArgumentException("minP must be in [0, 1]");
            }
            if (repetitionPenalty <= 0) {
                throw new IllegalArgumentException("repetitionPenalty must be > 0");
            }
            if (maxNewTokens < 0) {
                throw new IllegalArgumentException("maxNewTokens must be >= 0");
            }
            return new SGLangSamplingParams(this);
        }
    }

    /**
     * <b>结构化输出约束</b> —— SGLang 的核心能力之一。
     *
     * <p>三类约束：</p>
     * <ul>
     *   <li>{@link Kind#JSON_SCHEMA} —— 输出一段符合给定 JSON schema 的 JSON；</li>
     *   <li>{@link Kind#REGEX} —— 输出匹配给定正则的字符串；</li>
     *   <li>{@link Kind#CHOICE} —— 输出必须是给定选项之一。</li>
     * </ul>
     *
     * <p>实现方式是「token 级别的掩码」：维护一个约束状态机，
     * 在每一步采样时算出当前允许的 token 集合，把不合法的置为 -inf。</p>
     *
     * <p>为了让本实现既能独立跑（纯 Java 状态机）又能接真实 tokenizer，
     * 约束通过 {@link #allowedTokens(TokenVocabulary, String)} 回调向调用方
     * 要「某个字符串前缀之后哪些 token 是合法的」。默认实现基于
     * 「字符级」的字面匹配，覆盖 CHOICE 与简单 REGEX；JSON_SCHEMA 与复杂
     * REGEX 需要接入 {@link TokenVocabulary} 的前缀查询能力。</p>
     */
    public static final class StructuredOutputConstraint {

        public enum Kind { JSON_SCHEMA, REGEX, CHOICE }

        public final Kind kind;
        /** CHOICE：可选字符串集合。 */
        public final Set<String> choices;
        /** JSON_SCHEMA：schema 描述。 */
        public final Map<String, Object> schema;
        /** REGEX：正则源码。 */
        public final String regex;

        StructuredOutputConstraint(Kind kind, Set<String> choices,
                                  Map<String, Object> schema, String regex) {
            this.kind = kind;
            this.choices = choices;
            this.schema = schema;
            this.regex = regex;
        }

        public static StructuredOutputConstraint choice(Set<String> options) {
            if (options == null || options.isEmpty()) {
                throw new IllegalArgumentException("choices must not be empty");
            }
            return new StructuredOutputConstraint(Kind.CHOICE, options, null, null);
        }

        public static StructuredOutputConstraint jsonSchema(Map<String, Object> schema) {
            if (schema == null || schema.isEmpty()) {
                throw new IllegalArgumentException("schema must not be empty");
            }
            return new StructuredOutputConstraint(Kind.JSON_SCHEMA, null,
                    new LinkedHashMap<>(schema), null);
        }

        public static StructuredOutputConstraint regex(String pattern) {
            if (pattern == null || pattern.isEmpty()) {
                throw new IllegalArgumentException("regex must not be empty");
            }
            return new StructuredOutputConstraint(Kind.REGEX, null, null, pattern);
        }

        /**
         * 算出「已生成文本为 {@code prefix} 时，合法 token 的集合」。
         *
         * @param vocab 词表（提供 token → 文本 的反查）
         * @param prefix 已生成的部分文本
         * @return 合法 token id 集合；返回 {@code null} 表示「不约束」
         */
        public Set<Integer> allowedTokens(TokenVocabulary vocab, String prefix) {
            if (vocab == null) return null;
            switch (kind) {
                case CHOICE: {
                    Set<Integer> out = new java.util.LinkedHashSet<>();
                    for (String c : choices) {
                        if (c.startsWith(prefix)) {
                            // 该选项的首 token 合法
                            int t = vocab.firstTokenOf(c);
                            if (t >= 0) out.add(t);
                        }
                    }
                    return out;
                }
                case REGEX: {
                    return vocab.tokensMatchingRegex(prefix, regex);
                }
                case JSON_SCHEMA:
                default: {
                    return vocab.tokensMatchingJsonSchema(prefix, schema);
                }
            }
        }

        public String kind() { return kind.name(); }

        @Override
        public String toString() {
            switch (kind) {
                case CHOICE: return "CHOICE" + choices;
                case REGEX: return "REGEX(" + regex + ")";
                default: return "JSON_SCHEMA" + schema;
            }
        }
    }

    /**
     * 结构化输出需要的词表能力。
     *
     * <p>把「字符串前缀 → 合法 token 集合」抽象出来，约束引擎不关心
     * tokenizer 的具体实现（BPE / SentencePiece / 自研）。</p>
     */
    public interface TokenVocabulary {
        /** 词表大小。 */
        int vocabSize();

        /** token id → 文本。 */
        String tokenText(int tokenId);

        /** 文本的第一个 token id（-1 = 找不到）。 */
        int firstTokenOf(String text);

        /**
         * 找出「解码后能延续 {@code prefix} 且满足正则」的 token。
         *
         * @return 合法 token id 集合；{@code null} = 不约束
         */
        Set<Integer> tokensMatchingRegex(String prefix, String regex);

        /**
         * 找出「解码后能延续 {@code prefix} 且符合 JSON schema」的 token。
         *
         * @return 合法 token id 集合；{@code null} = 不约束
         */
        Set<Integer> tokensMatchingJsonSchema(String prefix, Map<String, Object> schema);
    }
}
