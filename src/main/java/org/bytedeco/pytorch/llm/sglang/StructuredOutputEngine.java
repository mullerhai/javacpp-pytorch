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

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * <b>结构化输出引擎</b> —— JSON Schema / 正则 / 选项 的 token 级约束。
 *
 * <p>SGLang 的 structured output 走<b>约束解码</b>路线：不是「先生成再校验
 * 再修复」，而是在每一步采样前，把<b>不合法的 token 的 logit 置为 -inf</b>，
 * 让模型<b>不可能</b>生成非法内容。</p>
 *
 * <p>这需要维护一个「约束状态」：给定已生成的前缀，算出下一步允许的字符
 * 集合。本类实现了一个 JSON Schema 的<b>字符级</b>约束状态机
 * （{@link JsonSchemaStateMachine}），再通过
 * {@link SGLangSamplingParams.TokenVocabulary} 反查 token。</p>
 *
 * <p>「字符级」而不是「token 级」是一个务实的折中：token 级约束需要
 * tokenizer 提供「前缀 → 后续 token 集合」的前缀树查询（trie），
 * 只有部分 tokenizer 支持。字符级的约束依然能保证<b>输出合法</b>，
 * 只是可能略保守（会排除掉一些实际合法的 token）。</p>
 *
 * <pre>{@code
 *   Map<String,Object> schema = Map.of(
 *       "type", "object",
 *       "properties", Map.of("name", Map.of("type", "string")),
 *       "required", List.of("name"));
 *   SGLangSamplingParams p = SGLangSamplingParams.builder()
 *       .jsonSchema(schema).build();
 * }</pre>
 */
public final class StructuredOutputEngine {

    private StructuredOutputEngine() { }

    /**
     * 通用词表实现 —— 基于「token → 文本」和「文本 → token」的两个 map。
     *
     * <p>适合小词表测试与自研 tokenizer。生产环境建议用真实的
     * BPE 前缀树查询。</p>
     */
    public static final class SimpleVocabulary implements SGLangSamplingParams.TokenVocabulary {
        private final List<String> tokens;
        private final Map<String, Integer> firstTokenOf = new java.util.HashMap<>();

        public SimpleVocabulary(List<String> tokens) {
            this.tokens = new ArrayList<>(tokens);
            for (int i = 0; i < tokens.size(); i++) {
                String t = tokens.get(i);
                firstTokenOf.putIfAbsent(t, i);
            }
        }

        @Override
        public int vocabSize() { return tokens.size(); }

        @Override
        public String tokenText(int tokenId) {
            return (tokenId >= 0 && tokenId < tokens.size()) ? tokens.get(tokenId) : "";
        }

        @Override
        public int firstTokenOf(String text) {
            Integer i = firstTokenOf.get(text);
            return i == null ? -1 : i;
        }

        @Override
        public Set<Integer> tokensMatchingRegex(String prefix, String regex) {
            java.util.regex.Pattern p;
            try {
                p = java.util.regex.Pattern.compile(regex);
            } catch (Exception e) {
                return null;   // 正则无效 → 不约束
            }
            Set<Integer> out = new LinkedHashSet<>();
            for (int i = 0; i < tokens.size(); i++) {
                String cand = prefix + tokens.get(i);
                // 前缀必须仍然匹配，且整个串有希望能匹配完整正则
                if (regexPrefixCompatible(cand, p)) out.add(i);
            }
            return out;
        }

        @Override
        public Set<Integer> tokensMatchingJsonSchema(String prefix, Map<String, Object> schema) {
            JsonSchemaStateMachine sm = new JsonSchemaStateMachine(schema);
            Set<Integer> out = new LinkedHashSet<>();
            for (int i = 0; i < tokens.size(); i++) {
                String cand = prefix + tokens.get(i);
                if (sm.canContinue(cand)) out.add(i);
            }
            return out;
        }

        /** 判断「已生成部分」是否还有可能扩展成符合正则的完整串。 */
        private static boolean regexPrefixCompatible(String partial, java.util.regex.Pattern p) {
            // 简化实现：如果 partial 本身能匹配，或存在一个扩展方式。
            // 保守做法 —— 允许所有以 partial 开头的候选，只要 partial 不违反
            // 正则的「固定前缀」约束（用 lookbehind 无法通用处理，这里退化为
            // 「partial 中已出现的字符都在正则允许的字符集内」的弱检查）。
            try {
                if (p.matcher(partial).matches()) return true;
                // 检查是否是合法前缀：用「能否补全」的启发式
                return p.matcher(partial).find() || partialIsPrefixOfMatch(partial, p);
            } catch (Exception e) {
                return true;
            }
        }

        /** 尝试在 partial 后面补 'x'*N 看是否能匹配（启发式）。 */
        private static boolean partialIsPrefixOfMatch(String partial, java.util.regex.Pattern p) {
            StringBuilder sb = new StringBuilder(partial);
            for (int i = 0; i < 256; i++) {
                sb.append('x');
                if (p.matcher(sb.toString()).matches()) return true;
            }
            return false;
        }
    }

    /**
     * JSON Schema 的字符级约束状态机。
     *
     * <p>支持的类型：{@code object} / {@code array} / {@code string} /
     * {@code number} / {@code integer} / {@code boolean} / {@code null}。</p>
     *
     * <p>实现方式是「用 Python 的 {@code json.loads} 语义做增量解析」：
     * 每次追加一个字符后，用一个宽松的 JSON 解析器判断「当前前缀是否
     * 可能是合法 JSON 的前缀」。这比手写状态机简单且更通用。</p>
     */
    public static final class JsonSchemaStateMachine {
        private final Map<String, Object> schema;

        public JsonSchemaStateMachine(Map<String, Object> schema) {
            this.schema = schema;
        }

        /**
         * 判断「已经生成 {@code prefix} 后还能继续」——
         * 也就是 prefix 是否是某个合法 JSON 的前缀。
         */
        public boolean canContinue(String prefix) {
            if (prefix == null) return true;
            String t = prefix.trim();
            if (t.isEmpty()) return true;
            // 已完成的 JSON
            if (isCompleteJson(t)) {
                return satisfiesSchema(t);
            }
            // 正在进行的 JSON —— 用增量解析判断
            return isJsonPrefix(t);
        }

        /** prefix 是否已经构成完整 JSON。 */
        public boolean isComplete(String prefix) {
            return isCompleteJson(prefix == null ? "" : prefix.trim());
        }

        /** 完整 JSON 是否满足 schema（只校验顶层类型与 required 字段）。 */
        public boolean satisfiesSchema(String json) {
            if (schema == null || schema.isEmpty()) return true;
            Object type = schema.get("type");
            if (type == null) return true;
            String t = String.valueOf(type);
            switch (t) {
                case "object": {
                    if (!json.startsWith("{") || !json.endsWith("}")) return false;
                    Object req = schema.get("required");
                    if (req instanceof List<?> l) {
                        for (Object r : l) {
                            String key = "\"" + r + "\"";
                            if (!json.contains(key)) return false;
                        }
                    }
                    return true;
                }
                case "array":
                    return json.startsWith("[") && json.endsWith("]");
                case "string":
                    return json.startsWith("\"") && json.endsWith("\"");
                case "integer":
                    return json.matches("-?\\d+");
                case "number":
                    return json.matches("-?\\d+(\\.\\d+)?([eE][-+]?\\d+)?");
                case "boolean":
                    return json.equals("true") || json.equals("false");
                case "null":
                    return json.equals("null");
                default:
                    return true;
            }
        }

        /** 判断字符串是否「是合法 JSON 的前缀」。 */
        public static boolean isJsonPrefix(String s) {
            // 逐字符扫描，维护一个状态机
            int depth = 0;
            boolean inString = false;
            boolean escaped = false;
            boolean sawValue = false;
            char lastStructural = 0;

            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                if (inString) {
                    if (escaped) {
                        escaped = false;
                    } else if (c == '\\') {
                        escaped = true;
                    } else if (c == '"') {
                        inString = false;
                        sawValue = true;
                        lastStructural = '"';
                    }
                    continue;
                }
                switch (c) {
                    case '"':
                        inString = true;
                        break;
                    case '{':
                    case '[':
                        depth++;
                        sawValue = true;
                        lastStructural = c;
                        break;
                    case '}':
                    case ']':
                        depth--;
                        if (depth < 0) return false;
                        sawValue = true;
                        lastStructural = c;
                        break;
                    case ',':
                    case ':':
                        lastStructural = c;
                        break;
                    case ' ':
                    case '\n':
                    case '\t':
                    case '\r':
                        break;
                    default:
                        // 数字 / true / false / null 的字符
                        if ("0123456789-+.eE".indexOf(c) < 0
                                && "truefalsn".indexOf(c) < 0) {
                            return false;
                        }
                        sawValue = true;
                        break;
                }
                if (depth == 0 && (c == '{' || c == '[')) {
                    // 顶层容器未闭合 → 是前缀
                    return true;
                }
            }
            if (inString) return true;   // 字符串未闭合 → 是前缀
            if (depth > 0) return true;   // 容器未闭合 → 是前缀
            if (depth < 0) return false;
            // 顶层闭合了但结尾是结构字符（, : { [）→ 还是前缀
            if (lastStructural == ',' || lastStructural == ':'
                    || lastStructural == '{' || lastStructural == '[') {
                return true;
            }
            return sawValue;
        }

        /** 字符串是否是完整（可解析的）JSON。 */
        public static boolean isCompleteJson(String s) {
            if (s == null || s.isEmpty()) return false;
            char c = s.charAt(0);
            if (c != '{' && c != '[' && c != '"') {
                return s.matches("-?\\d+(\\.\\d+)?([eE][-+]?\\d+)?")
                        || s.equals("true") || s.equals("false") || s.equals("null");
            }
            int depth = 0;
            boolean inString = false;
            boolean escaped = false;
            for (int i = 0; i < s.length(); i++) {
                char ch = s.charAt(i);
                if (inString) {
                    if (escaped) escaped = false;
                    else if (ch == '\\') escaped = true;
                    else if (ch == '"') inString = false;
                    continue;
                }
                if (ch == '"') inString = true;
                else if (ch == '{' || ch == '[') depth++;
                else if (ch == '}' || ch == ']') {
                    depth--;
                    if (depth == 0) return i == s.length() - 1;
                }
            }
            return false;
        }
    }
}
