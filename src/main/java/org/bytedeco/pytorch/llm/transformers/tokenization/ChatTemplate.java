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
package org.bytedeco.pytorch.llm.transformers.tokenization;

import org.bytedeco.pytorch.utils.json.Json;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Minimal chat templates for Instruct models (no full Jinja engine).
 *
 * <p>Supported flavors:
 * <ul>
 *   <li>{@code qwen} — ChatML {@code <|im_start|>role\n…<|im_end|>}</li>
 *   <li>{@code llama3} — Llama-3 header style</li>
 *   <li>{@code glm} — GLM-Edge {@code <|system|>}/{@code <|user|>}/{@code <|assistant|>}</li>
 *   <li>{@code raw} — concatenate content only</li>
 * </ul>
 */
public final class ChatTemplate {

    public enum Flavor {
        QWEN, LLAMA3, MISTRAL, GLM, RAW, CUSTOM,
        // ★ 新增家族（对应 ChatTemplateRegistry 里的 Family）★
        /** Llama 2：{@code [INST] ... [/INST]} + {@code <<SYS>>}。 */
        LLAMA2,
        /** Gemma：{@code <start_of_turn>role\ncontent<end_of_turn>}。 */
        GEMMA,
        /** Phi：{@code <|user|>\ncontent<|end|>\n<|assistant|>\n}。 */
        PHI,
        /** Falcon：{@code User: ...\nAssistant:}。 */
        FALCON,
        /** Command-R / Cohere：{@code <|START_OF_TURN_TOKEN|><|USER_TOKEN|>...}。 */
        COMMAND_R,
        /** Alpaca 系：{@code ### Instruction:\n...\n### Response:\n}。 */
        ALPACA
    }

    private final Flavor flavor;
    /** Raw Jinja (or ChatML) template when {@link Flavor#CUSTOM}. */
    private final String customTemplate;

    public ChatTemplate(Flavor flavor) {
        this(flavor, null);
    }

    public ChatTemplate(Flavor flavor, String customTemplate) {
        this.flavor = flavor == null ? Flavor.RAW : flavor;
        this.customTemplate = customTemplate;
    }

    public static ChatTemplate qwen() { return new ChatTemplate(Flavor.QWEN); }
    public static ChatTemplate llama3() { return new ChatTemplate(Flavor.LLAMA3); }
    public static ChatTemplate llama2() { return new ChatTemplate(Flavor.LLAMA2); }
    public static ChatTemplate mistral() { return new ChatTemplate(Flavor.MISTRAL); }
    public static ChatTemplate glm() { return new ChatTemplate(Flavor.GLM); }
    public static ChatTemplate gemma() { return new ChatTemplate(Flavor.GEMMA); }
    public static ChatTemplate phi() { return new ChatTemplate(Flavor.PHI); }
    public static ChatTemplate falcon() { return new ChatTemplate(Flavor.FALCON); }
    public static ChatTemplate commandR() { return new ChatTemplate(Flavor.COMMAND_R); }
    public static ChatTemplate alpaca() { return new ChatTemplate(Flavor.ALPACA); }
    public static ChatTemplate raw() { return new ChatTemplate(Flavor.RAW); }

    /**
     * 按模板表里的名字取模板（{@link ChatTemplateRegistry}）。
     *
     * @param name 模板名，例如 {@code "qwen3"} / {@code "deepseek_r1"}
     */
    public static ChatTemplate byName(String name) {
        ChatTemplateRegistry.Spec spec = ChatTemplateRegistry.get(name);
        if (spec == null) return raw();
        return switch (spec.family()) {
            case CHATML -> qwen();
            case LLAMA3 -> llama3();
            case LLAMA2 -> llama2();
            case MISTRAL -> mistral();
            case GEMMA -> gemma();
            case PHI -> phi();
            case FALCON -> falcon();
            case COMMAND_R -> commandR();
            case ALPACA -> alpaca();
            case RAW -> raw();
        };
    }

    /**
     * 按模型名自动推断模板。
     *
     * @param modelName 模型目录名 / {@code model_type} / 架构名
     */
    public static ChatTemplate forModelName(String modelName) {
        return byName(ChatTemplateRegistry.detectName(modelName));
    }

    /**
     * HuggingFace {@code tokenizer.chat_template = jinja}. Stores the raw string
     * (including TRL {@code {% generation %}} markers) and renders a ChatML /
     * Llama-3 / Mistral subset. Not a full Jinja VM — see {@link #applyCustom}.
     */
    public static ChatTemplate custom(String jinja) {
        return new ChatTemplate(Flavor.CUSTOM, jinja);
    }

    public static ChatTemplate forModelType(PretrainedConfig.ModelType type) {
        if (type == null) return raw();
        return switch (type) {
            case QWEN -> qwen();
            case LLAMA -> llama3();
            case MISTRAL -> mistral();
            case GLM -> glm();
            default -> raw();
        };
    }

    /**
     * 从模型目录名 / 架构名推断模板（不看任何文件）。
     *
     * <p>用于「产物目录里只有 gguf / onnx / pt2，没有 tokenizer_config.json」
     * 的场景 —— 那时只能靠目录名里的模型名来推断模板家族。</p>
     */
    public static ChatTemplate detectByModelName(String modelName) {
        return forModelName(modelName);
    }

    /** Detect from tokenizer_config.json chat_template string or model type. */
    public static ChatTemplate detect(Path dir, PretrainedConfig cfg) {
        Path tc = dir.resolve("tokenizer_config.json");
        if (Files.isRegularFile(tc)) {
            try {
                String raw = Files.readString(tc, StandardCharsets.UTF_8);
                Map<String, Object> m = Json.decodeObject(raw);
                Object ct = m.get("chat_template");
                if (ct != null) {
                    String s = String.valueOf(ct).toLowerCase(Locale.ROOT);
                    if (s.contains("im_start") || s.contains("chatml")) return qwen();
                    if (s.contains("<|user|>") || s.contains("<|assistant|>") || s.contains("glm")) return glm();
                    if (s.contains("start_header_id") || s.contains("llama")) return llama3();
                    if (s.contains("[INST]") || s.contains("mistral")) return mistral();
                    if (s.contains("start_of_turn") || s.contains("gemma")) return gemma();
                    if (s.contains("<|user|>") || s.contains("phi")) return phi();
                }
            } catch (IOException ignored) {}
        }
        // ★ 兜底：tokenizer_config 里没有 chat_template（GGUF / 第三方转换版
        //   经常这样）时，用**目录名 / model_type** 去内置模板表里查。★
        if (cfg != null && cfg.modelType() != null) {
            String byType = ChatTemplateRegistry.detectName(cfg.modelType().name());
            if (!"chatml".equals(byType)) {
                return byName(byType);
            }
        }
        if (dir != null && dir.getFileName() != null) {
            String byDir = ChatTemplateRegistry.detectName(dir.getFileName().toString());
            if (!"chatml".equals(byDir)) {
                return byName(byDir);
            }
        }
        return forModelType(cfg == null ? null : cfg.modelType());
    }

    /**
     * @param messages list of {@code {role, content}} maps
     * @param addGenerationPrompt append assistant header for generation
     */
    public String apply(List<Map<String, String>> messages, boolean addGenerationPrompt) {
        Objects.requireNonNull(messages, "messages");
        return switch (flavor) {
            case QWEN -> applyQwen(messages, addGenerationPrompt);
            case LLAMA3 -> applyLlama3(messages, addGenerationPrompt);
            case LLAMA2 -> applyLlama2(messages, addGenerationPrompt);
            case MISTRAL -> applyMistral(messages, addGenerationPrompt);
            case GLM -> applyGlm(messages, addGenerationPrompt);
            case GEMMA -> applyGemma(messages, addGenerationPrompt);
            case PHI -> applyPhi(messages, addGenerationPrompt);
            case FALCON -> applyFalcon(messages, addGenerationPrompt);
            case COMMAND_R -> applyCommandR(messages, addGenerationPrompt);
            case ALPACA -> applyAlpaca(messages, addGenerationPrompt);
            case RAW -> applyRaw(messages);
            case CUSTOM -> applyCustom(messagesToObject(messages), addGenerationPrompt).text();
        };
    }

    // ==================================================================
    // 思考型模型（thinking model）开关
    // ==================================================================

    /**
     * 是否关闭「思考模式」。
     *
     * <p>Qwen3 / DeepSeek-R1 这类<b>混合推理模型</b>默认会先输出一段
     * {@code <think>...</think>} 思考链，再给正式答案。官方 chat template
     * 里对应的是 {@code enable_thinking=false}：
     * <pre>
     *   {%- if add_generation_prompt %}
     *       {{- 'assistant\n' }}
     *       {%- if enable_thinking is defined and enable_thinking is false %}
     *           {{- '&lt;think&gt;\n\n&lt;/think&gt;\n\n' }}
     *       {%- endif %}
     *   {%- endif %}
     * </pre>
     *
     * <p>评测场景必须关掉：思考链会把 {@code max_new_tokens} 全部吃掉
     * （实测 48 token 全在 {@code <think>} 里），正式答案一个 token 都
     * 吐不出来，命中率直接归零。</p>
     */
    private boolean disableThinking = false;

    /**
     * 关闭 / 开启思考模式。
     *
     * <p>关闭时会在 assistant 头后面插入空的 {@code <think></think>}，
     * 等价于官方模板的 {@code enable_thinking=false}。</p>
     *
     * @param disable true = 关闭思考模式
     * @return this
     */
    public ChatTemplate disableThinking(boolean disable) {
        this.disableThinking = disable;
        return this;
    }

    /** 当前是否处于「关闭思考模式」状态。 */
    public boolean isThinkingDisabled() {
        return disableThinking;
    }

    /**
     * 生成 prompt。
     *
     * <p>在 {@link #apply(List, boolean)} 的基础上，额外处理思考型模型：
     * 关闭思考时在 assistant 头后面补一个空的 {@code <think></think>}。</p>
     *
     * @param messages            消息列表
     * @param addGenerationPrompt 是否追加 assistant 头
     * @return prompt 字符串
     */
    public String applyPrompt(List<Map<String, String>> messages, boolean addGenerationPrompt) {
        String p = apply(messages, addGenerationPrompt);
        if (!disableThinking || !addGenerationPrompt) {
            return p;
        }
        // 只对「末尾是 assistant\n」这种结构的 prompt 生效（ChatML 家族）。
        if (!p.endsWith("assistant\n")) {
            return p;
        }
        return p + "<think>\n\n</think>\n\n";
    }

    /**
     * Apply to {@code List<Map<String,Object>>} messages (HF conversational
     * rows whose {@code content} may be a nested list).
     */
    @SuppressWarnings("unchecked")
    public String applyObject(List<? extends Map<String, ?>> messages, boolean addGenerationPrompt) {
        Objects.requireNonNull(messages, "messages");
        List<Map<String, Object>> obj = new ArrayList<>(messages.size());
        for (Map<String, ?> m : messages) {
            obj.add((Map<String, Object>) (Map<?, ?>) m);
        }
        if (flavor == Flavor.CUSTOM) {
            return applyCustom(obj, addGenerationPrompt).text();
        }
        List<Map<String, String>> str = new ArrayList<>(obj.size());
        for (Map<String, Object> m : obj) {
            Map<String, String> row = new java.util.LinkedHashMap<>();
            row.put("role", roleOfMultimodal(m));
            Object c = m.get("content");
            row.put("content", c == null ? "" : String.valueOf(c instanceof List ? flattenTextContent(c) : c));
            str.add(row);
        }
        return apply(str, addGenerationPrompt);
    }

    public String apply(List<Map<String, String>> messages) {
        return apply(messages, true);
    }

    /**
     * Apply chat template with multimodal content support.
     *
     * <p>Messages can contain nested content with text, images, videos, audio.
     *
     * @param messages List of message maps with role and content
     * @param addGenerationPrompt append assistant header for generation
     */
    @SuppressWarnings("unchecked")
    public String applyMultimodal(List<Map<String, Object>> messages, boolean addGenerationPrompt) {
        Objects.requireNonNull(messages, "messages");
        return switch (flavor) {
            case QWEN -> applyQwenMultimodal(messages, addGenerationPrompt);
            case LLAMA3 -> applyLlama3Multimodal(messages, addGenerationPrompt);
            case MISTRAL -> applyMistralMultimodal(messages, addGenerationPrompt);
            case GLM -> applyGlmMultimodal(messages, addGenerationPrompt);
            // ★ 新增家族的多模态版本：结构与文本版一致，
            //   视觉占位符按各自家族的习惯插入。★
            case LLAMA2 -> applyTextAsMultimodal(messages, addGenerationPrompt);
            case GEMMA -> applyTextAsMultimodal(messages, addGenerationPrompt);
            case PHI -> applyTextAsMultimodal(messages, addGenerationPrompt);
            case FALCON -> applyTextAsMultimodal(messages, addGenerationPrompt);
            case COMMAND_R -> applyTextAsMultimodal(messages, addGenerationPrompt);
            case ALPACA -> applyTextAsMultimodal(messages, addGenerationPrompt);
            case RAW -> applyRawMultimodal(messages);
            case CUSTOM -> applyCustom(messages, addGenerationPrompt).text();
        };
    }

    /**
     * 把多模态消息退化成纯文本渲染。
     *
     * <p>这些家族（Llama 2 / Gemma / Phi / Falcon / Command-R / Alpaca）的
     * 官方模板要么没有视觉占位符，要么与文本版结构完全一致，所以直接复用
     * 文本渲染逻辑即可 —— 图像部分会被当成普通文本内容丢掉。</p>
     */
    private String applyTextAsMultimodal(List<Map<String, Object>> messages, boolean addGen) {
        List<Map<String, String>> flat = new java.util.ArrayList<>(messages.size());
        for (Map<String, Object> m : messages) {
            Map<String, String> one = new java.util.LinkedHashMap<>();
            one.put("role", roleOfMultimodal(m));
            Object content = m.get("content");
            if (content instanceof List) {
                StringBuilder sb = new StringBuilder();
                for (Object item : (List<?>) content) {
                    if (item instanceof Map) {
                        Object t = ((Map<?, ?>) item).get("type");
                        if ("text".equals(String.valueOf(t))) {
                            sb.append(((Map<?, ?>) item).get("text"));
                        } else if ("image".equals(String.valueOf(t))) {
                            sb.append("[image]");
                        }
                    }
                }
                one.put("content", sb.toString());
            } else {
                one.put("content", content == null ? "" : String.valueOf(content));
            }
            flat.add(one);
        }
        return apply(flat, addGen);
    }

    public String applyMultimodal(List<Map<String, Object>> messages) {
        return applyMultimodal(messages, true);
    }

    private static String roleOfMultimodal(Map<String, Object> m) {
        Object r = m.get("role");
        return r == null ? "user" : String.valueOf(r);
    }

    @SuppressWarnings("unchecked")
    private static String applyQwenMultimodal(List<Map<String, Object>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        // 与 applyQwen 一致：首条不是 system 时补默认系统提示。
        if (!messages.isEmpty() && !"system".equals(roleOfMultimodal(messages.get(0)))) {
            sb.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
        }
        for (Map<String, Object> msg : messages) {
            sb.append("<|im_start|>").append(roleOfMultimodal(msg)).append('\n');

            Object content = msg.get("content");
            if (content instanceof List) {
                List<Map<String, Object>> contentList = (List<Map<String, Object>>) content;
                for (Map<String, Object> item : contentList) {
                    String type = String.valueOf(item.get("type"));
                    switch (type) {
                        // HF 的 Qwen2.5-VL chat_template 对图像输出
                        //   <|vision_start|><|image_pad|><|vision_end|>
                        // 处理器再把中间的 <|image_pad|> 展开成 N 个视觉 token。
                        case "text" -> sb.append(item.get("text"));
                        case "image" -> sb.append("<|vision_start|><|image_pad|><|vision_end|>");
                        case "video" -> sb.append("<|vision_start|><|video_pad|><|vision_end|>");
                        case "audio" -> sb.append("<|audio_pad|>");
                    }
                }
            } else {
                sb.append(content);
            }
            sb.append("<|im_end|>\n");
        }
        if (addGen) {
            sb.append("<|im_start|>assistant\n");
        }
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static String applyLlama3Multimodal(List<Map<String, Object>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        sb.append("<|begin_of_text|>");
        for (Map<String, Object> msg : messages) {
            String role = roleOfMultimodal(msg);
            sb.append("<|start_header_id|>").append(role).append("<|end_header_id|>\n\n");

            Object content = msg.get("content");
            if (content instanceof List) {
                List<Map<String, Object>> contentList = (List<Map<String, Object>>) content;
                for (Map<String, Object> item : contentList) {
                    String type = String.valueOf(item.get("type"));
                    if ("text".equals(type)) {
                        sb.append(item.get("text"));
                    } else if ("image".equals(type)) {
                        sb.append("<|image|>");
                    }
                }
            } else {
                sb.append(content);
            }
            sb.append("<|eot_id|>");
        }
        if (addGen) {
            sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static String applyMistralMultimodal(List<Map<String, Object>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        String system = null;
        for (Map<String, Object> msg : messages) {
            String role = roleOfMultimodal(msg);
            if ("system".equals(role)) {
                Object content = msg.get("content");
                system = content instanceof String ? String.valueOf(content) : "";
                continue;
            }
            if ("user".equals(role)) {
                sb.append("[INST] ");
                if (system != null) {
                    sb.append(system).append("\n\n");
                    system = null;
                }
                Object content = msg.get("content");
                if (content instanceof List) {
                    List<Map<String, Object>> contentList = (List<Map<String, Object>>) content;
                    for (Map<String, Object> item : contentList) {
                        if ("text".equals(String.valueOf(item.get("type")))) {
                            sb.append(item.get("text"));
                        }
                    }
                } else {
                    sb.append(content);
                }
                sb.append(" [/INST]");
            } else if ("assistant".equals(role)) {
                Object content = msg.get("content");
                if (content instanceof List) {
                    List<Map<String, Object>> contentList = (List<Map<String, Object>>) content;
                    for (Map<String, Object> item : contentList) {
                        if ("text".equals(String.valueOf(item.get("type")))) {
                            sb.append(' ').append(item.get("text"));
                        }
                    }
                } else {
                    sb.append(' ').append(content);
                }
                sb.append("</s>");
            }
        }
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static String applyGlmMultimodal(List<Map<String, Object>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, Object> msg : messages) {
            String role = roleOfMultimodal(msg);
            String tag = switch (role) {
                case "system" -> "<|system|>";
                case "assistant" -> "<|assistant|>";
                case "observation" -> "<|observation|>";
                default -> "<|user|>";
            };
            sb.append(tag).append('\n');

            Object content = msg.get("content");
            if (content instanceof List) {
                List<Map<String, Object>> contentList = (List<Map<String, Object>>) content;
                for (Map<String, Object> item : contentList) {
                    String type = String.valueOf(item.get("type"));
                    if ("text".equals(type)) {
                        sb.append(item.get("text"));
                    } else if ("image".equals(type)) {
                        sb.append("<|image|>");
                    }
                }
            } else {
                sb.append(content);
            }
        }
        if (addGen) {
            sb.append("<|assistant|>\n");
        }
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static String applyRawMultimodal(List<Map<String, Object>> messages) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, Object> msg : messages) {
            if (sb.length() > 0) sb.append('\n');

            Object content = msg.get("content");
            if (content instanceof List) {
                List<Map<String, Object>> contentList = (List<Map<String, Object>>) content;
                for (Map<String, Object> item : contentList) {
                    if ("text".equals(String.valueOf(item.get("type")))) {
                        sb.append(item.get("text"));
                    }
                }
            } else {
                sb.append(content);
            }
        }
        return sb.toString();
    }

    private static String roleOf(Map<String, String> m) {
        String r = m.get("role");
        return r == null ? "user" : r;
    }

    private static String contentOf(Map<String, String> m) {
        String c = m.get("content");
        return c == null ? "" : c;
    }

    private static String applyQwen(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        // HF 的 Qwen2.5-VL chat_template 会在「第一条不是 system 的消息」之前
        // 自动插入 "You are a helpful assistant." 这条系统提示。
        // 少了它，instruct 模型的输出会明显退化（top-1 token 都可能变）。
        if (!messages.isEmpty() && !"system".equals(roleOf(messages.get(0)))) {
            sb.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
        }
        for (Map<String, String> msg : messages) {
            sb.append("<|im_start|>").append(roleOf(msg)).append('\n')
              .append(contentOf(msg)).append("<|im_end|>\n");
        }
        if (addGen) {
            sb.append("<|im_start|>assistant\n");
        }
        return sb.toString();
    }

    private static String applyLlama3(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        sb.append("<|begin_of_text|>");
        for (Map<String, String> msg : messages) {
            sb.append("<|start_header_id|>").append(roleOf(msg)).append("<|end_header_id|>\n\n")
              .append(contentOf(msg)).append("<|eot_id|>");
        }
        if (addGen) {
            sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        return sb.toString();
    }

    /**
     * Llama 2 格式：{@code <s>[INST] <<SYS>>\n{sys}\n<</SYS>>\n\n{user} [/INST] {assistant} </s>}。
     *
     * <p>system 消息会被塞进第一条 user 消息的 {@code <<SYS>>} 块里 ——
     * 这是 Llama 2 官方模板的做法。</p>
     */
    private static String applyLlama2(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder("<s>");
        String system = null;
        for (Map<String, String> msg : messages) {
            if ("system".equals(roleOf(msg))) {
                system = contentOf(msg);
                break;
            }
        }
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            if ("system".equals(role)) continue;
            if ("user".equals(role)) {
                sb.append("[INST] ");
                if (system != null) {
                    sb.append("<<SYS>>\n").append(system).append("\n<</SYS>>\n\n");
                    system = null;
                }
                sb.append(contentOf(msg)).append(" [/INST]");
            } else if ("assistant".equals(role)) {
                sb.append(' ').append(contentOf(msg)).append(" </s>");
            }
        }
        if (addGen) {
            sb.append(' ');
        }
        return sb.toString();
    }

    /**
     * Gemma 格式：{@code <bos><start_of_turn>role\ncontent<end_of_turn>\n}。
     *
     * <p>Gemma 的模板会把 system 消息改写成 role=user（HF 官方就是这么做的，
     * 因为 Gemma 没有 system 角色）。</p>
     */
    private static String applyGemma(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder("<bos>");
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            // Gemma 没有 system 角色 —— HF 模板把 system 当成 user 的一部分。
            String marker = "system".equals(role) ? "user" : role;
            sb.append("<start_of_turn>").append(marker).append('\n')
              .append(contentOf(msg)).append("<end_of_turn>\n");
        }
        if (addGen) {
            sb.append("<start_of_turn>model\n");
        }
        return sb.toString();
    }

    /**
     * Phi-3 / Phi-4 格式：{@code <|user|>\ncontent<|end|>\n<|assistant|>\n}。
     *
     * <p>Phi 的 system 消息用 {@code <|system|>} 标记，其余用
     * {@code <|user|>} / {@code <|assistant|>}，每条以 {@code <|end|>} 收尾。</p>
     */
    private static String applyPhi(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            String marker = switch (role) {
                case "system" -> "<|system|>";
                case "assistant" -> "<|assistant|>";
                default -> "<|user|>";
            };
            sb.append(marker).append('\n').append(contentOf(msg)).append("<|end|>\n");
        }
        if (addGen) {
            sb.append("<|assistant|>\n");
        }
        return sb.toString();
    }

    /**
     * Falcon 格式：{@code User: ...\nAssistant: ...}。
     */
    private static String applyFalcon(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            String label = switch (role) {
                case "system" -> "System";
                case "assistant" -> "Assistant";
                default -> "User";
            };
            sb.append(label).append(": ").append(contentOf(msg)).append('\n');
        }
        if (addGen) {
            sb.append("Assistant:");
        }
        return sb.toString();
    }

    /**
     * Command-R / Cohere 格式：
     * {@code <|START_OF_TURN_TOKEN|><|USER_TOKEN|>content<|END_OF_TURN_TOKEN|>}。
     */
    private static String applyCommandR(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            String token = switch (role) {
                case "system" -> "<|SYSTEM_TOKEN|>";
                case "assistant" -> "<|CHATBOT_TOKEN|>";
                default -> "<|USER_TOKEN|>";
            };
            sb.append("<|START_OF_TURN_TOKEN|>").append(token)
              .append(contentOf(msg)).append("<|END_OF_TURN_TOKEN|>");
        }
        if (addGen) {
            sb.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
        }
        return sb.toString();
    }

    /**
     * Alpaca 系格式（Orion / Solar）：
     * {@code ### Instruction:\n...\n\n### Response:\n}。
     *
     * <p>只有<b>第一条</b>消息走 Instruction 段，后续的 user 轮次作为新的
     * Instruction 段追加 —— 不能每条 user 都开一段，否则系统提示和用户
     * 输入会被渲染成两个并列的 Instruction，与官方模板不符。</p>
     */
    private static String applyAlpaca(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        boolean first = true;
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            if ("assistant".equals(role)) {
                sb.append("### Response:\n").append(contentOf(msg)).append("\n\n");
                first = true;
            } else {
                // system / user 都进 Instruction 段；第一条之后不再重复开段，
                // 而是把后续 user 直接续在同一段里。
                if (first) {
                    sb.append("### Instruction:\n");
                    first = false;
                }
                sb.append(contentOf(msg)).append("\n\n");
            }
        }
        if (addGen) {
            sb.append("### Response:\n");
        }
        return sb.toString();
    }

    private static String applyMistral(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        String system = null;
        for (Map<String, String> msg : messages) {
            if ("system".equals(roleOf(msg))) {
                system = contentOf(msg);
                break;
            }
        }
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            if ("system".equals(role)) continue;
            if ("user".equals(role)) {
                sb.append("[INST] ");
                if (system != null) {
                    sb.append(system).append("\n\n");
                    system = null; // only once
                }
                sb.append(contentOf(msg)).append(" [/INST]");
            } else if ("assistant".equals(role)) {
                sb.append(' ').append(contentOf(msg)).append("</s>");
            }
        }
        // addGen: mistral expects model to continue after [/INST]
        return sb.toString();
    }

    /**
     * GLM-Edge / ChatGLM chat format from tokenizer chat_template:
     * {@code <|system|>\n…\n<|user|>\n…\n<|assistant|>\n…}
     */
    private static String applyGlm(List<Map<String, String>> messages, boolean addGen) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, String> msg : messages) {
            String role = roleOf(msg);
            String tag = switch (role) {
                case "system" -> "<|system|>";
                case "assistant" -> "<|assistant|>";
                case "observation" -> "<|observation|>";
                default -> "<|user|>";
            };
            sb.append(tag).append('\n').append(contentOf(msg));
        }
        if (addGen) {
            sb.append("<|assistant|>\n");
        }
        return sb.toString();
    }

    private static String applyRaw(List<Map<String, String>> messages) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, String> msg : messages) {
            if (sb.length() > 0) sb.append('\n');
            sb.append(contentOf(msg));
        }
        return sb.toString();
    }

    public Flavor flavor() {
        return flavor;
    }

    /** Raw Jinja / ChatML string when this instance was built via {@link #custom}. */
    public String customTemplate() {
        return customTemplate;
    }

    /**
     * Result of applying a custom (Jinja-subset) template.
     *
     * @param text rendered prompt
     * @param generationCharSpans {@code [start, end)} character offsets of
     *        assistant completions marked by {@code {% generation %}} (or, when
     *        the template has no such tags, every assistant turn)
     */
    public record ChatTemplateResult(String text, List<int[]> generationCharSpans) {}

    /**
     * Minimal renderer for TRL SFT {@code assistant_only_loss}.
     *
     * <p>Not a full Jinja VM. Supported subset (matches the Qwen-2.5 modified
     * template in the SFT tutorial and transformers#34172):
     * <ul>
     *   <li>ChatML ({@code <|im_start|>role\\ncontent<|im_end|>})</li>
     *   <li>Llama-3 ({@code <|start_header_id|>})</li>
     *   <li>Mistral {@code [INST]}</li>
     *   <li>{@code {% generation %}...{% endgeneration %}} spans used as the
     *       completion mask</li>
     * </ul>
     * The {@code {% if tools %}} branch is not expanded; calling with a
     * non-empty {@code tools} key throws.
     */
    public ChatTemplateResult applyCustom(List<Map<String, Object>> messages, boolean addGenerationPrompt) {
        Objects.requireNonNull(messages, "messages");
        for (Map<String, Object> m : messages) {
            if (m != null && m.containsKey("tools") && m.get("tools") != null) {
                throw new IllegalArgumentException(
                        "Custom chat template tools branch is not implemented; strip tools from messages");
            }
        }
        String tmpl = customTemplate == null ? "" : customTemplate;
        String lower = tmpl.toLowerCase(Locale.ROOT);
        if (lower.contains("[inst]") || lower.contains("mistral")) {
            String text = applyMistral(toStringMessages(messages), addGenerationPrompt);
            return new ChatTemplateResult(text, assistantSpansMistral(text));
        }
        if (lower.contains("start_header_id") || lower.contains("<|begin_of_text|>")) {
            String text = applyLlama3(toStringMessages(messages), addGenerationPrompt);
            return new ChatTemplateResult(text, assistantSpansLlama3(text));
        }
        // Default: Qwen ChatML. Honor {% generation %} by recording assistant turns.
        return renderQwenWithGenerationSpans(messages, addGenerationPrompt, tmpl.contains("{% generation %}"));
    }

    private static ChatTemplateResult renderQwenWithGenerationSpans(
            List<Map<String, Object>> messages, boolean addGen, boolean hasGenerationTag) {
        StringBuilder sb = new StringBuilder();
        List<int[]> spans = new ArrayList<>();
        for (Map<String, Object> msg : messages) {
            String role = roleOfMultimodal(msg);
            String content = flattenTextContent(msg.get("content"));
            sb.append("<|im_start|>").append(role).append('\n');
            int contentStart = sb.length();
            sb.append(content).append("<|im_end|>\n");
            if ("assistant".equals(role)) {
                // Span covers assistant content (and we include the following im_end
                // so the EOS of the completion is trained, matching TRL).
                spans.add(new int[]{contentStart, sb.length()});
            }
        }
        if (addGen) {
            sb.append("<|im_start|>assistant\n");
        }
        if (!hasGenerationTag) {
            // No {% generation %} in the stored template: still mask assistant
            // turns (TRL assistant_only_loss conversational default).
        }
        return new ChatTemplateResult(sb.toString(), spans);
    }

    private static List<int[]> assistantSpansLlama3(String text) {
        List<int[]> spans = new ArrayList<>();
        String header = "<|start_header_id|>assistant<|end_header_id|>\n\n";
        String eot = "<|eot_id|>";
        int from = 0;
        while (true) {
            int i = text.indexOf(header, from);
            if (i < 0) break;
            int start = i + header.length();
            int end = text.indexOf(eot, start);
            if (end < 0) end = text.length();
            else end += eot.length();
            spans.add(new int[]{start, end});
            from = end;
        }
        return spans;
    }

    private static List<int[]> assistantSpansMistral(String text) {
        List<int[]> spans = new ArrayList<>();
        String instEnd = "[/INST]";
        int from = 0;
        while (true) {
            int i = text.indexOf(instEnd, from);
            if (i < 0) break;
            int start = i + instEnd.length();
            int end = text.indexOf("[INST]", start);
            if (end < 0) end = text.length();
            spans.add(new int[]{start, end});
            from = end;
        }
        return spans;
    }

    @SuppressWarnings("unchecked")
    private static String flattenTextContent(Object content) {
        if (content == null) return "";
        if (content instanceof List<?> list) {
            StringBuilder sb = new StringBuilder();
            for (Object item : list) {
                if (item instanceof Map<?, ?> m) {
                    Object t = m.get("text");
                    if (t != null) sb.append(t);
                    else if (m.get("content") != null) sb.append(m.get("content"));
                } else if (item != null) {
                    sb.append(item);
                }
            }
            return sb.toString();
        }
        return String.valueOf(content);
    }

    private static List<Map<String, String>> toStringMessages(List<Map<String, Object>> messages) {
        List<Map<String, String>> out = new ArrayList<>(messages.size());
        for (Map<String, Object> m : messages) {
            Map<String, String> row = new java.util.LinkedHashMap<>();
            row.put("role", roleOfMultimodal(m));
            row.put("content", flattenTextContent(m.get("content")));
            out.add(row);
        }
        return out;
    }

    private static List<Map<String, Object>> messagesToObject(List<Map<String, String>> messages) {
        List<Map<String, Object>> out = new ArrayList<>(messages.size());
        for (Map<String, String> m : messages) {
            Map<String, Object> row = new java.util.LinkedHashMap<>();
            row.put("role", m.get("role"));
            row.put("content", m.get("content"));
            out.add(row);
        }
        return out;
    }
}
