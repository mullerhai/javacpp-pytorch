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
package org.bytedeco.pytorch.llm.llamafactory.api;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * OpenAI-compatible request / response DTOs (plain maps + helpers, no Jackson).
 *
 * <p>Wire format mirrors the subset used by LLaMA-Factory / vLLM:
 * {@code /v1/chat/completions}, {@code /v1/completions}, {@code /v1/models}.
 */
public final class OpenAiTypes {

    private OpenAiTypes() {}

    /**
     * One chat message.
     *
     * <h2>★ Multimodal content</h2>
     * <p>The OpenAI vision API replaces the plain {@code content} string with
     * an <b>array of parts</b>:
     * <pre>
     * {"role":"user","content":[
     *   {"type":"text","text":"抽取这张发票的字段"},
     *   {"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}]}
     * </pre>
     * The Java DTO keeps <b>both</b> representations: {@link #content} is the
     * flattened text (so the text-only code path is unchanged) and
     * {@link #imageUrls} holds the images in the order they appeared. The
     * text before / after each image is preserved separately, so the
     * multimodal worker can rebuild the interleaved prompt.</p>
     */
    public static final class ChatMessage {
        public final String role;
        public final String content;
        /**
         * The image URLs referenced by this message, in the order they
         * appeared in the content array. Empty for a text-only message.
         */
        public final List<String> imageUrls;
        /**
         * The text segments, interleaved with the images: segment {@code i}
         * precedes image {@code i}, and the last segment follows the last
         * image. A message with {@code n} images has {@code n + 1} segments
         * (the trailing one may be empty).
         */
        public final List<String> textSegments;

        public ChatMessage(String role, String content) {
            this(role, content, List.of(), List.of());
        }

        public ChatMessage(String role, String content,
                           List<String> imageUrls, List<String> textSegments) {
            this.role = role == null ? "user" : role;
            this.content = content == null ? "" : content;
            this.imageUrls = imageUrls == null ? List.of() : List.copyOf(imageUrls);
            this.textSegments = textSegments == null ? List.of() : List.copyOf(textSegments);
        }

        /** Whether this message carries at least one image. */
        public boolean hasImages() { return !imageUrls.isEmpty(); }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("role", role);
            m.put("content", content);
            return m;
        }

        /**
         * Parses a message.
         *
         * <p>Handles both the plain-string content and the vision
         * content-part array.</p>
         */
        @SuppressWarnings("unchecked")
        public static ChatMessage fromMap(Map<String, Object> m) {
            if (m == null) return new ChatMessage("user", "");
            String role = str(m.get("role"), "user");
            Object content = m.get("content");
            if (!(content instanceof List<?> parts)) {
                return new ChatMessage(role, str(content, ""));
            }
            // ---- the vision content array ----
            List<String> images = new ArrayList<>();
            List<String> segments = new ArrayList<>();
            StringBuilder flat = new StringBuilder();
            StringBuilder current = new StringBuilder();
            for (Object o : parts) {
                if (!(o instanceof Map<?, ?> part)) continue;
                Map<String, Object> p = (Map<String, Object>) part;
                String type = str(p.get("type"), "text");
                if ("image_url".equals(type) || "input_image".equals(type)
                        || "image".equals(type)) {
                    Object iu = p.get("image_url");
                    String url = null;
                    if (iu instanceof Map<?, ?> um) {
                        url = str(um.get("url"), null);
                    } else if (iu != null) {
                        url = str(iu, null);
                    }
                    if (url == null) {
                        // Some clients use {"type":"image_url","image_url":"…"}.
                        url = str(p.get("url"), null);
                    }
                    if (url != null && !url.isBlank()) {
                        segments.add(current.toString());
                        current.setLength(0);
                        images.add(url);
                    }
                } else {
                    String text = str(p.get("text"), "");
                    current.append(text);
                    flat.append(text);
                }
            }
            segments.add(current.toString());
            return new ChatMessage(role, flat.toString(), images, segments);
        }
    }

    public static final class ChatCompletionRequest {
        public final String model;
        public final List<ChatMessage> messages;
        public final double temperature;
        public final double topP;
        public final int maxTokens;
        public final boolean stream;
        public final String user;
        /**
         * ★ LF-8: the declared tools. Each entry is a
         * {@code {"type":"function","function":{"name":…,"description":…,
         * "parameters":{…}}}} map, exactly as in the OpenAI request body.
         */
        public final List<Map<String, Object>> tools;
        /**
         * ★ LF-8: the tool selection. {@code "auto"} lets the model decide,
         * {@code "none"} disables tool use, and a map like
         * {@code {"type":"function","function":{"name":"f"}}} forces one tool.
         */
        public final Object toolChoice;

        public ChatCompletionRequest(
                String model,
                List<ChatMessage> messages,
                double temperature,
                double topP,
                int maxTokens,
                boolean stream,
                String user) {
            this(model, messages, temperature, topP, maxTokens, stream, user, List.of(), null);
        }

        public ChatCompletionRequest(
                String model,
                List<ChatMessage> messages,
                double temperature,
                double topP,
                int maxTokens,
                boolean stream,
                String user,
                List<Map<String, Object>> tools,
                Object toolChoice) {
            this.model = model == null ? "default" : model;
            this.messages = messages == null ? List.of() : List.copyOf(messages);
            this.temperature = temperature;
            this.topP = topP;
            this.maxTokens = maxTokens;
            this.stream = stream;
            this.user = user;
            this.tools = tools == null ? List.of() : List.copyOf(tools);
            this.toolChoice = toolChoice;
        }

        /** True when the request declares at least one usable tool. */
        public boolean hasTools() { return !tools.isEmpty(); }

        @SuppressWarnings("unchecked")
        public static ChatCompletionRequest fromMap(Map<String, Object> body) {
            if (body == null) body = Map.of();
            String model = str(body.get("model"), "default");
            List<ChatMessage> msgs = new ArrayList<>();
            Object raw = body.get("messages");
            if (raw instanceof List<?> list) {
                for (Object o : list) {
                    if (o instanceof Map<?, ?> m) {
                        msgs.add(ChatMessage.fromMap((Map<String, Object>) m));
                    }
                }
            }
            double temp = dbl(body.get("temperature"), 0.95);
            double topP = dbl(body.get("top_p"), 0.7);
            int maxTok = (int) dbl(body.get("max_tokens"),
                    dbl(body.get("max_new_tokens"), 256));
            boolean stream = bool(body.get("stream"), false);
            String user = strOrNull(body.get("user"));
            // ★ LF-8: the tools and the tool choice.
            List<Map<String, Object>> tools = new ArrayList<>();
            Object rawTools = body.get("tools");
            if (rawTools instanceof List<?> list) {
                for (Object o : list) {
                    if (o instanceof Map<?, ?> m) {
                        tools.add((Map<String, Object>) m);
                    }
                }
            }
            Object toolChoice = body.get("tool_choice");
            return new ChatCompletionRequest(model, msgs, temp, topP, maxTok, stream, user,
                    tools, toolChoice);
        }
    }

    /**
     * ★ LF-8: a tool invocation parsed out of the model's output.
     */
    public static final class ToolInvocation {
        /** The tool-call id (the server assigns one when empty). */
        public final String id;
        /** The function name. */
        public final String functionName;
        /** The arguments as a JSON string. */
        public final String argumentsJson;
        /** The free-form content that accompanied the call. */
        public final String content;
        /** The prompt token count. */
        public final int promptTokens;
        /** The completion token count. */
        public final int completionTokens;

        public ToolInvocation(String id, String functionName, String argumentsJson) {
            this(id, functionName, argumentsJson, "", 0, 0);
        }

        public ToolInvocation(String id, String functionName, String argumentsJson,
                              String content, int promptTokens, int completionTokens) {
            this.id = id == null ? "" : id;
            this.functionName = functionName == null ? "" : functionName;
            this.argumentsJson = argumentsJson == null ? "{}" : argumentsJson;
            this.content = content == null ? "" : content;
            this.promptTokens = Math.max(0, promptTokens);
            this.completionTokens = Math.max(0, completionTokens);
        }
    }

    /**
     * ★ LF-8: the tool-call response builder.
     *
     * <p>Produces the OpenAI shape: a {@code tool_calls} array on the
     * assistant message, where each entry carries an {@code id}, the
     * {@code function} name and the {@code arguments} as a JSON string.</p>
     */
    public static Map<String, Object> toolCallResponse(
            String model, String content, String toolCallId,
            String functionName, String argumentsJson,
            int promptTokens, int completionTokens) {
        String id = "chatcmpl-" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", functionName);
        fn.put("arguments", argumentsJson == null ? "{}" : argumentsJson);

        Map<String, Object> call = new LinkedHashMap<>();
        call.put("id", toolCallId == null
                ? "call_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12)
                : toolCallId);
        call.put("type", "function");
        call.put("function", fn);

        Map<String, Object> message = new LinkedHashMap<>();
        message.put("role", "assistant");
        message.put("content", content == null ? "" : content);
        message.put("tool_calls", List.of(call));

        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.put("message", message);
        choice.put("finish_reason", "tool_calls");

        Map<String, Object> usage = new LinkedHashMap<>();
        usage.put("prompt_tokens", promptTokens);
        usage.put("completion_tokens", completionTokens);
        usage.put("total_tokens", promptTokens + completionTokens);

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("id", id);
        resp.put("object", "chat.completion");
        resp.put("created", System.currentTimeMillis() / 1000L);
        resp.put("model", model);
        resp.put("choices", List.of(choice));
        resp.put("usage", usage);
        return resp;
    }

    public static final class CompletionRequest {
        public final String model;
        public final String prompt;
        public final double temperature;
        public final double topP;
        public final int maxTokens;
        public final boolean stream;

        public CompletionRequest(
                String model, String prompt, double temperature, double topP,
                int maxTokens, boolean stream) {
            this.model = model == null ? "default" : model;
            this.prompt = prompt == null ? "" : prompt;
            this.temperature = temperature;
            this.topP = topP;
            this.maxTokens = maxTokens;
            this.stream = stream;
        }

        public static CompletionRequest fromMap(Map<String, Object> body) {
            if (body == null) body = Map.of();
            String prompt;
            Object p = body.get("prompt");
            if (p instanceof List<?> list && !list.isEmpty()) {
                prompt = String.valueOf(list.get(0));
            } else {
                prompt = str(p, "");
            }
            return new CompletionRequest(
                    str(body.get("model"), "default"),
                    prompt,
                    dbl(body.get("temperature"), 0.95),
                    dbl(body.get("top_p"), 0.7),
                    (int) dbl(body.get("max_tokens"), 256),
                    bool(body.get("stream"), false));
        }
    }

    public static Map<String, Object> chatCompletionResponse(
            String model, String content, int promptTokens, int completionTokens) {
        String id = "chatcmpl-" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        Map<String, Object> message = new LinkedHashMap<>();
        message.put("role", "assistant");
        message.put("content", content == null ? "" : content);

        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.put("message", message);
        choice.put("finish_reason", "stop");

        Map<String, Object> usage = new LinkedHashMap<>();
        usage.put("prompt_tokens", Math.max(0, promptTokens));
        usage.put("completion_tokens", Math.max(0, completionTokens));
        usage.put("total_tokens", Math.max(0, promptTokens) + Math.max(0, completionTokens));

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("id", id);
        resp.put("object", "chat.completion");
        resp.put("created", System.currentTimeMillis() / 1000L);
        resp.put("model", model == null ? "default" : model);
        resp.put("choices", List.of(choice));
        resp.put("usage", usage);
        return resp;
    }

    public static Map<String, Object> completionResponse(
            String model, String text, int promptTokens, int completionTokens) {
        String id = "cmpl-" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.put("text", text == null ? "" : text);
        choice.put("finish_reason", "stop");

        Map<String, Object> usage = new LinkedHashMap<>();
        usage.put("prompt_tokens", Math.max(0, promptTokens));
        usage.put("completion_tokens", Math.max(0, completionTokens));
        usage.put("total_tokens", Math.max(0, promptTokens) + Math.max(0, completionTokens));

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("id", id);
        resp.put("object", "text_completion");
        resp.put("created", System.currentTimeMillis() / 1000L);
        resp.put("model", model == null ? "default" : model);
        resp.put("choices", List.of(choice));
        resp.put("usage", usage);
        return resp;
    }

    public static Map<String, Object> modelsList(String modelId) {
        Map<String, Object> model = new LinkedHashMap<>();
        model.put("id", modelId == null ? "default" : modelId);
        model.put("object", "model");
        model.put("created", System.currentTimeMillis() / 1000L);
        model.put("owned_by", "llamafactory-java");
        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("object", "list");
        resp.put("data", List.of(model));
        return resp;
    }

    public static Map<String, Object> error(String message, String type, int code) {
        Map<String, Object> err = new LinkedHashMap<>();
        err.put("message", message == null ? "error" : message);
        err.put("type", type == null ? "invalid_request_error" : type);
        err.put("code", code);
        return Map.of("error", err);
    }

    /** SSE chunk for streaming chat (one delta). */
    public static Map<String, Object> chatChunk(String model, String delta, boolean done) {
        String id = "chatcmpl-stream";
        Map<String, Object> deltaMap = new LinkedHashMap<>();
        if (!done) {
            deltaMap.put("content", delta == null ? "" : delta);
            deltaMap.put("role", "assistant");
        }
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.put("delta", deltaMap);
        choice.put("finish_reason", done ? "stop" : null);

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("id", id);
        resp.put("object", "chat.completion.chunk");
        resp.put("created", System.currentTimeMillis() / 1000L);
        resp.put("model", model == null ? "default" : model);
        resp.put("choices", List.of(choice));
        return resp;
    }

    static String str(Object o, String def) {
        return o == null ? def : String.valueOf(o);
    }

    static String strOrNull(Object o) {
        return o == null ? null : String.valueOf(o);
    }

    static double dbl(Object o, double def) {
        if (o instanceof Number n) return n.doubleValue();
        if (o == null) return def;
        try { return Double.parseDouble(String.valueOf(o)); }
        catch (Exception e) { return def; }
    }

    static boolean bool(Object o, boolean def) {
        if (o instanceof Boolean b) return b;
        if (o == null) return def;
        String s = String.valueOf(o).trim().toLowerCase();
        if ("true".equals(s) || "1".equals(s) || "yes".equals(s)) return true;
        if ("false".equals(s) || "0".equals(s) || "no".equals(s)) return false;
        return def;
    }
}
