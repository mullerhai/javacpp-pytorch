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
package org.bytedeco.pytorch.llm.llamafactory.data.template;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Chat / instruction template (mirrors LLaMA-Factory {@code data/template.py}).
 *
 * <p>Formats role turns into a single training string (or token id list via an
 * external tokenizer). Templates are pure string formatters — tokenization is
 * left to {@link org.bytedeco.pytorch.llm.tokenizers.FastTokenizer}.
 */
public final class Template {

    /** One role message. */
    public static final class Message {
        private final String role;
        private final String content;

        public Message(String role, String content) {
            this.role = role == null ? "user" : role;
            this.content = content == null ? "" : content;
        }

        public String role() { return role; }
        public String content() { return content; }

        public static Message system(String c) { return new Message("system", c); }
        public static Message user(String c) { return new Message("user", c); }
        public static Message assistant(String c) { return new Message("assistant", c); }
        public static Message tool(String c) { return new Message("tool", c); }
    }

    private final String name;
    private final String systemPrefix;
    private final String systemSuffix;
    private final String userPrefix;
    private final String userSuffix;
    private final String assistantPrefix;
    private final String assistantSuffix;
    private final String toolPrefix;
    private final String toolSuffix;
    private final String defaultSystem;
    private final List<String> stopWords;
    private final String replaceEos;
    private final boolean efficientEos;
    private final String mmToken; // e.g. "<image>"

    private Template(Builder b) {
        this.name = Objects.requireNonNull(b.name, "name");
        this.systemPrefix = b.systemPrefix;
        this.systemSuffix = b.systemSuffix;
        this.userPrefix = b.userPrefix;
        this.userSuffix = b.userSuffix;
        this.assistantPrefix = b.assistantPrefix;
        this.assistantSuffix = b.assistantSuffix;
        this.toolPrefix = b.toolPrefix;
        this.toolSuffix = b.toolSuffix;
        this.defaultSystem = b.defaultSystem;
        this.stopWords = Collections.unmodifiableList(new ArrayList<>(b.stopWords));
        this.replaceEos = b.replaceEos;
        this.efficientEos = b.efficientEos;
        this.mmToken = b.mmToken;
    }

    public String name() { return name; }
    public String defaultSystem() { return defaultSystem; }
    public List<String> stopWords() { return stopWords; }
    public String mmToken() { return mmToken; }
    public boolean efficientEos() { return efficientEos; }
    public String assistantSuffix() { return assistantSuffix; }
    public String assistantPrefix() { return assistantPrefix; }

    /**
     * Render a full multi-turn conversation to a single training string.
     *
     * @param messages role/content turns (system optional as first)
     * @param systemOverride optional system prompt; falls back to defaultSystem
     */
    public String encodeOneline(List<Message> messages, String systemOverride) {
        Objects.requireNonNull(messages, "messages");
        StringBuilder sb = new StringBuilder();
        String system = systemOverride != null && !systemOverride.isEmpty()
                ? systemOverride
                : defaultSystem;
        boolean systemEmitted = false;
        if (system != null && !system.isEmpty()) {
            sb.append(systemPrefix).append(system).append(systemSuffix);
            systemEmitted = true;
        }
        for (Message m : messages) {
            String role = m.role().toLowerCase(Locale.ROOT);
            if ("system".equals(role)) {
                if (!systemEmitted) {
                    sb.append(systemPrefix).append(m.content()).append(systemSuffix);
                    systemEmitted = true;
                }
                continue;
            }
            switch (role) {
                case "user", "human" -> sb.append(userPrefix).append(m.content()).append(userSuffix);
                case "assistant", "gpt", "model" ->
                        sb.append(assistantPrefix).append(m.content()).append(assistantSuffix);
                case "tool", "function" ->
                        sb.append(toolPrefix).append(m.content()).append(toolSuffix);
                case "observation" ->
                        sb.append(toolPrefix).append(m.content()).append(toolSuffix);
                default -> sb.append(userPrefix).append(m.content()).append(userSuffix);
            }
        }
        return sb.toString();
    }

    public String encodeOneline(List<Message> messages) {
        return encodeOneline(messages, null);
    }

    /**
     * Renders the system-prompt wrapper of a system message.
     *
     * <p>★ Used by the {@code default_system} fallback: a row that carries
     * no system prompt of its own gets the configured default, wrapped in
     * the template's system prefix/suffix so that it matches the rendering
     * of a real system turn byte for byte.</p>
     *
     * @param system the system prompt
     * @return the wrapped text, or an empty string when there is no system
     */
    public String renderSystemPrefix(String system) {
        if (system == null || system.isEmpty()) {
            return "";
        }
        return systemPrefix + system + systemSuffix;
    }

    /**
     * Encode prompt-only (drop trailing assistant content) for generation.
     * If the last message is assistant, it is omitted so the model continues.
     */
    public String encodePrompt(List<Message> messages, String systemOverride) {
        if (messages == null || messages.isEmpty()) {
            return encodeOneline(List.of(), systemOverride);
        }
        Message last = messages.get(messages.size() - 1);
        String role = last.role().toLowerCase(Locale.ROOT);
        List<Message> prompt = new ArrayList<>(messages);
        if ("assistant".equals(role) || "gpt".equals(role) || "model".equals(role)) {
            prompt = messages.subList(0, messages.size() - 1);
        }
        String base = encodeOneline(prompt, systemOverride);
        // Open the assistant turn for completion
        return base + assistantPrefix;
    }

    /**
     * One rendered segment of a conversation.
     *
     * @param text       the rendered text of the segment
     * @param supervised whether the tokens of this segment contribute to the
     *                   loss
     */
    public record Segment(String text, boolean supervised) {
        public boolean isEmpty() { return text == null || text.isEmpty(); }
    }

    /**
     * Renders a conversation as a list of supervised / unsupervised segments.
     *
     * <h2>★ The generation prefix belongs to the prompt, not to the answer</h2>
     * <p>Upstream LLaMA-Factory renders a turn through a <i>slot</i> model:</p>
     * <pre>{@code
     * format_user      = ["user\n{{content}}\nassistant\n"]
     * format_assistant = ["{{content}}\n"]
     * }</pre>
     * <p>Note where the generation prefix lives: {@code "assistant\n"} is
     * the <b>tail of the user slot</b>, so it belongs to the prompt and is
     * masked out of the loss. Only the assistant's <i>content</i> is
     * supervised.</p>
     *
     * <p>This port models the same thing with a prefix / suffix pair. The
     * prefix that opens the assistant turn is therefore carried by the
     * <b>user suffix</b>, and the assistant segment starts at the
     * content. Putting the prefix in the assistant segment — as the first
     * implementation did — makes the role marker a supervised target in
     * the multi-turn path, while the single-turn path (which appends the
     * prefix to the prompt) masks it. The two paths then train
     * <b>different objectives</b> for the same conversation, and the
     * multi-turn model learns to emit the literal string
     * {@code "assistant\n"} before every answer.</p>
     *
     * <p>The rendered bytes are unchanged — only the <b>segment
     * boundaries</b> move. That keeps the single-turn path, the
     * generation path ({@link #encodePrompt}) and the multi-turn path
     * byte-for-byte consistent with each other.</p>
     *
     * <h2>Why the segments exist</h2>
     * <p>The upstream {@code mask_history} argument controls which assistant
     * turns contribute to the loss:</p>
     * <ul>
     *   <li>{@code mask_history: false} — <b>every</b> assistant turn is
     *       supervised. The model learns to answer each turn of the
     *       conversation.</li>
     *   <li>{@code mask_history: true} — only the <b>last</b> assistant turn
     *       is supervised; the earlier ones are masked out. The model learns
     *       the final answer while the conversation history only provides
     *       context.</li>
     * </ul>
     *
     * <p>The segment list is the general form: the loss mask is decided by
     * the segment boundaries, not by a single prompt length. This is the
     * same trick the upstream {@code DataCollatorForChatAssistant} uses.</p>
     *
     * @param messages     the conversation
     * @param systemOverride the system prompt, or {@code null}
     * @param maskHistory  whether the assistant history is masked
     * @return the segments, in order
     */
    public List<Segment> encodeSegments(List<Message> messages, String systemOverride,
                                        boolean maskHistory) {
        Objects.requireNonNull(messages, "messages");
        List<Segment> out = new ArrayList<>();

        String system = systemOverride != null && !systemOverride.isEmpty()
                ? systemOverride : defaultSystem;
        boolean systemEmitted = false;
        if (system != null && !system.isEmpty()) {
            out.add(new Segment(systemPrefix + system + systemSuffix, false));
            systemEmitted = true;
        }

        // Find the index of the last assistant turn.
        int lastAssistant = -1;
        for (int i = messages.size() - 1; i >= 0; i--) {
            if (isAssistant(messages.get(i).role())) {
                lastAssistant = i;
                break;
            }
        }

        for (int i = 0; i < messages.size(); i++) {
            Message m = messages.get(i);
            String role = m.role().toLowerCase(Locale.ROOT);
            if ("system".equals(role)) {
                if (!systemEmitted) {
                    out.add(new Segment(systemPrefix + m.content() + systemSuffix, false));
                    systemEmitted = true;
                }
                continue;
            }
            boolean assistant = isAssistant(role);
            boolean supervised = assistant
                    && (!maskHistory || i == lastAssistant);
            if (assistant) {
                // ★ The generation prefix is a segment of its own, and it is
                //   NOT supervised. Upstream carries it in the tail of the
                //   user slot ("format_user = [user\n{content}\nassistant\n]"),
                //   so the role marker is part of the prompt and is masked
                //   out of the loss; only the assistant's content is
                //   supervised.
                //
                //   The first implementation put the prefix inside the
                //   supervised assistant segment, which made the multi-turn
                //   path train a different objective than the single-turn
                //   path (the latter appends the prefix to the prompt and
                //   masks it): the multi-turn model learned to emit the
                //   literal "assistant\n" before every answer.
                if (!assistantPrefix.isEmpty()) {
                    out.add(new Segment(assistantPrefix, false));
                }
                out.add(new Segment(m.content() + assistantSuffix, supervised));
            } else if ("user".equals(role) || "human".equals(role)) {
                out.add(new Segment(userPrefix + m.content() + userSuffix, false));
            } else {
                out.add(new Segment(toolPrefix + m.content() + toolSuffix, false));
            }
        }
        return out;
    }

    /** Whether the role denotes an assistant turn. */
    public static boolean isAssistant(String role) {
        if (role == null) return false;
        String r = role.toLowerCase(Locale.ROOT);
        return "assistant".equals(r) || "gpt".equals(r) || "model".equals(r);
    }

    /**
     * The number of assistant turns in a conversation.
     */
    public static int assistantTurnCount(List<Message> messages) {
        if (messages == null) return 0;
        int n = 0;
        for (Message m : messages) {
            if (isAssistant(m.role())) n++;
        }
        return n;
    }

    /**
     * Supervised pair: returns {@code [prompt, response]} strings where response
     * is the last assistant turn and prompt is everything before it (including
     * assistant prefix so labels can mask the prompt).
     */
    public String[] encodeSupervised(List<Message> messages, String systemOverride) {
        if (messages == null || messages.isEmpty()) {
            return new String[]{"", ""};
        }
        int lastAsst = -1;
        for (int i = messages.size() - 1; i >= 0; i--) {
            String r = messages.get(i).role().toLowerCase(Locale.ROOT);
            if ("assistant".equals(r) || "gpt".equals(r) || "model".equals(r)) {
                lastAsst = i;
                break;
            }
        }
        if (lastAsst < 0) {
            return new String[]{encodeOneline(messages, systemOverride), ""};
        }
        List<Message> promptMsgs = messages.subList(0, lastAsst);
        String prompt = encodeOneline(promptMsgs, systemOverride) + assistantPrefix;
        String response = messages.get(lastAsst).content() + assistantSuffix;
        return new String[]{prompt, response};
    }

    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("name", name);
        m.put("default_system", defaultSystem);
        m.put("stop_words", stopWords);
        m.put("mm_token", mmToken);
        m.put("efficient_eos", efficientEos);
        return m;
    }

    public static Builder builder(String name) {
        return new Builder(name);
    }

    public static final class Builder {
        private final String name;
        private String systemPrefix = "";
        private String systemSuffix = "\n";
        private String userPrefix = "Human: ";
        private String userSuffix = "\n";
        private String assistantPrefix = "Assistant: ";
        private String assistantSuffix = "\n";
        private String toolPrefix = "Tool: ";
        private String toolSuffix = "\n";
        private String defaultSystem = "";
        private final List<String> stopWords = new ArrayList<>();
        private String replaceEos = null;
        private boolean efficientEos = false;
        private String mmToken = "<image>";

        private Builder(String name) {
            this.name = name;
        }

        public Builder system(String prefix, String suffix) {
            this.systemPrefix = prefix == null ? "" : prefix;
            this.systemSuffix = suffix == null ? "" : suffix;
            return this;
        }

        public Builder user(String prefix, String suffix) {
            this.userPrefix = prefix == null ? "" : prefix;
            this.userSuffix = suffix == null ? "" : suffix;
            return this;
        }

        public Builder assistant(String prefix, String suffix) {
            this.assistantPrefix = prefix == null ? "" : prefix;
            this.assistantSuffix = suffix == null ? "" : suffix;
            return this;
        }

        public Builder tool(String prefix, String suffix) {
            this.toolPrefix = prefix == null ? "" : prefix;
            this.toolSuffix = suffix == null ? "" : suffix;
            return this;
        }

        public Builder defaultSystem(String s) {
            this.defaultSystem = s == null ? "" : s;
            return this;
        }

        public Builder stopWord(String w) {
            if (w != null && !w.isEmpty()) stopWords.add(w);
            return this;
        }

        public Builder stopWords(List<String> ws) {
            if (ws != null) stopWords.addAll(ws);
            return this;
        }

        public Builder replaceEos(String s) { this.replaceEos = s; return this; }
        public Builder efficientEos(boolean v) { this.efficientEos = v; return this; }
        public Builder mmToken(String t) { this.mmToken = t == null ? "<image>" : t; return this; }

        public Template build() {
            return new Template(this);
        }
    }
}
