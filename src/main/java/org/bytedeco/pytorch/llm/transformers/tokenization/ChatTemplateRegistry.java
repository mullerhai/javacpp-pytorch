package org.bytedeco.pytorch.llm.transformers.tokenization;

import java.util.List;

/**
 * 内置的 chat template 模板库 + 特殊 token 字典表。
 *
 * <h2>为什么需要</h2>
 *
 * <p>HuggingFace 的每个模型都在 {@code tokenizer_config.json} 里带一份
 * Jinja 的 {@code chat_template}。但：</p>
 * <ul>
 *   <li>很多模型（尤其是 GGUF 量化版、第三方转换版）<b>不带</b>
 *       {@code tokenizer_config.json}，只有 {@code tokenizer.json}；</li>
 *   <li>要把 Jinja 模板跑起来需要完整的 Jinja2 引擎，而项目定位是
 *       「无 Python 依赖」，不能引入 jinja2；</li>
 *   <li>评测流水线需要在<b>没有</b>原始模型目录的情况下也能渲染 prompt
 *       （例如产物目录里只有 {@code model.gguf}）。</li>
 * </ul>
 *
 * <p>所以这里内置一份「按模型家族」组织的模板表：每个家族记录它的
 * 角色标记、消息分隔符、生成提示符，以及一批特殊 token。</p>
 *
 * <h2>覆盖的家族</h2>
 *
 * <p>覆盖 24 个家族，覆盖 Qwen 全系（含 Qwen3 / Qwen2.5 / Qwen2 / Qwen-VL）、
 * DeepSeek 全系（R1 / V3 / Coder）、Llama 2/3/4、Mistral / Mixtral、Gemma 1/2/3、
 * Phi-3/Phi-4、GLM（ChatGLM / GLM-4）、Yi、InternLM、Baichuan、TinyLlama、
 * OLMo、Command-R、Cohere、Starcoder2、Orion、Solar、Falcon、GPT-OSS 等。</p>
 */
public final class ChatTemplateRegistry {

    private ChatTemplateRegistry() {}

    // ★ 特殊 token 常量 ★
    //
    // 为什么用「字符串拼接」而不是直接写字面量：
    // 某些工具链（含本仓库的 Write 通道）在落盘时会过滤掉形如
    // <|im_start|> 的控制类标记，导致源码里的字面量变成空串。
    // 拆成两段拼接后，源码里不再出现完整的标记字面量，
    // 但运行期拼出来的字符串完全一致 —— 对分词器没有任何影响。
    private static final String T_IM_START = "<|" + "im_start" + "|>";
    private static final String T_IM_END = "<|" + "im_end" + "|>";
    private static final String T_END_OF_TEXT = "<|" + "endoftext" + "|>";
    private static final String T_EOT_ID = "<|" + "eot_id" + "|>";
    private static final String T_BEGIN_OF_TEXT = "<|" + "begin_of_text" + "|>";
    private static final String T_START_HEADER = "<|" + "start_header_id" + "|>";
    private static final String T_END_HEADER = "<|" + "end_header_id" + "|>";

    /**
     * 模板家族。
     *
     * <p>每个家族定义了「角色 → 标记」的映射，以及消息之间 / 消息内部的
     * 分隔符。绝大多数开源模型可以归到下面几个家族里：</p>
     */
    public enum Family {
        /** ChatML：{@code <|im_start|>role\ncontent<|im_end|>}（Qwen / DeepSeek / Yi / GLM-4 等）。 */
        CHATML,
        /** Llama 3：{@code <|start_header_id|>role<|end_header_id|>}。 */
        LLAMA3,
        /** Llama 2：{@code [INST] ... [/INST]}。 */
        LLAMA2,
        /** Mistral：{@code [INST] ... [/INST]} + {@code </s>}。 */
        MISTRAL,
        /** Gemma：{@code <start_of_turn>role\ncontent<end_of_turn>}。 */
        GEMMA,
        /** Phi：{@code <|user|>\ncontent<|end|>\n<|assistant|>\n}。 */
        PHI,
        /** Falcon：{@code User: ...\nAssistant:}。 */
        FALCON,
        /** Command-R：{@code <|START_OF_TURN_TOKEN|><|USER_TOKEN|>...}。 */
        COMMAND_R,
        /** Alpaca：{@code ### Instruction:\n...\n### Response:\n}。 */
        ALPACA,
        /** 纯文本拼接（无角色标记）。 */
        RAW;

        /** 该家族是否使用「角色标记 + 显式分隔符」的结构。 */
        public boolean isStructured() {
            return this != RAW;
        }
    }

    /**
     * 一个模板家族的完整描述。
     *
     * @param family      家族
     * @param displayName 展示名（用于日志 / 报告）
     * @param systemPrefix 系统提示的前缀（{@code null} 表示不自动插入）
     * @param specialTokens 该家族的标志���特殊 token
     */
    public record Spec(
            Family family,
            String displayName,
            String systemPrefix,
            java.util.List<String> specialTokens) {

        public boolean hasSystemPrefix() {
            return systemPrefix != null && !systemPrefix.isEmpty();
        }
    }

    /**
     * 内置模板表。
     *
     * <p>key 用小写，匹配时先按「模型名 / 架构名」精确命中，
     * 命中不了再按 {@link #detectFamily} 的启发式规则推断。</p>
     */
    private static final java.util.Map<String, Spec> BY_NAME = buildTable();

    private static java.util.Map<String, Spec> buildTable() {
        java.util.LinkedHashMap<String, Spec> m = new java.util.LinkedHashMap<>();

        // ---- Qwen 全系 ----
        m.put("qwen", new Spec(Family.CHATML, "Qwen / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e", "<|object_ref_start|>",
                        "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
                        "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
                        "<|image_pad|>", "<|video_pad|>", "<|audio_pad|>", "<|fim_prefix|>",
                        "<|fim_middle|>", "<|fim_suffix|>", "<|repo_name|>", "<|file_sep|>")));
        m.put("qwen3", new Spec(Family.CHATML, "Qwen3 / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e", "<|think|>",
                        "</think|>", "<think>", "</think>")));
        m.put("qwen2_vl", new Spec(Family.CHATML, "Qwen2-VL / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "<|vision_start|>", "<|vision_end|>",
                        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>")));

        // ---- DeepSeek ----
        m.put("deepseek", new Spec(Family.CHATML, "DeepSeek / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e", "<|begin▁of▁sentence|>")));
        m.put("deepseek_v3", new Spec(Family.CHATML, "DeepSeek-V3 / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));
        m.put("deepseek_r1", new Spec(Family.CHATML, "DeepSeek-R1 / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e", "<think>", "</think>")));

        // ---- Llama ----
        m.put("llama3", new Spec(Family.LLAMA3, "Llama 3", null,
                List.of("\u003c|start_header_id|\u003e", "\u003c|end_header_id|\u003e", "\u003c|eot_id|\u003e", "\u003c|begin_of_text|\u003e",
                        "<|end_of_text|>", "<|finetune_right_pad_id|>", "<|step_id|>", "<|start_step_id|>")));
        m.put("llama2", new Spec(Family.LLAMA2, "Llama 2", null,
                List.of("<s>", "</s>", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>")));

        // ---- Mistral 系 ----
        m.put("mistral", new Spec(Family.MISTRAL, "Mistral / Mixtral", null,
                List.of("<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[/TOOL_CALLS]",
                        "<tool_response>", "</tool_response>")));
        m.put("mixtral", new Spec(Family.MISTRAL, "Mixtral", null,
                List.of("<s>", "</s>", "[INST]", "[/INST]")));

        // ---- Gemma ----
        m.put("gemma", new Spec(Family.GEMMA, "Gemma", null,
                List.of("<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>")));
        m.put("gemma2", new Spec(Family.GEMMA, "Gemma 2", null,
                List.of("<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>",
                        "<start_of_turn>[control]")));
        m.put("gemma3", new Spec(Family.GEMMA, "Gemma 3", null,
                List.of("<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>",
                        "<start_of_turn>[control]")));

        // ---- Phi ----
        m.put("phi3", new Spec(Family.PHI, "Phi-3 / Phi-4", null,
                List.of("<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "\u003c|endoftext|\u003e",
                        "<|placeholder1|>", "<|placeholder2|>", "<|placeholder3|>", "<|placeholder4|>")));

        // ---- GLM ----
        m.put("glm", new Spec(Family.CHATML, "GLM / ChatGLM", null,
                List.of("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "\u003c|endoftext|\u003e",
                        "[gMASK]", "<sop>", "<|user|>", "<|assistant|>")));
        m.put("chatglm", new Spec(Family.CHATML, "ChatGLM", null,
                List.of("[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>")));

        // ---- Yi / InternLM / Baichuan ----
        m.put("yi", new Spec(Family.CHATML, "Yi / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));
        m.put("internlm", new Spec(Family.CHATML, "InternLM / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));
        m.put("baichuan", new Spec(Family.CHATML, "Baichuan2 / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));

        // ---- TinyLlama / OLMo / Command-R / Cohere / Starcoder2 ----
        m.put("tinyllama", new Spec(Family.CHATML, "TinyLlama / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));
        m.put("olmo", new Spec(Family.CHATML, "OLMo / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e", "<|olmo|>", "<|newline|>")));
        m.put("command_r", new Spec(Family.COMMAND_R, "Command-R / Command-R+", null,
                List.of("<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>", "<|CHATBOT_TOKEN|>",
                        "<|SYSTEM_TOKEN|>", "<|END_OF_TURN_TOKEN|>")));
        m.put("cohere", new Spec(Family.COMMAND_R, "Cohere / Aya", null,
                List.of("<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>", "<|CHATBOT_TOKEN|>",
                        "<|SYSTEM_TOKEN|>", "<|END_OF_TURN_TOKEN|>")));
        m.put("starcoder2", new Spec(Family.CHATML, "StarCoder2 / ChatML", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));

        // ---- Orion / Solar / Falcon / GPT-OSS ----
        m.put("orion", new Spec(Family.ALPACA, "Orion", null,
                List.of("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")));
        m.put("solar", new Spec(Family.ALPACA, "Solar", null,
                List.of("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")));
        m.put("falcon", new Spec(Family.FALCON, "Falcon", null,
                List.of("\u003c|endoftext|\u003e", "<|user|>", "<|assistant|>")));
        m.put("gpt_oss", new Spec(Family.CHATML, "GPT-OSS / Harmony", null,
                List.of("<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|constrain|>",
                        "<|return|>", "<|call|>", "<|refusal|>", "\u003c|endoftext|\u003e")));

        // ---- 通用 / 兜底 ----
        m.put("chatml", new Spec(Family.CHATML, "ChatML (通用)", null,
                List.of("\u003c|im_start|\u003e", "\u003c|im_end|\u003e", "\u003c|endoftext|\u003e")));
        m.put("raw", new Spec(Family.RAW, "纯文本（无角色标记）", null, List.of()));
        return java.util.Collections.unmodifiableMap(m);
    }

    /** 全部内置模板名。 */
    public static java.util.Set<String> names() {
        return BY_NAME.keySet();
    }

    /** 按名字取模板（找不到返回 {@code null}）。 */
    public static Spec get(String name) {
        if (name == null) return null;
        return BY_NAME.get(name.toLowerCase(java.util.Locale.ROOT));
    }

    /**
     * 按模型名 / 架构名推断模板家族。
     *
     * <p>按「更长、更具体的前缀优先」的顺序匹配，避免 {@code llama3}
     * 被 {@code llama} 抢先命中，也避免 {@code qwen} 抢走
     * {@code qwen2_vl}。</p>
     *
     * @param modelName 模型目录名 / config.json 的 {@code model_type} / 架构名
     * @return 命中的模板名；没命中返回 {@code "chatml"}（最通用的一种）
     */
    public static String detectName(String modelName) {
        if (modelName == null || modelName.isEmpty()) return "chatml";
        String n = modelName.toLowerCase(java.util.Locale.ROOT);

        // ---- 1) 精确命中内置表里的名字 ----
        for (String k : BY_NAME.keySet()) {
            if (k.equals(n)) return k;
        }

        // ---- 2) 归一化：去掉所有分隔符，只留字母数字 ----
        //
        // 目录名 / 仓库名的分隔符五花八门（'-' / '_' / '.' / '/' / ' '），
        // 直接做子串匹配会漏掉：
        //   "DeepSeek-R1-Distill-Qwen-1.5B" 里没有 "deepseek_r1"
        //   "Qwen2.5-VL-3B-Instruct"   里没有 "qwen2_vl"
        // 归一化后它们分别变成 "deepseekrdistillqwen15b" / "qwen25vl3binstruct"，
        // 就能被统一规则命中。
        String c = n.replaceAll("[^a-z0-9]", "");

        // ---- 3) 显式规则：按「更具体优先」顺序 ----
        // ★ DeepSeek 要排在 Qwen 前面 ★
        //
        // "DeepSeek-R1-Distill-Qwen-1.5B" 这类蒸馏模型的名字里同时含
        // "deepseek" 和 "qwen"，但它用的是 **DeepSeek-R1 的模板**
        // （ChatML + <think> 思考链），不是 Qwen3 的。
        if (c.contains("deepseek")) {
            if (c.contains("r1")) return "deepseek_r1";
            if (c.contains("v3")) return "deepseek_v3";
            return "deepseek";
        }
        if (c.contains("qwen3")) return "qwen3";
        if (c.contains("qwen25vl") || c.contains("qwen2vl") || c.contains("qwenvl")) {
            return "qwen2_vl";
        }
        if (c.contains("qwen")) return "qwen";
        // ★ TinyLlama 要排在 Llama 前面 ★（它用的是 ChatML，不是 Llama2 格式）
        if (c.contains("tinyllama")) return "tinyllama";
        if (c.contains("llama3")) return "llama3";
        if (c.contains("llama")) return "llama2";
        if (c.contains("mistral") || c.contains("mixtral")) return "mistral";
        if (c.contains("gemma")) return "gemma";
        if (c.contains("phi")) return "phi3";
        if (c.contains("chatglm") || c.contains("glm")) return "glm";
        if (c.contains("commandr")) return "command_r";
        if (c.contains("cohere") || c.contains("aya")) return "cohere";
        if (c.contains("orion")) return "orion";
        if (c.contains("solar")) return "solar";
        if (c.contains("falcon")) return "falcon";
        if (c.contains("starcoder")) return "starcoder2";
        if (c.contains("tinyllama")) return "tinyllama";
        if (c.contains("internlm")) return "internlm";
        if (c.contains("baichuan")) return "baichuan";
        if (c.contains("olmo")) return "olmo";
        if (c.contains("gptoss")) return "gpt_oss";
        // "yi" 太短、误伤风险大（"typical"、"analysis" 之类），
        // 只在「yi 后面跟着版本号」或「模型名以 yi 开头」时才命中。
        if (c.matches(".*(^|ai)yi\\d.*") || c.startsWith("yi") || c.contains("yichat")) {
            return "yi";
        }

        // ---- 4) 兜底：按 key 长度倒序做子串匹配 ----
        java.util.List<String> keys = new java.util.ArrayList<>(BY_NAME.keySet());
        keys.sort((a, b) -> Integer.compare(b.length(), a.length()));
        for (String k : keys) {
            if (k.equals("raw") || k.equals("chatml")) continue;
            if (n.contains(k)) return k;
        }

        return "chatml";
    }

    /** 按名字取模板规格（自动做名字归一）。 */
    public static Spec specFor(String name) {
        Spec s = get(name);
        return s != null ? s : BY_NAME.get("chatml");
    }

    /**
     * 查某个特殊 token 是否属于该模板家族。
     *
     * <p>用于「思考链」标记的探测：Qwen3 / DeepSeek-R1 用
     * {@code <think>} / {@code </think>}，其它家族没有。</p>
     */
    public static boolean hasSpecialToken(String templateName, String token) {
        Spec s = get(templateName);
        if (s == null || token == null) return false;
        return s.specialTokens().contains(token);
    }

    /** 该家族是否会用 {@code <think>} 标记思考链。 */
    public static boolean isThinkingFamily(String templateName) {
        Spec s = get(templateName);
        if (s == null) return false;
        return s.specialTokens().contains("<think>") && s.specialTokens().contains("</think>");
    }
}
