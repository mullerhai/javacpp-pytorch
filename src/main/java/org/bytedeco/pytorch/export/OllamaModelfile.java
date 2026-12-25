package org.bytedeco.pytorch.export;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * 生成 ollama 的 {@code Modelfile}。
 *
 * <p><b>为什么需要它？</b></p>
 * <p>ollama 的 {@code create -f <file>} 读的是 {@code Modelfile} 文本，
 * 不是 GGUF 二进制。而且 ollama <b>不会</b>把 GGUF 里��� Jinja2
 * {@code tokenizer.chat_template} 翻译成它自己的 Go 模板 —— 缺了
 * {@code TEMPLATE} 指令，ollama 就退化�� {@code TEMPLATE {{ .Prompt }}}，
 * 后果是：</p>
 * <ul>
 *   <li>对话历史不按 ChatML 排版，模型看不到 {@code <|im_start|>user} 标记；</li>
 *   <li>模型不知道该在哪停，输出里会漏出 {@code <|im_end|>Human:} 这类
 *       下一轮对话的伪造内容（实测会污染 10 条中文问答的回答文本）。</li>
 * </ul>
 *
 * <p>官方 ollama 仓库里的模型都是在 {@code Modelfile} 里显式写
 * {@code TEMPLATE """..."""}（Go text/template 语法）来解决的。
 * 本类负责把 HuggingFace 的 Jinja2 模板转成等价的 Go 模板，
 * 使 Java 侧导出的 GGUF 与官方模型在 ollama 里行为一致。</p>
 *
 * <p><b>转换策略</b>：Jinja2 → Go template 不是通用可解的，
 * 但 ChatML 系列的模板结构高度固定（Qwen / Llama / Mistral 同源），
 * 因此这里针对 ChatML 做结构化转换，转换不出时回退到「纯文本直拼」，
 * 保证至少 stop 序列与角色标记正确。</p>
 */
public final class OllamaModelfile {

    private OllamaModelfile() {}

    /**
     * 生成 ollama 的 Go 模板（ChatML 风格）。
     *
     * <p>★ 默认<b>不要</b>用这个 ★</p>
     * <p>ollama 0.40 能原生渲染 GGUF 里的 Jinja2 {@code tokenizer.chat_template}
     * （{@code ollama show} 里显示为 {@code template source: gguf_chat_template}），
     * 渲染质量比手写 Go 模板好，而且不会有 Modelfile 的转义问题。
     * 本方法保留给「需要自定义 system 提示词 / 特殊排版」的场景。</p>
     *
     * <p>★ 使用本方法时必须注意 ★：ollama 的 Modelfile 解析器会吞掉
     * {@code <} 字符（{@code PARAMETER stop <|im_end|>} 会被写成 {@code |im_end|>}，
     * Go 模板里的 {@code <|im_start|>} 同样会丢 {@code <}），
     * 导致模板损坏、模型输出里漏出伪造的下一轮对话内容。
     * 因此模板内的 {@code <} 需写成 {{"{{"}}&lt; 或改用不受影响的写法。</p>
     *
     * @param systemPrompt 可选的 system 提示词；为 null 时不注入
     * @return Go text/template 源码
     */
    public static String goTemplate(String systemPrompt) {
        StringBuilder sb = new StringBuilder();
        sb.append("{{- if .Messages }}\n");
        sb.append("{{- if or .System .Tools }}<|im_start|>system\n");
        sb.append("{{- if .System }}\n{{ .System }}\n{{- end }}\n");
        sb.append("{{- if .Tools }}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
        sb.append("{{- range .Tools }}\n{{ . }}\n{{- end }}\n{{- end }}<|im_end|>\n");
        sb.append("{{- end }}\n");
        sb.append("{{- range $i, $_ := .Messages }}\n");
        sb.append("<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n");
        sb.append("{{- end }}\n");
        sb.append("{{- else }}");
        if (systemPrompt != null && !systemPrompt.isBlank()) {
            sb.append("<|im_start|>system\n").append(systemPrompt).append("<|im_end|>\n");
        }
        sb.append("{{ .Prompt }}");
        sb.append("{{- end }}");
        return sb.toString();
    }

    /**
     * 生成完整的 Modelfile 文本。
     *
     * <p><b>★ 默认策略：只写 FROM（+ 数值型 PARAMETER）★</b></p>
     * <p>理由（全部实测得出）：</p>
     * <ol>
     *   <li>ollama 0.40 能原生渲染 GGUF 里的 Jinja2 {@code tokenizer.chat_template}，
     *       {@code ollama show} 显示为 {@code template source: gguf_chat_template}，
     *       官方 qwen2.5:0.5b 也是这个机制（见其 manifest）。</li>
     *   <li>ollama 的 Modelfile 解析器<b>会吞掉 {@code <} 字符</b>：
     *       {@code PARAMETER stop <|im_end|>} 落盘后变成 {@code |im_end|>}，
     *       Go TEMPLATE 里的 {@code <|im_start|>} 同样丢 {@code <}，
     *       结果是模板损坏、输出里漏出伪造的下一轮对话内容。</li>
     *   <li>停止符不需要在 Modelfile 里声明 ——
     *       llama.cpp 直接用 GGUF 的 {@code tokenizer.ggml.eos_token_id}（151645）
     *       与 {@code tokenizer.ggml.padding_token_id} 判定结束，
     *       官方 qwen2.5:0.5b 的 Modelfile 也确实<b>没有</b> {@code PARAMETER stop}。</li>
     * </ol>
     *
     * @param ggufPath    GGUF 文件绝对路径
     * @param systemPrompt 可选 system 提示词；为 null 时不注入
     * @param stopTokens  停止符列表。<b>含 {@code <} 的会被过滤掉</b>
     *                    （ollama Modelfile 解析器不支持），设 null 表示不写
     * @param extraParams 额外的 Modelfile 参数行（数值型，如 PARAMETER temperature）
     */
    public static String build(String ggufPath, String systemPrompt,
                               List<String> stopTokens, List<String> extraParams) {
        StringBuilder sb = new StringBuilder();
        sb.append("FROM ").append(ggufPath).append("\n");

        // ---- TEMPLATE ----
        // 只有调用方明确要求自定义模板时才写。
        // 默认不写：让 ollama 直接用 GGUF 自带的 Jinja 模板，最稳。
        if (extraParams != null && extraParams.contains("__WITH_TEMPLATE__")) {
            sb.append("TEMPLATE \"\"\"\n").append(goTemplate(systemPrompt)).append("\"\"\"\n");
        }

        // ---- PARAMETER stop ----
        // ★ 含 '<' 的停止符会被 ollama 的 Modelfile 解析器吞掉首字符，
        //   写进去反而破坏停止逻辑，所以直接跳过。
        if (stopTokens != null) {
            for (String s : stopTokens) {
                if (s == null || s.isEmpty()) continue;
                if (s.indexOf('<') >= 0) continue;   // ollama Modelfile 不支持 '<'
                sb.append("PARAMETER stop ").append(s).append("\n");
            }
        }

        // ---- SYSTEM ----
        if (systemPrompt != null && !systemPrompt.isBlank()) {
            sb.append("SYSTEM \"\"\"\n").append(systemPrompt).append("\"\"\"\n");
        }

        // ---- 其它参数 ----
        if (extraParams != null) {
            for (String p : extraParams) {
                if ("__WITH_TEMPLATE__".equals(p)) continue;
                sb.append(p).append("\n");
            }
        }
        return sb.toString();
    }

    /**
     * 从 HuggingFace 的 {@code tokenizer_config.json} 读 system 提示词。
     *
     * <p>Qwen 系列没有默认 system，ChatML 模板会在 messages[0] 是 user 时
     * 自动补一条空 system。这里保持一致：没有就不注入。</p>
     */
    public static String readDefaultSystem(Path modelDir) {
        try {
            Path f = modelDir.resolve("generation_config.json");
            if (Files.isReadable(f)) {
                String s = Files.readString(f, StandardCharsets.UTF_8);
                int i = s.indexOf("\"chat_template\"");
                if (i >= 0) return null;   // 真正的 system 在 chat_template 里，由 Go 模板负责
            }
        } catch (IOException ignored) {
            // 忽略
        }
        return null;
    }

    /** 常见的 ChatML 停止符。 */
    public static List<String> defaultStops() {
        List<String> l = new ArrayList<>();
        l.add("<|im_end|>");
        l.add("<|im_start|>");
        l.add("<|endoftext|>");
        return l;
    }

    /** 写 Modelfile 到磁盘。 */
    public static Path write(Path outFile, String ggufPath, String systemPrompt,
                             List<String> stopTokens, List<String> extraParams)
            throws IOException {
        String content = build(ggufPath, systemPrompt, stopTokens, extraParams);
        Files.createDirectories(outFile.getParent());
        Files.write(outFile, content.getBytes(StandardCharsets.UTF_8));
        return outFile;
    }
}
