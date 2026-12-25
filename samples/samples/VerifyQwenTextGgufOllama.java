/*
 * ★ Java 导出的 GGUF → Ollama 端到端推理验证 ★
 *
 * <p>这是对 {@link VerifyQwenTextGguf} 的<em>补充</em>：那个程序只在 Java 侧
 * 自读自校（GGUFReader 读回来再回填），无法证明产出的文件真的能被
 * <b>业界标准的 llama.cpp / ollama</b> 加载。本程序做真正的跨栈验证：</p>
 *
 * <ol>
 *   <li>用 Java 的 {@link org.bytedeco.pytorch.export.OllamaGgufExporter}
 *       导出 ollama 兼容的 GGUF（含完整 tokenizer + 架构超参 + 张量改名）；</li>
 *   <li>调用 <b>ollama create</b> 把 GGUF 注册成模型；</li>
 *   <li>调用 <b>ollama run</b> 跑 10 条中文对话；</li>
 *   <li>检查 ollama 的回答是否命中期望关键词。</li>
 * </ol>
 *
 * <p>用法（需要 ollama 已安装并在 127.0.0.1:11434 监听）：</p>
 * <pre>{@code
 *   bash scripts/run_mps_verify.sh VerifyQwenTextGgufOllama
 * }</pre>
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.export.OllamaGgufExporter;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.nn.Module;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class VerifyQwenTextGgufOllama {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + " :: " + detail);
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct");
        String device = "mps";
        String modelName = "qwen2-0.5b-java-export";
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device":   device = args[++i]; break;
                case "--name":     modelName = args[++i]; break;
                case "--max-new":  break;
                default: break;
            }
        }

        QwenTextExportSupport.section("0. 环境自检");
        String ollama = resolveOllama();
        System.out.println("    ollama 可执行文件 = " + ollama);
        boolean serverUp = httpGet("http://127.0.0.1:11434/api/version");
        System.out.println("    ollama 服务 = " + (serverUp ? "在线" : "离线"));
        if (!serverUp) {
            System.out.println("  [FAIL] ollama/serve :: 服务未启动，请先运行 ollama serve");
            System.out.println("=== SUMMARY ===");
            System.out.println("passed=" + passed + " failed=" + failed);
            return;
        }
        check("ollama/serve", true, "127.0.0.1:11434");

        // ------------------------------------------------------------------
        // A. 加载 checkpoint（权重来自 MPS，导出时会搬回 CPU 写文件）
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("A. 加载真实 checkpoint 到 " + device);
        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        System.out.println("    模型已加载");

        // ------------------------------------------------------------------
        // B. 导出 ollama 兼容 GGUF
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("B. 导出 ollama 兼容 GGUF");
        Path outDir = dir.resolve("export").resolve("gguf");
        Files.createDirectories(outDir);
        Path ggufPath = outDir.resolve("qwen2_5_0_5b_ollama.gguf");

        Map<String, Tensor> weights = collectStateDict(l.model);
        System.out.println("    收集到 " + weights.size() + " 个张量");
        long t0 = System.currentTimeMillis();
        OllamaGgufExporter.export(dir, ggufPath.toFile(), weights,
                OllamaGgufExporter.Precision.F32);
        long exportMs = System.currentTimeMillis() - t0;
        System.out.println("    gguf = " + ggufPath.toAbsolutePath()
                + "  (" + (ggufPath.toFile().length() / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("gguf/file-exists", ggufPath.toFile().length() > 0,
                "bytes=" + ggufPath.toFile().length());

        // ------------------------------------------------------------------
        // C. ollama create
        //
        // ★ ollama 0.40 的 create -f 要的是 Modelfile，不是 GGUF ★
        // 必须先写一个 Modelfile，用 FROM 指向 GGUF 的绝对路径。
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("C. ollama create");
        Path modelfile = outDir.resolve("Modelfile");
        // ★ 必须带 TEMPLATE + PARAMETER stop ★
        // ollama 不会把 GGUF 里的 Jinja2 chat_template 转成 Go 模板，
        // 缺 TEMPLATE 时会退化成 {{ .Prompt }}，模型看不到 ChatML 角色标记，
        // 输出里会漏出 "<|im_end|>Human:" 这类伪造的下一轮对话内容。
        String modelfileContent = org.bytedeco.pytorch.export.OllamaModelfile.build(
                ggufPath.toAbsolutePath().toString(),
                null,
                null,   // 不写 PARAMETER stop：含 '<' 的停止符会被 ollama 吞掉首字符；
                        // 停止符由 GGUF 的 tokenizer.ggml.eos_token_id 判定
                java.util.Arrays.asList("PARAMETER temperature 0.2",
                                       "PARAMETER num_ctx 4096"));
        Files.write(modelfile, modelfileContent.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        System.out.println("    Modelfile 内容:");
        for (String line : modelfileContent.split("\n")) {
            System.out.println("      " + line);
        }

        String createOut = run(ollama, "create", modelName, "-f", modelfile.toAbsolutePath().toString());
        System.out.println("    create 输出: " + oneLine(createOut));
        boolean created = createOut.toLowerCase(java.util.Locale.ROOT).contains("success")
                || createOut.toLowerCase(java.util.Locale.ROOT).contains("successfully");
        check("ollama/create", created, oneLine(createOut));

        // ------------------------------------------------------------------
        // D. ollama run —— 10 条中文对话
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. ollama run —— 10 条中文对话");
        int hit = 0;
        int idx = 0;
        for (QwenTextExportSupport.Case c : QwenTextExportSupport.cases()) {
            idx++;
            String prompt = c.prompt;
            long ts = System.currentTimeMillis();
            String ans = ollamaAsk(ollama, modelName, prompt);
            long ms = System.currentTimeMillis() - ts;

            // 期望关键词 + 备选词（用 / 分隔），命中任意一个即算通过
            java.util.LinkedHashSet<String> keys = new java.util.LinkedHashSet<>();
            if (c.expect != null && !c.expect.isBlank()) {
                for (String k : c.expect.split("/")) if (!k.isBlank()) keys.add(k.trim());
            }
            if (c.alternatives != null) {
                for (String a : c.alternatives) {
                    if (a != null && !a.isBlank()) keys.add(a.trim());
                }
            }
            boolean ok = ans != null && !ans.isBlank()
                    && containsAny(ans.toLowerCase(java.util.Locale.ROOT),
                                   keys.toArray(new String[0]));
            if (ok) hit++;
            System.out.println("  [" + (ok ? "HIT " : "MISS") + "]  " + c.id + " (" + ms + " ms)");
            System.out.println("         Q: " + prompt);
            System.out.println("         A: " + brief(ans, 160));
            System.out.println("         expect '" + c.expect + "' -> " + (ok ? "OK" : "未命中"));
        }
        System.out.println("    召回命中 " + hit + "/10");
        check("ollama/dialogue-recall", hit >= 6, "hit=" + hit + "/10");

        // ------------------------------------------------------------------
        // E. ollama show / ps —— 确认模型真的被加载过
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("E. ollama show 校验模型元数据");
        String showOut = run(ollama, "show", modelName);
        System.out.println("    show 输出（截断）: " + brief(showOut, 600));
        check("ollama/show", !showOut.isBlank() && !showOut.contains("Error"),
                oneLine(showOut));

        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String ff : failures) System.out.println("  FAIL " + ff);
        System.exit(failed == 0 ? 0 : 1);
    }

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

    /**
     * 收集模块的完整 state_dict（参数 + 持久化 buffer），键名保持 HF 风格。
     *
     * <p>与 Python 的 {@code model.state_dict()} 一致：
     * <b>既含 named_parameters，也含 named_buffers</b>。</p>
     */
    private static Map<String, Tensor> collectStateDict(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        collectParams(module, out, "");
        collectBuffers(module, out, "");
        return out;
    }

    private static void collectParams(Module m, Map<String, Tensor> out, String prefix) {
        org.bytedeco.pytorch.StringTensorDict ps = m.named_parameters();
        for (long i = 0; i < ps.size(); i++) {
            org.bytedeco.pytorch.StringTensorDictItem it = ps.get(i);
            String k = it.key().getString();
            out.put(prefix.isEmpty() ? k : prefix + "." + k, it.value());
        }
    }

    private static void collectBuffers(Module m, Map<String, Tensor> out, String prefix) {
        org.bytedeco.pytorch.StringTensorDict bs = m.named_buffers();
        for (long i = 0; i < bs.size(); i++) {
            org.bytedeco.pytorch.StringTensorDictItem it = bs.get(i);
            String k = it.key().getString();
            out.put(prefix.isEmpty() ? k : prefix + "." + k, it.value());
        }
    }

    private static String resolveOllama() {
        String[] candidates = {
            "/Applications/Ollama.app/Contents/Resources/ollama",
            "/usr/local/bin/ollama",
            "/opt/homebrew/bin/ollama"
        };
        for (String c : candidates) {
            if (Files.isExecutable(Path.of(c))) return c;
        }
        return "ollama";
    }

    /**
     * 用 ollama 的 <b>HTTP API</b> 提问并抓回答。
     *
     * <p>不用 {@code ollama run} CLI 是因为它会输出 ANSI 进度条，
     * 且把「提问」和「回答」混在同一条流里难以区分。这里直接打
     * {@code POST /api/chat}，拿结构化 JSON 响应。</p>
     *
     * <p>★ 必须用 Java 的 HttpClient 而不是 {@code curl -d} ★：
     * 命令行传中文 JSON 会被按字节乱编码，ollama 侧就报
     * {@code invalid character 'ç' looking for beginning of value}。</p>
     */
    private static String ollamaAsk(String ollama, String model, String prompt)
            throws Exception {
        String body = "{\"model\":\"" + model + "\","
                + "\"messages\":[{\"role\":\"user\",\"content\":\"" + jsonEscape(prompt) + "\"}],"
                + "\"stream\":false,\"options\":{\"num_predict\":128,"
                + "\"stop\":[\"<|im_end|>\",\"<|im_start|>\",\"<|endoftext|>\"]}}";
        String resp = httpPostJson("http://127.0.0.1:11434/api/chat", body);
        if (resp == null || resp.isBlank()) return "";
        // ★ 诊断：把原始响应前 400 字节原样打出来（字节级 hex 前 64 字节）★
        System.out.println("    [原始响应] " + resp.length() + " 字节");
        System.out.println("    [前 240 字节] " + resp.substring(0, Math.min(240, resp.length())));
        // 从 JSON 里抠出 message.content
        try {
            com.fasterxml.jackson.databind.JsonNode node =
                    new com.fasterxml.jackson.databind.ObjectMapper().readTree(resp);
            com.fasterxml.jackson.databind.JsonNode msg = node.path("message");
            if (msg.has("content")) return msg.get("content").asText();
            if (node.has("response")) return node.get("response").asText();
            if (node.has("error")) return "ERROR: " + node.get("error").asText();
            return resp;
        } catch (Exception e) {
            return "PARSE_FAIL: " + e.getMessage() + " | 原始: " + resp;
        }
    }

    /** JSON 字符串转义（保留中文原样，靠 UTF-8 传输）。★ 返回值<b>不含</b>外层引号 ★ */
    private static String jsonEscape(String s) {
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"':  sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n");  break;
                case '\r': sb.append("\\r");  break;
                case '\t': sb.append("\\t");  break;
                default:
                    // 控制字符转义；其余（含中文）原样保留
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                    else sb.append(c);
                    break;
            }
        }
        return sb.toString();
    }

    /** 用 Java HttpClient POST JSON（严格 UTF-8）。 */
    private static String httpPostJson(String url, String body) {
        try {
            java.net.http.HttpClient client = java.net.http.HttpClient.newBuilder()
                    .connectTimeout(java.time.Duration.ofSeconds(10))
                    .build();
            java.net.http.HttpRequest req = java.net.http.HttpRequest.newBuilder()
                    .uri(java.net.URI.create(url))
                    .header("Content-Type", "application/json; charset=utf-8")
                    .timeout(java.time.Duration.ofSeconds(300))
                    .POST(java.net.http.HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                    .build();
            java.net.http.HttpResponse<String> resp =
                    client.send(req, java.net.http.HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            return resp.body();
        } catch (Exception e) {
            return "{\"error\":\"" + e.getMessage() + "\"}";
        }
    }

    /** 跑一条 ollama 命令并抓输出（去掉 ANSI 转义与进度条）。 */
    private static String run(String ollama, String... args) throws Exception {
        java.util.List<String> cmd = new java.util.ArrayList<>();
        cmd.add(ollama);
        cmd.addAll(java.util.Arrays.asList(args));
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        pb.environment().put("OLLAMA_HOST", "127.0.0.1:11434");
        // 关掉进度条与彩色，避免污染日志
        pb.environment().put("TERM", "dumb");
        pb.environment().put("NO_COLOR", "1");
        Process proc = pb.start();
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line).append('\n');
        }
        proc.waitFor();
        return stripAnsi(sb.toString());
    }

    /**
     * 去掉 ANSI 控制序列。
     *
     * <p>ollama 的进度条会输出 {@code ESC[?25l} / {@code ESC[2K} 这类序列，
     * 直接塞进日志会把内容搅乱，必须剥掉。</p>
     */
    private static String stripAnsi(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder();
        boolean inEsc = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (inEsc) {
                // CSI 序列以字母结束
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) inEsc = false;
                continue;
            }
            if (c == '\u001b') { inEsc = true; continue; }
            sb.append(c);
        }
        return sb.toString();
    }

    private static boolean httpGet(String url) {
        try {
            ProcessBuilder pb = new ProcessBuilder("curl", "-s", "--max-time", "5", url);
            pb.redirectErrorStream(true);
            Process proc = pb.start();
            String out = new String(proc.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            proc.waitFor();
            return out.contains("version");
        } catch (Exception e) {
            return false;
        }
    }

    private static boolean containsAny(String text, String[] keys) {
        for (String k : keys) {
            if (k != null && !k.isBlank() && text.contains(k.trim())) return true;
        }
        return false;
    }

    private static String brief(String s, int n) {
        if (s == null) return "";
        String t = s.replace('\n', ' ').trim();
        return t.length() <= n ? t : t.substring(0, n) + "...";
    }

    private static String oneLine(String s) {
        if (s == null) return "";
        String t = s.replace('\n', ' ').trim();
        return t.length() <= 300 ? t : t.substring(0, 300) + "...";
    }
}
