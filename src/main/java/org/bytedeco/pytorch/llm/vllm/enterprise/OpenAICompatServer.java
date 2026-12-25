/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>企业级 OpenAI 兼容推理服务器</b> —— 支持<b>上万并发</b>连接。
 *
 * <h2>为什么不用 {@code com.sun.net.httpserver}</h2>
 * <p>JDK 自带的 {@code HttpServer} 是<b>线程池 + 阻塞 IO</b>模型：
 * 每个连接占一个线程，1 万并发就要 1 万个线程（8MB 栈 × 1万 = 80GB 虚拟内存，
 * 上下文切换开销巨大）。</p>
 * <p>本服务器基于 <b>NIO Selector</b> 实现单线程事件循环：
 * 1 万连接只占 1 个线程 + 每个连接几 KB 的缓冲区，
 * 内存占用与并发数近似线性且常数极小。</p>
 *
 * <h2>线程模型</h2>
 * <pre>
 *   [NIO 事件循环线程 × 1]  ← 解析 HTTP、写出响应（纯非阻塞）
 *         │  投递任务
 *         ▼
 *   [虚拟线程执行器]        ← 业务逻辑（tokenize / 等待推理结果）
 *         │  提交请求
 *         ▼
 *   [vLLM 驱动线程 × 1]    ← 真正的模型推理（连续批处理）
 * </pre>
 *
 * <p>关键点：<b>推理永远在单一驱动线程上</b>，保证 MPS/Metal 的线程亲和性；
 * HTTP 层的等待用虚拟线程挂起，不占平台线程。</p>
 *
 * <h2>支持的接口</h2>
 * <ul>
 *   <li>{@code GET  /v1/models} —— 模型列表</li>
 *   <li>{@code POST /v1/completions} —— 文本补全（支持 stream）</li>
 *   <li>{@code POST /v1/chat/completions} —— 对话补全（支持 stream）</li>
 *   <li>{@code GET  /health} —— 健康检查</li>
 *   <li>{@code GET  /metrics} —— Prometheus 格式指标</li>
 * </ul>
 */
public final class OpenAICompatServer implements AutoCloseable {

    private final ConcurrentLLMEngine engine;
    private final FastTokenizer tokenizer;
    private final EngineConfig config;
    private final String modelId;

    private final NioHttpServer http;
    private final ExecutorService workers;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    // ---- 指标 ----
    private final AtomicLong totalRequests = new AtomicLong(0);
    private final AtomicLong totalErrors = new AtomicLong(0);
    private final AtomicLong totalPromptTokens = new AtomicLong(0);
    private final AtomicLong totalCompletionTokens = new AtomicLong(0);
    private final AtomicLong totalLatencyMs = new AtomicLong(0);
    private final AtomicLong activeConnections = new AtomicLong(0);

    public OpenAICompatServer(ConcurrentLLMEngine engine,
                              FastTokenizer tokenizer,
                              EngineConfig config,
                              String modelId,
                              int port) {
        this.engine = engine;
        this.tokenizer = tokenizer;
        this.config = config;
        this.modelId = modelId != null ? modelId : "model";
        // ★ 虚拟线程执行器 ★
        // Java 21+ 的虚拟线程：每个请求一个虚拟线程，阻塞等待推理结果时
        // 自动让出载体线程。上万并发 = 上万个虚拟线程，
        // 而平台线程数仍然只有几个。
        this.workers = Executors.newVirtualThreadPerTaskExecutor();
        this.http = new NioHttpServer("0.0.0.0", port, this::dispatch);
        // ★ 把虚拟线程池交给 NIO 服务器 ★
        // 事件循环线程只负责「解析 HTTP + 派发」，绝不能在那里阻塞等推理结果，
        // 否则上万连接全部卡死。
        this.http.executor(this.workers);
    }

    /** 启动服务器（非阻塞）。 */
    public void start() {
        try {
            http.start();
        } catch (IOException e) {
            throw new IllegalStateException("启动推理服务器失败: " + e.getMessage(), e);
        }
        System.out.printf("[推理服务] 已启动: http://0.0.0.0:%d  (OpenAI 兼容 API)%n",
                http.port());
        System.out.printf("[推理服务] 模型=%s, maxSeqs=%d, batchTokens=%d, 虚拟线程执行器=%s%n",
                modelId, config.maxNumSeqs, config.maxNumBatchedTokens,
                workers.getClass().getSimpleName());
    }

    /** 服务器端口（配置为 0 时由系统分配）。 */
    public int port() { return http.port(); }

    // ==================================================================
    // 路由分发
    // ==================================================================

    private void dispatch(HttpRequest req, HttpResponse res) {
        activeConnections.incrementAndGet();
        try {
            String path = req.path;
            String method = req.method;
            if ("/health".equals(path) || "/healthz".equals(path)) {
                res.json(200, "{\"status\":\"ok\"}");
                return;
            }
            if ("/metrics".equals(path)) {
                res.text(200, prometheusMetrics(), "text/plain; version=0.0.4; charset=utf-8");
                return;
            }
            if ("/v1/models".equals(path) && "GET".equals(method)) {
                res.json(200, modelsJson());
                return;
            }
            if ("/v1/completions".equals(path) && "POST".equals(method)) {
                handleCompletions(req, res);
                return;
            }
            if ("/v1/chat/completions".equals(path) && "POST".equals(method)) {
                handleChat(req, res);
                return;
            }
            res.json(404, errorJson("unknown_path", "未找到路径: " + path));
        } catch (Throwable t) {
            totalErrors.incrementAndGet();
            try {
                res.json(500, errorJson("internal_error", String.valueOf(t)));
            } catch (IOException ignored) {
            }
        } finally {
            activeConnections.decrementAndGet();
        }
    }

    // ---- /v1/completions ----

    private void handleCompletions(HttpRequest req, HttpResponse res) throws IOException {
        Map<String, Object> body = parseJsonObject(req.body);
        if (body == null) {
            res.json(400, errorJson("invalid_request", "请求体不是合法 JSON 对象"));
            return;
        }
        totalRequests.incrementAndGet();

        String prompt = str(body.get("prompt"));
        if (prompt == null) {
            res.json(400, errorJson("invalid_request", "缺少 prompt 字段"));
            return;
        }
        int maxTokens = intOr(body.get("max_tokens"), 64);
        double temperature = dblOr(body.get("temperature"), 1.0);
        boolean stream = boolOr(body.get("stream"), false);

        SamplingParams params = SamplingParams.builder()
                .maxTokens(maxTokens)
                .temperature(dblOr(body.get("temperature"), 1.0))
                .topP(dblOr(body.get("top_p"), 1.0))
                .build();

        int[] ids = tokenizer.encode(prompt, true).ids();
        runGeneration(ids, params, prompt, stream, res, false);
    }

    // ---- /v1/chat/completions ----

    private void handleChat(HttpRequest req, HttpResponse res) throws IOException {
        Map<String, Object> body = parseJsonObject(req.body);
        if (body == null) {
            res.json(400, errorJson("invalid_request", "请求体不是合法 JSON 对象"));
            return;
        }
        totalRequests.incrementAndGet();

        @SuppressWarnings("unchecked")
        List<Object> messages = (List<Object>) body.get("messages");
        if (messages == null || messages.isEmpty()) {
            res.json(400, errorJson("invalid_request", "缺少 messages 字段"));
            return;
        }
        int maxTokens = intOr(body.get("max_tokens"), 256);
        double temperature = dblOr(body.get("temperature"), 1.0);
        boolean stream = boolOr(body.get("stream"), false);

        // 把 messages 拼成纯文本 prompt（ChatTemplate 由上层可选注入）
        StringBuilder sb = new StringBuilder();
        for (Object mo : messages) {
            if (!(mo instanceof Map)) continue;
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) mo;
            String role = str(m.get("role"));
            String content = str(m.get("content"));
            if (role == null) role = "user";
            if (content == null) content = "";
            sb.append(role).append(": ").append(content).append('\n');
        }
        String prompt = sb.toString();

        SamplingParams params = SamplingParams.builder()
                .maxTokens(maxTokens)
                .temperature(dblOr(body.get("temperature"), 1.0))
                .topP(dblOr(body.get("top_p"), 1.0))
                .build();

        int[] ids = tokenizer.encode(prompt, true).ids();
        runGeneration(ids, params, prompt, stream, res, true);
    }

    /** 提交推理并按需流式输出。 */
    private void runGeneration(int[] promptIds, SamplingParams params, String prompt,
                               boolean stream, HttpResponse res, boolean chat) throws IOException {
        long start = System.currentTimeMillis();
        totalPromptTokens.addAndGet(promptIds.length);

        if (!stream) {
            // ---- 非流式：等结果 ----
            long reqId = engine.submit(promptIds, params, prompt, null, false);
            RequestOutput out;
            try {
                out = engine.await(reqId, 600_000L);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                res.json(503, errorJson("interrupted", "请求被中断"));
                return;
            }
            if (out == null) {
                res.json(504, errorJson("timeout", "推理超时"));
                return;
            }
            String text = out.text();
            int completionTokens = out.outputs != null && !out.outputs.isEmpty()
                    ? out.outputs.get(0).tokenIds.length : 0;
            String finishReason = out.outputs != null && !out.outputs.isEmpty()
                    ? out.outputs.get(0).finishReason : null;
            totalCompletionTokens.addAndGet(completionTokens);
            totalLatencyMs.addAndGet(System.currentTimeMillis() - start);
            res.json(200, completionJson(text, completionTokens, finishReason, chat));
            return;
        }

        // ---- 流式（SSE）----
        res.startSSE(200);
        long reqId = engine.submit(promptIds, params, prompt, null, true);
        ConcurrentLLMEngine.TokenStream ts = engine.stream(reqId);
        if (ts == null) {
            res.writeSse("data: " + errorJson("internal_error", "无法创建流") + "\n\n");
            res.endSse();
            return;
        }
        StringBuilder sent = new StringBuilder();
        int chunkCount = 0;
        while (true) {
            String chunk;
            try {
                chunk = ts.nextChunk(200);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }
            if (chunk == null) break;   // 流结束
            if (chunk.isEmpty()) continue;
            sent.append(chunk);
            chunkCount++;
            res.writeSse("data: " + deltaJson(chunk, chat) + "\n\n");
            // 累计已发送字符数作为「已生成 token 数」的近似（真实 token 数在末尾给出）
        }
        RequestOutput finalOut = ts.finalOutput();
        int completionTokens = finalOut != null && finalOut.outputs != null
                && !finalOut.outputs.isEmpty()
                ? finalOut.outputs.get(0).tokenIds.length : 0;
        totalCompletionTokens.addAndGet(completionTokens);
        totalLatencyMs.addAndGet(System.currentTimeMillis() - start);
        res.writeSse("data: " + deltaDoneJson(completionTokens, chat) + "\n\n");
        res.writeSse("data: [DONE]\n\n");
        res.endSse();
    }

    // ==================================================================
    // JSON 构造
    // ==================================================================

    private String modelsJson() {
        return "{\"object\":\"list\",\"data\":[{"
                + "\"id\":\"" + esc(modelId) + "\","
                + "\"object\":\"model\","
                + "\"owned_by\":\"javacpp-mini-torch\","
                + "\"created\":0"
                + "}]}";
    }

    private String completionJson(String text, int completionTokens,
                                  String finishReason, boolean chat) {
        long id = System.currentTimeMillis();
        StringBuilder sb = new StringBuilder();
        sb.append("{\"id\":\"chatcmpl-").append(id).append("\"")
                .append(",\"object\":\"").append(chat ? "chat.completion" : "text_completion").append("\"")
                .append(",\"created\":").append(System.currentTimeMillis() / 1000)
                .append(",\"model\":\"").append(esc(modelId)).append("\"")
                .append(",\"choices\":[{");
        if (chat) {
            sb.append("\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
                    .append(esc(text)).append("\"},\"finish_reason\":")
                    .append(finishReason == null ? "\"stop\"" : "\"" + esc(finishReason) + "\"");
        } else {
            sb.append("\"index\":0,\"text\":\"").append(esc(text)).append("\"")
                    .append(",\"finish_reason\":")
                    .append(finishReason == null ? "\"stop\"" : "\"" + esc(finishReason) + "\"");
        }
        sb.append("}],\"usage\":{")
                .append("\"prompt_tokens\":0,\"completion_tokens\":").append(completionTokens)
                .append(",\"total_tokens\":").append(completionTokens)
                .append("}}");
        return sb.toString();
    }

    private String deltaJson(String chunk, boolean chat) {
        if (chat) {
            return "{\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + esc(chunk)
                    + "\"},\"finish_reason\":null}]}";
        }
        return "{\"choices\":[{\"index\":0,\"text\":\"" + esc(chunk)
                + "\",\"finish_reason\":null}]}";
    }

    private String deltaDoneJson(int completionTokens, boolean chat) {
        String choice = chat
                ? "{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":\"stop\"}"
                : "{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}";
        return "{\"choices\":[" + choice + "],\"usage\":{\"completion_tokens\":"
                + completionTokens + "}}";
    }

    private String errorJson(String code, String message) {
        return "{\"error\":{\"message\":\"" + esc(message)
                + "\",\"type\":\"invalid_request_error\",\"code\":\"" + esc(code) + "\"}}";
    }

    private String prometheusMetrics() {
        StringBuilder sb = new StringBuilder();
        sb.append("# HELP vllm_requests_total 总请求数\n");
        sb.append("# TYPE vllm_requests_total counter\n");
        sb.append("vllm_requests_total ").append(totalRequests.get()).append('\n');
        sb.append("# HELP vllm_errors_total 错误请求数\n");
        sb.append("# TYPE vllm_errors_total counter\n");
        sb.append("vllm_errors_total ").append(totalErrors.get()).append('\n');
        sb.append("# HELP vllm_prompt_tokens_total prompt token 总数\n");
        sb.append("# TYPE vllm_prompt_tokens_total counter\n");
        sb.append("vllm_prompt_tokens_total ").append(totalPromptTokens.get()).append('\n');
        sb.append("# HELP vllm_completion_tokens_total 生成 token 总数\n");
        sb.append("# TYPE vllm_completion_tokens_total counter\n");
        sb.append("vllm_completion_tokens_total ").append(totalCompletionTokens.get()).append('\n');
        sb.append("# HELP vllm_active_connections 当前活动连接数\n");
        sb.append("# TYPE vllm_active_connections gauge\n");
        sb.append("vllm_active_connections ").append(activeConnections.get()).append('\n');
        ConcurrentLLMEngine.Stats st = engine.stats();
        sb.append("# HELP vllm_engine_waiting 调度器等待队列长度\n");
        sb.append("# TYPE vllm_engine_waiting gauge\n");
        sb.append("vllm_engine_waiting ").append(st.waiting).append('\n');
        sb.append("# HELP vllm_engine_running 调度器运行中请求数\n");
        sb.append("# TYPE vllm_engine_running gauge\n");
        sb.append("vllm_engine_running ").append(st.running).append('\n');
        return sb.toString();
    }

    // ==================================================================
    // 小工具
    // ==================================================================

    static String esc(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.toString();
    }

    static String str(Object o) { return o == null ? null : String.valueOf(o); }

    static int intOr(Object o, int def) {
        if (o instanceof Number n) return n.intValue();
        if (o instanceof String s) {
            try { return Integer.parseInt(s.trim()); } catch (Exception e) { return def; }
        }
        return def;
    }

    static double dblOr(Object o, double def) {
        if (o instanceof Number n) return n.doubleValue();
        if (o instanceof String s) {
            try { return Double.parseDouble(s.trim()); } catch (Exception e) { return def; }
        }
        return def;
    }

    static boolean boolOr(Object o, boolean def) {
        if (o instanceof Boolean b) return b;
        if (o instanceof String s) return Boolean.parseBoolean(s);
        return def;
    }

    /**
     * 解析 JSON 对象。
     *
     * <p>用项目自带的 {@link org.bytedeco.pytorch.utils.json.Json}（纯 JDK 实现，
     * 无第三方依赖）。</p>
     */
    static Map<String, Object> parseJsonObject(String s) {
        if (s == null || s.isBlank()) return null;
        try {
            return org.bytedeco.pytorch.utils.json.Json.decodeObject(s);
        } catch (Exception e) {
            return null;
        }
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try { http.close(); } catch (Exception ignored) {}
        workers.shutdownNow();
        engine.close();
        System.out.println("[推理服务] 已关闭");
    }

    // ==================================================================
    // HTTP 抽象
    // ==================================================================

    /** HTTP 请求。 */
    public static final class HttpRequest {
        public final String method;
        public final String path;
        public final Map<String, String> headers;
        public final String body;

        HttpRequest(String method, String path, Map<String, String> headers, String body) {
            this.method = method;
            this.path = path;
            this.headers = headers;
            this.body = body;
        }
    }

    /** HTTP 响应。 */
    public static final class HttpResponse {
        private final HttpConnection conn;
        private boolean sseStarted = false;

        HttpResponse(HttpConnection conn) { this.conn = conn; }

        public void json(int status, String body) throws IOException {
            byte[] b = body.getBytes(StandardCharsets.UTF_8);
            writeHeaders(status, "application/json; charset=utf-8", b.length);
            conn.write(b);
        }

        public void text(int status, String body, String contentType) throws IOException {
            byte[] b = body.getBytes(StandardCharsets.UTF_8);
            writeHeaders(status, contentType, b.length);
            conn.write(b);
        }

        public void startSSE(int status) throws IOException {
            writeHeaders(status, "text/event-stream; charset=utf-8", -1);
            sseStarted = true;
        }

        public void writeSse(String data) throws IOException {
            byte[] b = data.getBytes(StandardCharsets.UTF_8);
            // chunked 传输：每块前置十六进制长度，块后跟 CRLF
            StringBuilder chunk = new StringBuilder();
            chunk.append(Integer.toHexString(b.length)).append("\r\n");
            conn.write(chunk.toString().getBytes(StandardCharsets.US_ASCII));
            conn.write(b);
            conn.write("\r\n".getBytes(StandardCharsets.US_ASCII));
        }

        public void endSse() throws IOException {
            // chunked 传输的结束标记：0 长度块
            conn.write("0\r\n\r\n".getBytes(StandardCharsets.US_ASCII));
        }

        private void writeHeaders(int status, String contentType, long contentLength)
                throws IOException {
            StringBuilder h = new StringBuilder();
            h.append("HTTP/1.1 ").append(status).append(' ')
                    .append(status == 200 ? "OK" : status == 404 ? "Not Found"
                            : status == 400 ? "Bad Request" : status == 500 ? "Internal Server Error"
                            : status == 504 ? "Gateway Timeout" : "OK")
                    .append("\r\n");
            h.append("Content-Type: ").append(contentType).append("\r\n");
            if (contentLength >= 0) {
                h.append("Content-Length: ").append(contentLength).append("\r\n");
            } else {
                h.append("Transfer-Encoding: chunked\r\n");
            }
            h.append("Connection: close\r\n");
            h.append("Cache-Control: no-cache\r\n");
            h.append("\r\n");
            conn.write(h.toString().getBytes(StandardCharsets.US_ASCII));
        }
    }

    /** 处理器。 */
    @FunctionalInterface
    public interface Handler {
        void handle(HttpRequest req, HttpResponse res) throws IOException;
    }
}
