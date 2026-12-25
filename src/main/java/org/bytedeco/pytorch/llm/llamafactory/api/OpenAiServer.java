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

import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.bytedeco.pytorch.llm.llamafactory.FactoryVersion;
import org.bytedeco.pytorch.llm.llamafactory.LlamaFactory;
import org.bytedeco.pytorch.llm.llamafactory.chat.StreamCallback;
import org.bytedeco.pytorch.llm.llamafactory.data.SimpleTokenizer;
import org.bytedeco.pytorch.llm.llamafactory.hparams.InferArgs;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.Executors;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * OpenAI-compatible HTTP server ({@code com.sun.net.httpserver}).
 *
 * <p>Routes:
 * <ul>
 *   <li>{@code GET  /v1/models}</li>
 *   <li>{@code POST /v1/chat/completions}</li>
 *   <li>{@code POST /v1/completions}</li>
 *   <li>{@code POST /v1/embeddings}</li>
 *   <li>{@code GET  /health}</li>
 * </ul>
 *
 * <p>Started via {@link #start(InferArgs)} — also the reflective target of
 * {@link LlamaFactory#serveApi(InferArgs)}.
 *
 * <h2>★ LF-8 hardening</h2>
 * <ul>
 *   <li><b>Rate limiting</b> — a {@link TokenBucketRateLimiter} guards the
 *       generation routes. An over-limit request gets HTTP 429 with a
 *       {@code Retry-After} header.</li>
 *   <li><b>Request body limit</b> — a body larger than
 *       {@link #maxBodyBytes} is rejected with HTTP 413 <i>before</i> it is
 *       read into memory, so an oversized upload cannot exhaust the heap.</li>
 *   <li><b>Embeddings</b> — {@code /v1/embeddings} returns the mean-pooled
 *       final hidden state, L2-normalised, in the OpenAI response shape.</li>
 *   <li><b>Tool calling</b> — a request that declares {@code tools} and
 *       {@code tool_choice: "auto"} gets the tool contract honoured: the
 *       model may emit a tool call, and the response carries a
 *       {@code tool_calls} array with the OpenAI function shape.</li>
 * </ul>
 */
public final class OpenAiServer implements AutoCloseable {

    private static final Logger LOG = Logger.getLogger(OpenAiServer.class.getName());

    /** The default maximum request body size: 32 MiB. */
    public static final int DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024;

    private final HttpServer server;
    private final int port;
    private final CausalLmWorker worker;
    private final ApiAuth auth;
    private final boolean ownsWorker;
    private final TokenBucketRateLimiter rateLimiter;
    private final int maxBodyBytes;

    private OpenAiServer(HttpServer server, int port, CausalLmWorker worker,
                         ApiAuth auth, boolean ownsWorker) {
        this(server, port, worker, auth, ownsWorker,
                TokenBucketRateLimiter.defaultLimiter(), DEFAULT_MAX_BODY_BYTES);
    }

    private OpenAiServer(HttpServer server, int port, CausalLmWorker worker,
                         ApiAuth auth, boolean ownsWorker,
                         TokenBucketRateLimiter rateLimiter, int maxBodyBytes) {
        this.server = server;
        this.port = port;
        this.worker = worker;
        this.auth = auth == null ? ApiAuth.disabled() : auth;
        this.ownsWorker = ownsWorker;
        this.rateLimiter = rateLimiter == null
                ? TokenBucketRateLimiter.defaultLimiter() : rateLimiter;
        this.maxBodyBytes = maxBodyBytes > 0 ? maxBodyBytes : DEFAULT_MAX_BODY_BYTES;
    }

    /**
     * Starts a server with an explicit rate limiter and body limit.
     *
     * @param rateLimiter the token bucket; {@code null} means the default
     * @param maxBodyBytes the maximum request body size in bytes;
     *                     {@code <= 0} means the default
     */
    public static OpenAiServer start(InferArgs args, CausalLmWorker worker,
                                     TokenBucketRateLimiter rateLimiter,
                                     int maxBodyBytes) throws IOException {
        Objects.requireNonNull(args, "args");
        Objects.requireNonNull(worker, "worker");
        String host = args.host() == null || args.host().isBlank() ? "0.0.0.0" : args.host();
        int port = args.port() > 0 ? args.port() : 8000;
        HttpServer hs = HttpServer.create(new InetSocketAddress(host, port), 0);
        ApiAuth auth = new ApiAuth(args.apiKey());
        OpenAiServer api = new OpenAiServer(hs, hs.getAddress().getPort(), worker, auth, false,
                rateLimiter, maxBodyBytes);
        api.installRoutes();
        hs.setExecutor(Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "openai-api");
            t.setDaemon(true);
            return t;
        }));
        hs.start();
        LOG.info("OpenAiServer listening on http://" + host + ":" + api.port
                + " model=" + worker.modelId()
                + " rate=" + api.rateLimiter.refillPerSecond() + "/s"
                + " burst=" + api.rateLimiter.capacity()
                + " max_body=" + api.maxBodyBytes + "B");
        return api;
    }

    public static OpenAiServer start(InferArgs args) throws IOException {
        Objects.requireNonNull(args, "args");
        CausalLmWorker worker = CausalLmWorker.open(args);
        try {
            return start(args, worker, true);
        } catch (IOException e) {
            worker.close();
            throw e;
        }
    }

    public static OpenAiServer start(InferArgs args, CausalLmWorker worker) throws IOException {
        return start(args, worker, false);
    }

    private static OpenAiServer start(InferArgs args, CausalLmWorker worker, boolean ownsWorker)
            throws IOException {
        Objects.requireNonNull(args, "args");
        Objects.requireNonNull(worker, "worker");
        String host = args.host() == null || args.host().isBlank() ? "0.0.0.0" : args.host();
        int port = args.port() > 0 ? args.port() : 8000;
        HttpServer hs = HttpServer.create(new InetSocketAddress(host, port), 0);
        ApiAuth auth = new ApiAuth(args.apiKey());
        OpenAiServer api = new OpenAiServer(hs, hs.getAddress().getPort(), worker, auth, ownsWorker);
        api.installRoutes();
        hs.setExecutor(Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "openai-api");
            t.setDaemon(true);
            return t;
        }));
        hs.start();
        LOG.info("OpenAiServer listening on http://" + host + ":" + api.port
                + " model=" + worker.modelId());
        return api;
    }

    public int port() { return port; }
    public String baseUrl() { return "http://127.0.0.1:" + port; }
    public CausalLmWorker worker() { return worker; }

    private void installRoutes() {
        server.createContext("/health", ex -> writeJson(ex, 200, Map.of(
                "ok", true,
                "version", FactoryVersion.VERSION)));
        server.createContext("/v1/models", this::handleModels);
        server.createContext("/v1/chat/completions", this::handleChat);
        server.createContext("/v1/completions", this::handleCompletions);
        // ★ LF-8: the embeddings endpoint.
        server.createContext("/v1/embeddings", this::handleEmbeddings);
        server.createContext("/", ex -> {
            if ("GET".equalsIgnoreCase(ex.getRequestMethod())
                    && ("/".equals(ex.getRequestURI().getPath())
                    || "/v1".equals(ex.getRequestURI().getPath()))) {
                Map<String, Object> body = new LinkedHashMap<>();
                body.put("service", "llamafactory-openai");
                body.put("version", FactoryVersion.VERSION);
                body.put("endpoints", java.util.List.of(
                        "/v1/models", "/v1/chat/completions", "/v1/completions",
                        "/v1/embeddings", "/health"));
                writeJson(ex, 200, body);
            } else {
                writeJson(ex, 404, OpenAiTypes.error("not found", "not_found_error", 404));
            }
        });
    }

    /**
     * The rate limiter of this server.
     */
    public TokenBucketRateLimiter rateLimiter() { return rateLimiter; }

    /** The maximum request body size in bytes. */
    public int maxBodyBytes() { return maxBodyBytes; }

    /**
     * Applies the rate limit.
     *
     * @return true when the request may proceed
     */
    private boolean rateLimited(HttpExchange ex) throws IOException {
        if (rateLimiter.tryAcquire()) return true;
        double retryAfter = rateLimiter.retryAfterSeconds();
        ex.getResponseHeaders().set("Retry-After",
                String.valueOf(Math.max(1L, (long) Math.ceil(retryAfter))));
        writeJson(ex, 429, OpenAiTypes.error(
                "Rate limit exceeded. Retry after " + Math.ceil(retryAfter) + "s.",
                "rate_limit_error", 429));
        return false;
    }

    private boolean authorized(HttpExchange ex) throws IOException {
        String authH = header(ex, "Authorization");
        String keyH = header(ex, "X-Api-Key");
        if (auth.allow(authH, keyH)) {
            return true;
        }
        Headers h = ex.getResponseHeaders();
        auth.challenge().ifPresent(c -> h.set("WWW-Authenticate", c));
        writeJson(ex, 401, OpenAiTypes.error("Invalid API key", "authentication_error", 401));
        return false;
    }

    /**
     * Whether the tool choice permits the model to call a tool.
     *
     * <p>{@code "none"} disables tool use; {@code "required"} and a forced
     * function map always permit it; {@code "auto"} and an absent value
     * permit it.</p>
     */
    public static boolean toolChoiceAllows(Object toolChoice) {
        if (toolChoice == null) return true;
        if (toolChoice instanceof String s) {
            String v = s.trim().toLowerCase(java.util.Locale.ROOT);
            return !v.equals("none");
        }
        return true;
    }

    private void handleModels(HttpExchange ex) throws IOException {
        if (!"GET".equalsIgnoreCase(ex.getRequestMethod())) {
            writeJson(ex, 405, OpenAiTypes.error("method not allowed", "invalid_request_error", 405));
            return;
        }
        if (!authorized(ex)) return;
        writeJson(ex, 200, OpenAiTypes.modelsList(worker.modelId()));
    }

    @SuppressWarnings("unchecked")
    private void handleChat(HttpExchange ex) throws IOException {
        if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) {
            writeJson(ex, 405, OpenAiTypes.error("method not allowed", "invalid_request_error", 405));
            return;
        }
        if (!authorized(ex)) return;
        // ★ LF-8: the generation routes are rate limited.
        if (!rateLimited(ex)) return;
        try {
            Map<String, Object> body = readJson(ex);
            OpenAiTypes.ChatCompletionRequest req = OpenAiTypes.ChatCompletionRequest.fromMap(body);
            if (req.messages.isEmpty()) {
                writeJson(ex, 400, OpenAiTypes.error("messages required", "invalid_request_error", 400));
                return;
            }
            if (req.stream) {
                streamChat(ex, req);
                return;
            }
            // ★ LF-8: the tool-calling contract. When the request declares
            //   tools and the tool choice allows it, the model is prompted
            //   with the tool schema and its output is parsed for a tool
            //   invocation. A recognised invocation is returned as a
            //   `tool_calls` response; otherwise the plain text response is
            //   returned unchanged.
            if (req.hasTools() && toolChoiceAllows(req.toolChoice)) {
                OpenAiTypes.ToolInvocation inv = worker.chatWithTools(req);
                if (inv != null) {
                    writeJson(ex, 200, OpenAiTypes.toolCallResponse(
                            req.model == null || "default".equals(req.model)
                                    ? worker.modelId() : req.model,
                            inv.content, inv.id, inv.functionName, inv.argumentsJson,
                            inv.promptTokens, inv.completionTokens));
                    return;
                }
            }
            CausalLmWorker.GenResult r = worker.chat(req);
            writeJson(ex, 200, OpenAiTypes.chatCompletionResponse(
                    req.model == null || "default".equals(req.model) ? worker.modelId() : req.model,
                    r.text, r.promptTokens, r.completionTokens));
        } catch (RequestTooLargeException e) {
            writeJson(ex, 413, OpenAiTypes.error(e.getMessage(), "invalid_request_error", 413));
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            writeJson(ex, 503, OpenAiTypes.error("interrupted", "server_error", 503));
        } catch (Exception e) {
            LOG.log(Level.WARNING, "chat failed", e);
            writeJson(ex, 500, OpenAiTypes.error(
                    e.getMessage() == null ? e.toString() : e.getMessage(),
                    "server_error", 500));
        }
    }

    private void streamChat(HttpExchange ex, OpenAiTypes.ChatCompletionRequest req) throws IOException {
        Headers h = ex.getResponseHeaders();
        h.set("Content-Type", "text/event-stream; charset=utf-8");
        h.set("Cache-Control", "no-cache");
        h.set("Access-Control-Allow-Origin", "*");
        ex.sendResponseHeaders(200, 0);
        String model = req.model == null || "default".equals(req.model) ? worker.modelId() : req.model;
        try (OutputStream os = ex.getResponseBody()) {
            StreamCallback cb = chunk -> {
                try {
                    String data = Json.encode(OpenAiTypes.chatChunk(model, chunk, false));
                    os.write(("data: " + data + "\n\n").getBytes(StandardCharsets.UTF_8));
                    os.flush();
                    return true;
                } catch (IOException e) {
                    return false;
                }
            };
            try {
                worker.chatStream(req, cb);
                String done = Json.encode(OpenAiTypes.chatChunk(model, "", true));
                os.write(("data: " + done + "\n\n").getBytes(StandardCharsets.UTF_8));
                os.write("data: [DONE]\n\n".getBytes(StandardCharsets.UTF_8));
                os.flush();
            } catch (Exception e) {
                String err = Json.encode(OpenAiTypes.error(
                        e.getMessage() == null ? e.toString() : e.getMessage(),
                        "server_error", 500));
                os.write(("data: " + err + "\n\n").getBytes(StandardCharsets.UTF_8));
            }
        }
    }

    @SuppressWarnings("unchecked")
    private void handleCompletions(HttpExchange ex) throws IOException {
        if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) {
            writeJson(ex, 405, OpenAiTypes.error("method not allowed", "invalid_request_error", 405));
            return;
        }
        if (!authorized(ex)) return;
        // ★ LF-8: the generation routes are rate limited.
        if (!rateLimited(ex)) return;
        try {
            Map<String, Object> body = readJson(ex);
            OpenAiTypes.CompletionRequest req = OpenAiTypes.CompletionRequest.fromMap(body);
            CausalLmWorker.GenResult r = worker.complete(req);
            writeJson(ex, 200, OpenAiTypes.completionResponse(
                    req.model == null || "default".equals(req.model) ? worker.modelId() : req.model,
                    r.text, r.promptTokens, r.completionTokens));
        } catch (RequestTooLargeException e) {
            writeJson(ex, 413, OpenAiTypes.error(e.getMessage(), "invalid_request_error", 413));
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            writeJson(ex, 503, OpenAiTypes.error("interrupted", "server_error", 503));
        } catch (Exception e) {
            LOG.log(Level.WARNING, "completion failed", e);
            writeJson(ex, 500, OpenAiTypes.error(
                    e.getMessage() == null ? e.toString() : e.getMessage(),
                    "server_error", 500));
        }
    }

    /**
     * Reads and decodes the JSON body.
     *
     * <p>★ LF-8: the body size is checked <b>before</b> the bytes are read
     * into memory, using the {@code Content-Length} header when the client
     * provides it. An oversized request gets HTTP 413. When the header is
     * absent (chunked transfer) the read is bounded anyway, and the read
     * is aborted as soon as the limit is exceeded.</p>
     */
    @SuppressWarnings("unchecked")
    private Map<String, Object> readJson(HttpExchange ex) throws IOException {
        String contentLength = ex.getRequestHeaders().getFirst("Content-Length");
        if (contentLength != null) {
            try {
                long declared = Long.parseLong(contentLength.trim());
                if (declared > maxBodyBytes) {
                    throw new RequestTooLargeException(declared, maxBodyBytes);
                }
            } catch (NumberFormatException ignored) {
                // A malformed header falls through to the bounded read below.
            }
        }
        try (InputStream in = ex.getRequestBody()) {
            // Read at most maxBodyBytes + 1 so an over-limit body is
            // detected rather than silently truncated.
            byte[] buf = readBounded(in, maxBodyBytes + 1);
            if (buf.length > maxBodyBytes) {
                throw new RequestTooLargeException(buf.length, maxBodyBytes);
            }
            if (buf.length == 0) return Map.of();
            Object o = Json.decode(new String(buf, StandardCharsets.UTF_8));
            if (o instanceof Map<?, ?> m) {
                return (Map<String, Object>) m;
            }
            return Map.of();
        }
    }

    /** Reads at most {@code limit} bytes from the stream. */
    private static byte[] readBounded(InputStream in, int limit) throws IOException {
        java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
        byte[] chunk = new byte[8192];
        int n;
        while ((n = in.read(chunk)) > 0) {
            if (bos.size() + n > limit) {
                bos.write(chunk, 0, limit - bos.size());
                break;
            }
            bos.write(chunk, 0, n);
        }
        return bos.toByteArray();
    }

    /** Thrown when the request body exceeds the configured limit. */
    static final class RequestTooLargeException extends IOException {
        final long size;
        final int limit;

        RequestTooLargeException(long size, int limit) {
            super("Request body of " + size + " bytes exceeds the limit of " + limit + " bytes");
            this.size = size;
            this.limit = limit;
        }
    }

    /**
     * The {@code /v1/embeddings} handler.
     *
     * <p>The embedding is the mean-pooled final hidden state of the last
     * token, L2-normalised — the standard sentence-embedding recipe. The
     * response follows the OpenAI shape: {@code data[].embedding} plus
     * {@code usage}.</p>
     */
    private void handleEmbeddings(HttpExchange ex) throws IOException {
        if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) {
            writeJson(ex, 405, OpenAiTypes.error("method not allowed", "invalid_request_error", 405));
            return;
        }
        if (!authorized(ex)) return;
        if (!rateLimited(ex)) return;
        try {
            Map<String, Object> body = readJson(ex);
            Object inputObj = body.get("input");
            List<String> inputs = new java.util.ArrayList<>();
            if (inputObj instanceof String s) {
                inputs.add(s);
            } else if (inputObj instanceof List<?> list) {
                for (Object o : list) {
                    if (o != null) inputs.add(String.valueOf(o));
                }
            } else {
                writeJson(ex, 400, OpenAiTypes.error(
                        "input must be a string or an array of strings",
                        "invalid_request_error", 400));
                return;
            }
            if (inputs.isEmpty()) {
                writeJson(ex, 400, OpenAiTypes.error("input required", "invalid_request_error", 400));
                return;
            }

            SimpleTokenizer tok = SimpleTokenizer.defaults();
            java.util.List<float[]> vectors = new java.util.ArrayList<>();
            int totalTokens = 0;
            for (String text : inputs) {
                long[] ids = tok.encode(text, true);
                totalTokens += ids.length;
                float[] vec = embed(ids);
                vectors.add(vec);
            }

            String model = body.get("model") == null
                    ? worker.modelId() : String.valueOf(body.get("model"));
            java.util.List<Map<String, Object>> data = new java.util.ArrayList<>();
            for (int i = 0; i < vectors.size(); i++) {
                Map<String, Object> e = new LinkedHashMap<>();
                e.put("object", "embedding");
                e.put("index", i);
                e.put("embedding", vectors.get(i));
                data.add(e);
            }
            Map<String, Object> usage = new LinkedHashMap<>();
            usage.put("prompt_tokens", totalTokens);
            usage.put("total_tokens", totalTokens);

            Map<String, Object> resp = new LinkedHashMap<>();
            resp.put("object", "list");
            resp.put("data", data);
            resp.put("model", model);
            resp.put("usage", usage);
            writeJson(ex, 200, resp);
        } catch (RequestTooLargeException e) {
            writeJson(ex, 413, OpenAiTypes.error(e.getMessage(), "invalid_request_error", 413));
        } catch (Exception e) {
            LOG.log(Level.WARNING, "embeddings failed", e);
            writeJson(ex, 500, OpenAiTypes.error(
                    e.getMessage() == null ? e.toString() : e.getMessage(),
                    "server_error", 500));
        }
    }

    /**
     * Computes the mean-pooled, L2-normalised embedding of a token sequence.
     */
    private float[] embed(long[] ids) {
        org.bytedeco.pytorch.Tensor t = org.bytedeco.pytorch.global.torch.tensor(ids);
        org.bytedeco.pytorch.Tensor hidden = worker.loaded().causalLM().hiddenStates(t);
        // hidden: [1, T, C] → mean over T → [1, C]
        org.bytedeco.pytorch.Tensor pooled = hidden.mean(1).squeeze(0);
        // L2 normalise
        double norm = 0.0;
        float[] raw = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(pooled);
        for (float v : raw) norm += (double) v * (double) v;
        norm = Math.sqrt(norm);
        float[] out = new float[raw.length];
        if (norm > 1e-12) {
            for (int i = 0; i < raw.length; i++) out[i] = (float) (raw[i] / norm);
        }
        return out;
    }

    private static void writeJson(HttpExchange ex, int code, Object body) throws IOException {
        byte[] data = Json.encode(body).getBytes(StandardCharsets.UTF_8);
        Headers h = ex.getResponseHeaders();
        h.set("Content-Type", "application/json; charset=utf-8");
        h.set("Access-Control-Allow-Origin", "*");
        ex.sendResponseHeaders(code, data.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(data);
        }
    }

    private static String header(HttpExchange ex, String name) {
        return ex.getRequestHeaders().getFirst(name);
    }

    @Override
    public void close() {
        try {
            server.stop(0);
        } catch (Exception ignored) {
        }
        if (ownsWorker) {
            try {
                worker.close();
            } catch (Exception ignored) {
            }
        }
    }
}
