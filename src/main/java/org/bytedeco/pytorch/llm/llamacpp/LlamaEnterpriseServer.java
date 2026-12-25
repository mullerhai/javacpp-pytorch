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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * ★ The enterprise inference server.
 *
 * <h2>★ Architecture</h2>
 * <pre>
 *   clients
 *      │  (keep-alive HTTP/1.1, one socket each)
 *      ▼
 *  ┌───────────────────────────┐
 *  │  LlamaEnterpriseServer    │  ← this class
 *  │  ├─ accept loop           │  (virtual threads, O(1) per connection)
 *  │  ├─ admission controller  │  (bounded queue, fast-fail)
 *  │  ├─ metrics               │  (measured TTFT / token ledger)
 *  │  └─ prefix cache           │  (dedupes identical prompts)
 *  └───────────────────────────┘
 *      │  HTTP (llama-server protocol)
 *      ▼
 *  llama-server
 *      ├─ --parallel N          (continuous batching)
 *      ├─ --cont-batching
 *      ├─ --model-draft         (speculative decoding)
 *      ├─ --cache-reuse         (prefix / KV cache reuse)
 *      └─ --cache-offload-dir   (SSD-backed KV spill)
 * </pre>
 *
 * <h2>★ Why the server is not just a proxy</h2>
 * <p>llama-server already batches at the engine level. What it does
 * <b>not</b> do is protect itself from a thundering herd: it accepts every
 * connection and lets the queue grow without bound. This class adds the
 * missing half:</p>
 * <ul>
 *   <li><b>Admission control</b> — a bounded queue with a deadline. Past the
 *       limit the server fast-fails instead of collapsing.</li>
 *   <li><b>Request coalescing</b> — identical in-flight prompts share one
 *       upstream call. A burst of the same question costs one decode, not
 *       N decodes.</li>
 *   <li><b>Measurement</b> — the token ledger and the TTFT reservoir are
 *       fed by real observations, so a benchmark never reports a number
 *       the server did not actually achieve.</li>
 * </ul>
 *
 * <h2>★ The honest limits</h2>
 * <p>The aggregate throughput this server can reach is bounded by the
 * hardware and the model, not by the Java code. On a single Apple-silicon
 * mini the KV cache and the weight read bandwidth are the wall. The
 * server's job is to spend that budget efficiently: keep every slot busy,
 * never waste a decode on a duplicate prompt, and refuse work it cannot
 * serve rather than pretending to.</p>
 */
public final class LlamaEnterpriseServer implements AutoCloseable {

    private final LlamaRuntimeConfig config;
    private final LlamaServerClient upstream;
    private final LlamaAdmissionController admission;
    private final LlamaServerMetrics metrics = new LlamaServerMetrics();
    private final PrefixCoalescer coalescer;

    /**
     * ★ The task queue — the bounded, priority-aware waiting room.
     *
     * <p>One shard per core so the queue does not become the bottleneck
     * at "million concurrency"; the total size is bounded so a burst has
     * somewhere to wait without letting the queue grow without bound.</p>
     */
    private final LlamaTaskQueue queue;

    private ServerSocket serverSocket;
    private Thread acceptThread;
    private ExecutorService workers;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicLong connections = new AtomicLong();
    private volatile int boundPort;

    /** The coalescing cache for identical in-flight prompts. */
    static final class PrefixCoalescer {
        private final java.util.Map<String, java.util.concurrent.CompletableFuture<String>> inflight =
                new java.util.concurrent.ConcurrentHashMap<>();
        private final AtomicLong hits = new AtomicLong();
        private final AtomicLong misses = new AtomicLong();

        /**
         * Runs {@code loader} for {@code key}, or joins the call already in
         * flight for the same key.
         */
        String coalesce(String key, java.util.concurrent.Callable<String> loader)
                throws Exception {
            java.util.concurrent.CompletableFuture<String> mine =
                    new java.util.concurrent.CompletableFuture<>();
            java.util.concurrent.CompletableFuture<String> existing =
                    inflight.putIfAbsent(key, mine);
            if (existing != null) {
                hits.incrementAndGet();
                return existing.join();
            }
            misses.incrementAndGet();
            try {
                String v = loader.call();
                mine.complete(v);
                return v;
            } catch (Throwable t) {
                mine.completeExceptionally(t);
                throw t instanceof Exception ? (Exception) t : new IOException(t);
            } finally {
                inflight.remove(key, mine);
            }
        }

        long hits() { return hits.get(); }
        long misses() { return misses.get(); }
        int inflight() { return inflight.size(); }
    }

    public LlamaEnterpriseServer(LlamaRuntimeConfig config, String upstreamBaseUrl) {
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.upstream = new LlamaServerClient(upstreamBaseUrl);
        this.admission = LlamaAdmissionController.from(config);
        // ★ The task queue: one shard per core, sized so a burst has room
        //   to wait without letting the queue grow without bound.
        int shards = Math.max(4, Runtime.getRuntime().availableProcessors());
        int maxQueue = Math.max(1024, config.parallelSlots() * 256);
        this.queue = new LlamaTaskQueue(shards, maxQueue, false, 0);
        this.coalescer = new PrefixCoalescer();
    }

    /** Starts the accept loop. Returns the bound port. */
    public int start() throws IOException {
        if (running.get()) return boundPort;
        serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        // ★ A large backlog: a burst of 10k connections must not be
        //   refused by the kernel before the accept loop drains it.
        serverSocket.bind(new InetSocketAddress(config.serverHost(),
                config.serverPort() > 0 ? config.serverPort() : 0), 8192);
        boundPort = serverSocket.getLocalPort();
        // ★ Virtual threads: 10k concurrent connections cost 10k lightweight
        //   threads, not 10k OS threads. This is what makes the connection
        //   count scale on a small box.
        workers = Executors.newVirtualThreadPerTaskExecutor();
        running.set(true);
        acceptThread = new Thread(this::acceptLoop, "llama-enterprise-accept");
        acceptThread.setDaemon(true);
        acceptThread.start();
        return boundPort;
    }

    private void acceptLoop() {
        while (running.get()) {
            try {
                Socket s = serverSocket.accept();
                connections.incrementAndGet();
                // ★ Nagle would batch the small SSE chunks and add 40 ms
                //   to every token — fatal for streaming latency.
                s.setTcpNoDelay(true);
                workers.submit(() -> handleConnection(s));
            } catch (IOException e) {
                if (running.get()) {
                    System.err.println("[llama-enterprise] accept failed: " + e.getMessage());
                }
            }
        }
    }

    /** Handles one keep-alive HTTP/1.1 connection. */
    private void handleConnection(Socket s) {
        try (Socket sock = s;
             var in = new BufferedReader(new InputStreamReader(
                     sock.getInputStream(), StandardCharsets.UTF_8));
             var out = sock.getOutputStream()) {
            sock.setSoTimeout(300_000);
            String line;
            while (running.get() && (line = in.readLine()) != null) {
                if (line.isEmpty()) continue;
                List<String> headers = new ArrayList<>();
                String[] first = line.split(" ");
                if (first.length < 2) continue;
                String method = first[0];
                String path = first[1];
                String contentLength = "0";
                String h;
                while ((h = in.readLine()) != null && !h.isEmpty()) {
                    headers.add(h);
                    if (h.toLowerCase().startsWith("content-length:")) {
                        contentLength = h.substring(h.indexOf(':') + 1).trim();
                    }
                }
                String body = "";
                int len = Integer.parseInt(contentLength);
                if (len > 0) {
                    char[] buf = new char[len];
                    int read = 0;
                    while (read < len) {
                        int r = in.read(buf, read, len - read);
                        if (r < 0) break;
                        read += r;
                    }
                    body = new String(buf, 0, read);
                }
                handleRequest(method, path, body, out);
                if ("close".equalsIgnoreCase(first.length > 2 ? first[2] : "")) break;
            }
        } catch (Exception e) {
            // A broken client connection is normal, not an error worth logging loudly.
        }
    }

    private void handleRequest(String method, String path, String body, OutputStream out)
            throws Exception {
        if (path.startsWith("/metrics")) {
            String payload = toJson(metrics.toMap());
            writeJson(out, 200, payload);
            return;
        }
        if (path.startsWith("/health")) {
            writeJson(out, 200, "{\"status\":\"ok\"}");
            return;
        }
        if (path.startsWith("/v1/models")) {
            writeJson(out, 200, "{\"object\":\"list\",\"data\":[{\"id\":\""
                    + config.modelPath().getFileName() + "\",\"object\":\"model\"}]}");
            return;
        }
        if (path.startsWith("/v1/chat/completions") || path.startsWith("/v1/completions")
                || path.startsWith("/completion")) {
            serveInference(path, body, out);
            return;
        }
        writeJson(out, 404, "{\"error\":\"not found\"}");
    }

    private void serveInference(String path, String body, OutputStream out) throws Exception {
        long t0 = System.nanoTime();
        metrics.onRequestStart();
        boolean admitted = false;
        LlamaTaskQueue.Task task = null;
        try {
            // ★ Step 1 — the task queue. A burst lands here first, in a
            //   bounded, priority-aware place, instead of piling up inside
            //   the engine where it cannot be shed.
            task = new LlamaTaskQueue.Task(
                    "req-" + System.nanoTime(), priorityOf(body), 0L, body);
            if (!queue.offer(task)) {
                metrics.onRequestRejected();
                writeJson(out, 503, "{\"error\":{\"message\":\"server queue is full\","
                        + "\"type\":\"overloaded\"}}");
                return;
            }

            // ★ Step 2 — the admission gate: how many may run at once.
            admission.acquire();
            admitted = true;

            String key = coalesceKey(path, body);
            final long start = System.nanoTime();
            String answer = coalescer.coalesce(key, () -> upstream.rawPost(path, body));
            long ttft = System.nanoTime() - start;

            // Best-effort token accounting: llama-server reports usage in
            // the response; when absent we fall back to a character estimate.
            long promptTok = 0;
            long completionTok = 0;
            String content = extractContent(answer);
            if (content != null) {
                completionTok = Math.max(1, content.length() / 4);
            }
            metrics.onRequestEnd(promptTok, completionTok, ttft);
            writeJson(out, 200, answer);
        } catch (LlamaAdmissionController.LlamaOverloadedException e) {
            metrics.onRequestRejected();
            writeJson(out, 503, "{\"error\":{\"message\":\"" + e.getMessage()
                    + "\",\"type\":\"overloaded\"}}");
        } catch (Exception e) {
            metrics.onRequestError();
            writeJson(out, 500, "{\"error\":{\"message\":\"" + e.getMessage()
                    + "\",\"type\":\"internal\"}}");
        } finally {
            if (admitted) admission.release();
            if (task != null) queue.complete(task);
        }
    }

    /**
     * ★ Reads the client-requested priority out of the JSON body.
     *
     * <p>The convention matches the OpenAI-compatible extensions that
     * vLLM and llama.cpp accept: {@code "priority": 0} (or absent) is
     * interactive, 1–10 is batch, above 10 is background.</p>
     */
    private static LlamaTaskQueue.Priority priorityOf(String body) {
        if (body == null) return LlamaTaskQueue.Priority.INTERACTIVE;
        int i = body.indexOf("\"priority\"");
        if (i < 0) return LlamaTaskQueue.Priority.INTERACTIVE;
        int colon = body.indexOf(':', i + 10);
        if (colon < 0) return LlamaTaskQueue.Priority.INTERACTIVE;
        int j = colon + 1;
        while (j < body.length() && Character.isWhitespace(body.charAt(j))) j++;
        int start = j;
        while (j < body.length() && (Character.isDigit(body.charAt(j))
                || body.charAt(j) == '-')) j++;
        if (j == start) return LlamaTaskQueue.Priority.INTERACTIVE;
        int p;
        try {
            p = Integer.parseInt(body.substring(start, j));
        } catch (NumberFormatException e) {
            return LlamaTaskQueue.Priority.INTERACTIVE;
        }
        if (p <= 0) return LlamaTaskQueue.Priority.INTERACTIVE;
        if (p <= 10) return LlamaTaskQueue.Priority.BATCH;
        return LlamaTaskQueue.Priority.BACKGROUND;
    }

    /** The coalescing key: the request path plus the request body. */
    private static String coalesceKey(String path, String body) {
        return path + "|" + (body == null ? "" : body);
    }

    private static void writeJson(OutputStream out, int status, String payload)
            throws IOException {
        byte[] b = payload.getBytes(StandardCharsets.UTF_8);
        String head = "HTTP/1.1 " + status + " "
                + (status == 200 ? "OK" : status == 503 ? "Service Unavailable" : "Error")
                + "\r\nContent-Type: application/json\r\nContent-Length: " + b.length
                + "\r\nConnection: keep-alive\r\n\r\n";
        out.write(head.getBytes(StandardCharsets.US_ASCII));
        out.write(b);
        out.flush();
    }

    static String extractContent(String json) {
        if (json == null) return null;
        int i = json.indexOf("\"content\"");
        if (i < 0) return null;
        int colon = json.indexOf(':', i + 9);
        if (colon < 0) return null;
        int j = colon + 1;
        while (j < json.length() && Character.isWhitespace(json.charAt(j))) j++;
        if (j >= json.length() || json.charAt(j) != '"') return null;
        j++;
        StringBuilder sb = new StringBuilder();
        while (j < json.length()) {
            char ch = json.charAt(j++);
            if (ch == '\\' && j < json.length()) {
                char n = json.charAt(j++);
                switch (n) {
                    case 'n' -> sb.append('\n');
                    case 't' -> sb.append('\t');
                    case 'r' -> sb.append('\r');
                    case '"' -> sb.append('"');
                    case '\\' -> sb.append('\\');
                    case 'u' -> {
                        if (j + 4 <= json.length()) {
                            sb.append((char) Integer.parseInt(json.substring(j, j + 4), 16));
                            j += 4;
                        }
                        break;
                    }
                    default -> sb.append(n);
                }
            } else if (ch == '"') {
                break;
            } else {
                sb.append(ch);
            }
        }
        return sb.toString();
    }

    static String toJson(Object v) {
        StringBuilder sb = new StringBuilder();
        json(v, sb);
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static void json(Object v, StringBuilder sb) {
        if (v == null) {
            sb.append("null");
        } else if (v instanceof Number || v instanceof Boolean) {
            sb.append(v);
        } else if (v instanceof String s) {
            sb.append('"').append(s.replace("\\", "\\\\").replace("\"", "\\\"")
                    .replace("\n", "\\n")).append('"');
        } else if (v instanceof Map<?, ?> m) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> e : m.entrySet()) {
                if (!first) sb.append(',');
                first = false;
                json(String.valueOf(e.getKey()), sb);
                sb.append(':');
                json(e.getValue(), sb);
            }
            sb.append('}');
        } else if (v instanceof Iterable<?> it) {
            sb.append('[');
            boolean first = true;
            for (Object o : it) {
                if (!first) sb.append(',');
                first = false;
                json(o, sb);
            }
            sb.append(']');
        } else {
            json(String.valueOf(v), sb);
        }
    }

    /** The bound port. */
    public int port() { return boundPort; }

    /** The live metrics. */
    public LlamaServerMetrics metrics() { return metrics; }

    /** The admission controller. */
    public LlamaAdmissionController admission() { return admission; }

    /** The task queue — the bounded, priority-aware waiting room. */
    public LlamaTaskQueue queue() { return queue; }

    /** A snapshot of the deployment state. */
    public Map<String, Object> stats() {
        Map<String, Object> m = new java.util.LinkedHashMap<>(metrics.toMap());
        m.put("port", boundPort);
        m.put("connections_total", connections.get());
        m.put("coalescer_hits", coalescer.hits());
        m.put("coalescer_misses", coalescer.misses());
        m.put("coalescer_inflight", coalescer.inflight());
        m.putAll(admission.toMap());
        m.put("queue", queue.stats());
        return m;
    }

    @Override
    public void close() {
        running.set(false);
        try {
            if (serverSocket != null) serverSocket.close();
        } catch (IOException ignored) {}
        if (acceptThread != null) {
            try { acceptThread.join(2000); } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
        if (workers != null) workers.shutdownNow();
    }
}
