/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.LLM;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>万级并发压测示例</b> —— 验证企业级 vLLM / SGLang 推理服务的吞吐与延迟。
 *
 * <h2>两种压测模式</h2>
 * <ol>
 *   <li><b>引擎直压</b>（{@code --mode engine}）：不经过 HTTP，
 *       直接用虚拟线程向 {@link ConcurrentLLMEngine} 灌请求，
 *       验证「连续批处理 + 背压」的调度能力。</li>
 *   <li><b>HTTP 压测</b>（{@code --mode http}）：起一个 NIO 服务端，
 *       再用上万条<b>裸 Socket</b>（而不是 HttpURLConnection）打进去，
 *       验证「NIO 事件循环 + 虚拟线程」的万连接承载能力。</li>
 * </ol>
 *
 * <h2>为什么要用裸 Socket</h2>
 * <p>{@code HttpURLConnection} 每次请求都要新建连接 + 走完整的 TLS/HTTP 栈，
 * 客户端本身就会成为瓶颈（1 万并发时客户端先崩）。
 * 用裸 Socket 手写最小 HTTP 请求，才能测出<b>服务端</b>的真实承载能力。</p>
 *
 * <h2>用法</h2>
 * <pre>
 *   # 引擎直压：10000 并发，每请求生成 128 token
 *   java ... VLLMConcurrencyLoadTest --mode engine --concurrency 10000 --max-tokens 128
 *
 *   # HTTP 压测：起服务 + 10000 并发 HTTP
 *   java ... VLLMConcurrencyLoadTest --mode http --concurrency 10000 --max-tokens 128 --port 18080
 * </pre>
 */
public final class VLLMConcurrencyLoadTest {

    public static void main(String[] args) throws Exception {
        String mode = "engine";
        int concurrency = 1000;
        int maxTokens = 128;
        int promptLen = 32;
        int port = 18080;
        String modelKind = "qwen";
        int maxNumSeqs = 256;
        int batchTokens = 8192;
        String device = System.getProperty("mf.device", "mps");
        int durationSec = 0;   // 0 = 打一轮就结束

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--mode" -> mode = args[++i];
                case "--concurrency" -> concurrency = Integer.parseInt(args[++i]);
                case "--max-tokens" -> maxTokens = Integer.parseInt(args[++i]);
                case "--prompt-len" -> promptLen = Integer.parseInt(args[++i]);
                case "--port" -> port = Integer.parseInt(args[++i]);
                case "--model" -> modelKind = args[++i];
                case "--max-seqs" -> maxNumSeqs = Integer.parseInt(args[++i]);
                case "--batch-tokens" -> batchTokens = Integer.parseInt(args[++i]);
                case "--device" -> device = args[++i];
                case "--duration" -> durationSec = Integer.parseInt(args[++i]);
                default -> { }
            }
        }

        System.out.println("========================================================");
        System.out.printf("[压测] 模式=%s, 并发=%d, 每请求生成=%d token, 设备=%s%n",
                mode, concurrency, maxTokens, device);
        System.out.printf("[压测] 引擎预算: maxSeqs=%d, batchTokens=%d%n",
                maxNumSeqs, batchTokens);
        System.out.println("========================================================");

        if ("http".equals(mode)) {
            runHttp(mode, concurrency, maxTokens, promptLen, port, modelKind,
                    maxNumSeqs, batchTokens, device, durationSec);
        } else {
            runEngine(concurrency, maxTokens, promptLen, modelKind,
                    maxNumSeqs, batchTokens, device, durationSec);
        }
    }

    // ==================================================================
    // 模式一：引擎直压
    // ==================================================================

    private static void runEngine(int concurrency, int maxTokens, int promptLen,
                                  String modelKind, int maxNumSeqs, int batchTokens,
                                  String device, int durationSec) throws Exception {
        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(maxNumSeqs)
                .maxNumBatchedTokens(batchTokens)
                .blockSize(16)
                .maxBlocks(4096)
                .device(device)
                .chunkedPrefillSize(512)
                .enablePrefixCaching(true)
                .build();

        System.out.println("[压测] 加载模型: " + modelKind + " ...");
        LLM llm = LLM.tiny(modelKind, cfg);
        System.out.println("[压测] 模型加载完成");

        ConcurrentLLMEngine engine = new ConcurrentLLMEngine(
                llm.engine(), cfg, Math.max(concurrency, 1024));
        engine.start();

        String prompt = buildPrompt(promptLen);
        SamplingParams params = SamplingParams.builder()
                .maxTokens(maxTokens)
                .temperature(0.0)
                .build();

        AtomicInteger ok = new AtomicInteger();
        AtomicInteger fail = new AtomicInteger();
        AtomicLong totalGenTokens = new AtomicLong();
        AtomicLong totalLatencyMs = new AtomicLong();
        AtomicLong maxLatencyMs = new AtomicLong();
        List<Long> latencies = java.util.Collections.synchronizedList(new ArrayList<>());

        // ★ 虚拟线程：1 万并发 = 1 万虚拟线程，平台线程数几乎不变 ★
        ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
        CountDownLatch latch = new CountDownLatch(concurrency);
        long wallStart = System.currentTimeMillis();

        for (int i = 0; i < concurrency; i++) {
            pool.execute(() -> {
                long t0 = System.currentTimeMillis();
                try {
                    int[] ids = llm.tokenizer().encode(prompt, true).ids();
                    long reqId = engine.submit(ids, params, prompt, null, false);
                    RequestOutput out = engine.await(reqId, 600_000L);
                    if (out == null) {
                        fail.incrementAndGet();
                    } else {
                        ok.incrementAndGet();
                        if (out.outputs != null && !out.outputs.isEmpty()) {
                            totalGenTokens.addAndGet(out.outputs.get(0).tokenIds.length);
                        }
                    }
                } catch (Throwable t) {
                    fail.incrementAndGet();
                } finally {
                    long dt = System.currentTimeMillis() - t0;
                    totalLatencyMs.addAndGet(dt);
                    maxLatencyMs.accumulateAndGet(dt, Math::max);
                    latencies.add(dt);
                    latch.countDown();
                }
            });
        }

        latch.await();
        long wallMs = System.currentTimeMillis() - wallStart;

        pool.shutdown();
        printReport("引擎直压", ok.get(), fail.get(), concurrency, wallMs,
                totalGenTokens.get(), totalLatencyMs.get(), maxLatencyMs.get(),
                latencies, engine.stats().toString());

        engine.close();
        llm.close();
    }

    // ==================================================================
    // 模式二：HTTP 压测
    // ==================================================================

    private static void runHttp(String mode, int concurrency, int maxTokens, int promptLen,
                                int port, String modelKind, int maxNumSeqs, int batchTokens,
                                String device, int durationSec) throws Exception {
        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(maxNumSeqs)
                .maxNumBatchedTokens(batchTokens)
                .blockSize(16)
                .maxBlocks(4096)
                .device(device)
                .chunkedPrefillSize(512)
                .enablePrefixCaching(true)
                .build();

        System.out.println("[压测] 加载模型: " + modelKind + " ...");
        LLM llm = LLM.tiny(modelKind, cfg);
        System.out.println("[压测] 模型加载完成");

        ConcurrentLLMEngine engine = new ConcurrentLLMEngine(
                llm.engine(), cfg, Math.max(concurrency, 1024));
        engine.start();

        OpenAICompatServer server = new OpenAICompatServer(
                engine, llm.tokenizer(), cfg, "tiny-" + modelKind, port);
        server.start();

        // 等端口就绪
        Thread.sleep(300);

        String prompt = buildPrompt(promptLen);
        String body = "{\"model\":\"tiny-" + modelKind + "\",\"prompt\":\"" + prompt
                + "\",\"max_tokens\":" + maxTokens + ",\"temperature\":0}";

        AtomicInteger ok = new AtomicInteger();
        AtomicInteger fail = new AtomicInteger();
        AtomicLong totalGenChars = new AtomicLong();
        AtomicLong totalLatencyMs = new AtomicLong();
        AtomicLong maxLatencyMs = new AtomicLong();
        List<Long> latencies = java.util.Collections.synchronizedList(new ArrayList<>());

        ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
        CountDownLatch latch = new CountDownLatch(concurrency);
        long wallStart = System.currentTimeMillis();

        for (int i = 0; i < concurrency; i++) {
            pool.execute(() -> {
                long t0 = System.currentTimeMillis();
                try {
                    String resp = httpPost("127.0.0.1", port, "/v1/completions", body);
                    if (resp != null && resp.contains("choices")) {
                        ok.incrementAndGet();
                        totalGenChars.addAndGet(resp.length());
                    } else {
                        fail.incrementAndGet();
                    }
                } catch (Throwable t) {
                    fail.incrementAndGet();
                } finally {
                    long dt = System.currentTimeMillis() - t0;
                    totalLatencyMs.addAndGet(dt);
                    maxLatencyMs.accumulateAndGet(dt, Math::max);
                    latencies.add(dt);
                    latch.countDown();
                }
            });
        }

        latch.await();
        long wallMs = System.currentTimeMillis() - wallStart;
        pool.shutdown();

        printReport("HTTP 压测", ok.get(), fail.get(), concurrency, wallMs,
                totalGenChars.get(), totalLatencyMs.get(), maxLatencyMs.get(),
                latencies, engine.stats().toString());

        server.close();
        engine.close();
        llm.close();
    }

    /** 裸 Socket 发一个 HTTP POST（避免 HttpURLConnection 的客户端瓶颈）。 */
    private static String httpPost(String host, int port, String path, String body)
            throws Exception {
        try (Socket sock = new Socket()) {
            sock.setTcpNoDelay(true);
            sock.setSoTimeout(300_000);
            sock.connect(new java.net.InetSocketAddress(host, port), 30_000);
            byte[] bodyBytes = body.getBytes(StandardCharsets.UTF_8);
            StringBuilder req = new StringBuilder();
            req.append("POST ").append(path).append(" HTTP/1.1\r\n");
            req.append("Host: ").append(host).append(':').append(port).append("\r\n");
            req.append("Content-Type: application/json\r\n");
            req.append("Content-Length: ").append(bodyBytes.length).append("\r\n");
            req.append("Connection: close\r\n\r\n");
            OutputStream os = sock.getOutputStream();
            os.write(req.toString().getBytes(StandardCharsets.US_ASCII));
            os.write(bodyBytes);
            os.flush();

            StringBuilder sb = new StringBuilder();
            try (BufferedReader br = new BufferedReader(
                    new InputStreamReader(sock.getInputStream(), StandardCharsets.UTF_8))) {
                char[] buf = new char[4096];
                int n;
                while ((n = br.read(buf)) > 0) {
                    sb.append(buf, 0, n);
                }
            }
            return sb.toString();
        }
    }

    // ==================================================================
    // 报告
    // ==================================================================

    private static void printReport(String title, int ok, int fail, int concurrency,
                                    long wallMs, long totalUnits, long totalLatencyMs,
                                    long maxLatencyMs, List<Long> latencies,
                                    String engineStats) {
        double wallSec = wallMs / 1000.0;
        double avgLatency = totalLatencyMs / Math.max(1, ok + fail);
        List<Long> sorted = new ArrayList<>(latencies);
        sorted.sort(null);
        double p50 = percentile(sorted, 50);
        double p90 = percentile(sorted, 90);
        double p99 = percentile(sorted, 99);

        System.out.println();
        System.out.println("========================================================");
        System.out.printf("[报告] %s%n", title);
        System.out.printf("  并发数        : %d%n", concurrency);
        System.out.printf("  成功 / 失败   : %d / %d%n", ok, fail);
        System.out.printf("  成功率        : %.2f%%%n",
                concurrency > 0 ? 100.0 * ok / concurrency : 0);
        System.out.printf("  总耗时        : %.3f s%n", wallSec);
        System.out.printf("  吞吐量        : %.2f 请求/秒%n",
                wallSec > 0 ? concurrency / wallSec : 0);
        System.out.printf("  生成总量      : %d (token 或 字符)%n", totalUnits);
        System.out.printf("  生成速率      : %.2f /秒%n",
                wallSec > 0 ? totalUnits / wallSec : 0);
        System.out.printf("  平均延迟      : %.2f ms%n", avgLatency);
        System.out.printf("  P50 / P90 / P99: %.2f / %.2f / %.2f ms%n", p50, p90, p99);
        System.out.printf("  最大延迟      : %d ms%n", maxLatencyMs);
        System.out.printf("  引擎统计      : %s%n", engineStats);
        System.out.println("========================================================");
    }

    private static double percentile(List<Long> sorted, int p) {
        if (sorted.isEmpty()) return 0;
        int idx = (int) Math.round((p / 100.0) * (sorted.size() - 1));
        return sorted.get(Math.max(0, Math.min(sorted.size() - 1, idx)));
    }

    /** 构造一个指定长度的 prompt。 */
    private static String buildPrompt(int len) {
        StringBuilder sb = new StringBuilder();
        String[] words = {"hello", "world", "the", "quick", "brown", "fox",
                "jumps", "over", "lazy", "dog", "model", "inference", "engine",
                "concurrent", "benchmark", "token", "throughput", "latency"};
        for (int i = 0; i < len; i++) {
            if (i > 0) sb.append(' ');
            sb.append(words[i % words.length]);
        }
        return sb.toString();
    }
}
