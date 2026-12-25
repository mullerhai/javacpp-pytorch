/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.sglang;

import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.LLM;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>SGLang 万级并发压测示例</b>。
 *
 * <h2>验证什么</h2>
 * <ol>
 *   <li><b>RadixAttention 前缀复用</b>：一万条请求共享同一个长前缀，
 *       理论上只有第一条要真正算前缀，其余全部命中缓存 ——
 *       压测报告里的「前缀命中率」直接体现这项收益。</li>
 *   <li><b>并发承载</b>：一万并发下调度器不崩、不丢请求、不死锁。</li>
 *   <li><b>背压</b>：在途请求数有上限，超出的排队而不是 OOM。</li>
 * </ol>
 *
 * <h2>用法</h2>
 * <pre>
 *   java ... SGLangConcurrencyLoadTest --concurrency 10000 --max-tokens 128
 * </pre>
 */
public final class SGLangConcurrencyLoadTest {

    public static void main(String[] args) throws Exception {
        int concurrency = 1000;
        int maxTokens = 128;
        int promptLen = 64;
        int prefixLen = 256;      // 共享前缀长度
        int maxRunning = 256;
        int maxTotalTokens = 8192;
        String device = System.getProperty("mf.device", "mps");

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--concurrency" -> concurrency = Integer.parseInt(args[++i]);
                case "--max-tokens" -> maxTokens = Integer.parseInt(args[++i]);
                case "--prompt-len" -> promptLen = Integer.parseInt(args[++i]);
                case "--prefix-len" -> prefixLen = Integer.parseInt(args[++i]);
                case "--max-running" -> maxRunning = Integer.parseInt(args[++i]);
                case "--max-total-tokens" -> maxTotalTokens = Integer.parseInt(args[++i]);
                case "--device" -> device = args[++i];
                default -> { }
            }
        }

        System.out.println("========================================================");
        System.out.printf("[SGLang 压测] 并发=%d, 生成=%d token, 共享前缀=%d, 设备=%s%n",
                concurrency, maxTokens, prefixLen, device);
        System.out.printf("[SGLang 压测] 调度预算: maxRunning=%d, maxTotalTokens=%d%n",
                maxRunning, maxTotalTokens);
        System.out.println("========================================================");

        EngineConfig ec = EngineConfig.builder()
                .maxNumSeqs(maxRunning)
                .maxNumBatchedTokens(maxTotalTokens)
                .blockSize(16)
                .maxBlocks(8192)
                .device(device)
                .chunkedPrefillSize(512)
                .enablePrefixCaching(true)
                .build();

        SGLangConfig sc = SGLangConfig.builder()
                .maxRunningRequests(maxRunning)
                .maxTotalTokens(maxTotalTokens)
                .chunkedPrefillSize(512)
                .enableRadixCache(true)
                .radixBlockSize(16)
                .build();

        // ---- 用真实模型做后端 ----
        System.out.println("[SGLang 压测] 加载模型 ...");
        LLM llm = LLM.tiny("qwen", ec);
        // 用 vLLM 的引擎做 SGLang 的 ModelRunner 后端：
        // 两者都是「prefill + decode」的连续批处理模型，
        // 这里把 SGLang 的调用转成 vLLM 的一次性生成。
        SGLangEngine engine = SGLangEngine.create(sc)
                .withModelRunner(new LLMBackedRunner(llm, maxTokens));
        ConcurrentSGLangEngine gateway = new ConcurrentSGLangEngine(engine, sc,
                Math.max(concurrency, 1024));
        gateway.start();

        String sharedPrefix = buildText(prefixLen);
        // ★ 供 lambda 捕获，必须是 effectively final ★
        final int finalMaxTokens = maxTokens;
        final int finalPromptLen = promptLen;
        AtomicInteger ok = new AtomicInteger();
        AtomicInteger fail = new AtomicInteger();
        AtomicLong totalTokens = new AtomicLong();
        AtomicLong totalLatency = new AtomicLong();
        AtomicLong maxLatency = new AtomicLong();
        List<Long> latencies = java.util.Collections.synchronizedList(new ArrayList<>());

        ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
        CountDownLatch latch = new CountDownLatch(concurrency);
        long wallStart = System.currentTimeMillis();

        for (int i = 0; i < concurrency; i++) {
            final int idx = i;
            pool.execute(() -> {
                long t0 = System.currentTimeMillis();
                try {
                    // 共享前缀 + 各自不同的尾部 → RadixAttention 应大量命中
                    String prompt = sharedPrefix + " unique-suffix-" + idx + " " + buildText(finalPromptLen);
                    int[] ids = llm.tokenizer().encode(prompt, true).ids();
                    long reqId = gateway.submit(ids, SGLangSamplingParams.builder().temperature(0f).maxNewTokens(finalMaxTokens).build());
                    SGLangRequest out = gateway.await(reqId, 600_000L);
                    if (out == null || out.status() == SGLangRequest.Status.ABORTED) {
                        fail.incrementAndGet();
                    } else {
                        ok.incrementAndGet();
                        totalTokens.addAndGet(out.outputTokenIds().size());
                    }
                } catch (Throwable t) {
                    fail.incrementAndGet();
                } finally {
                    long dt = System.currentTimeMillis() - t0;
                    totalLatency.addAndGet(dt);
                    maxLatency.accumulateAndGet(dt, Math::max);
                    latencies.add(dt);
                    latch.countDown();
                }
            });
        }

        latch.await();
        long wallMs = System.currentTimeMillis() - wallStart;
        pool.shutdown();

        double wallSec = wallMs / 1000.0;
        List<Long> sorted = new ArrayList<>(latencies);
        sorted.sort(null);

        System.out.println();
        System.out.println("========================================================");
        System.out.println("[SGLang 报告]");
        System.out.printf("  并发数        : %d%n", concurrency);
        System.out.printf("  成功 / 失败   : %d / %d%n", ok.get(), fail.get());
        System.out.printf("  成功率        : %.2f%%%n",
                concurrency > 0 ? 100.0 * ok.get() / concurrency : 0);
        System.out.printf("  总耗时        : %.3f s%n", wallSec);
        System.out.printf("  吞吐量        : %.2f 请求/秒%n",
                wallSec > 0 ? concurrency / wallSec : 0);
        System.out.printf("  生成 token    : %d (%.2f token/秒)%n",
                totalTokens.get(), wallSec > 0 ? totalTokens.get() / wallSec : 0);
        System.out.printf("  平均延迟      : %.2f ms%n",
                totalLatency.get() / Math.max(1, ok.get() + fail.get()));
        System.out.printf("  P50 / P90 / P99: %.2f / %.2f / %.2f ms%n",
                pct(sorted, 50), pct(sorted, 90), pct(sorted, 99));
        System.out.printf("  最大延迟      : %d ms%n", maxLatency.get());
        System.out.printf("  网关统计      : %s%n", gateway.stats());
        System.out.println("========================================================");

        gateway.close();
        llm.close();
    }

    /**
     * 把 SGLang 的 prefill/decode 调用桥接到真实的 vLLM 引擎。
     *
     * <p>SGLang 的 {@code ModelRunner} 是「每次 prefill/decode 返回一个 token」的
     * 细粒度接口；vLLM 引擎是「批量 forward」接口。这里做一层适配：
     * 用 vLLM 引擎跑一次完整生成，把结果回填到 SGLang 请求上。</p>
     */
    static final class LLMBackedRunner implements SGLangEngine.ModelRunner {
        private final LLM llm;
        private final int maxTokens;

        LLMBackedRunner(LLM llm, int maxTokens) {
            this.llm = llm;
            this.maxTokens = maxTokens;
        }

        @Override
        public int prefill(SGLangRequest request, int startOffset, int numTokens) {
            return decode(request);
        }

        @Override
        public int decode(SGLangRequest request) {
            // 用 vLLM 引擎跑一次生成，取最后一个 token 作为本步产出。
            try {
                int[] ids = request.promptTokenIds();
                var params = SamplingParams.builder().maxTokens(maxTokens).temperature(0.0).build();
                llm.engine().addRequest(ids, params, null, null);
                var outs = llm.engine().generateAll();
                if (outs.isEmpty()) return 0;
                var out = outs.get(0);
                int[] gen = out.outputs.isEmpty() ? new int[0] : out.outputs.get(0).tokenIds;
                if (gen.length == 0) return 0;
                int last = gen[gen.length - 1];
                // 把生成的 token 补进 SGLang 请求的输出里
                for (int t : gen) {
                    request.appendToken(t);
                }
                return last;
            } catch (Throwable t) {
                return 0;
            }
        }

        @Override
        public void close() { }
    }

    private static double pct(List<Long> sorted, int p) {
        if (sorted.isEmpty()) return 0;
        int idx = (int) Math.round((p / 100.0) * (sorted.size() - 1));
        return sorted.get(Math.max(0, Math.min(sorted.size() - 1, idx)));
    }

    private static String buildText(int len) {
        StringBuilder sb = new StringBuilder();
        String[] words = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta",
                "eta", "theta", "iota", "kappa", "lambda", "mu"};
        for (int i = 0; i < len; i++) {
            if (i > 0) sb.append(' ');
            sb.append(words[i % words.length]);
        }
        return sb.toString();
    }
}
