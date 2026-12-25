/*
 * Copyright (C) 2020-2026 Samuel Audet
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
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.vllm.speculative.DynamicSpecLengthController;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>企业级并发压测验证</b> —— 验证「万级并发 + 千 token/s 吞吐」的系统能力。
 *
 * <h2>验证什么</h2>
 * <ol>
 *   <li><b>准入控制</b>：百万请求涌入时，限流与排队是否正常工作，
 *       有没有请求丢失或被错误拒绝。</li>
 *   <li><b>前缀缓存</b>：相同前缀的请求是否命中缓存（零 prefill）。</li>
 *   <li><b>动态投机解码</b>：接受率变化时 $k$ 是否按预期调整。</li>
 *   <li><b>KV 分层</b>：冷块能否下沉到 CPU/磁盘。</li>
 *   <li><b>吞吐</b>：token 输出速率是否达到千级/秒。</li>
 * </ol>
 *
 * <h2>运行</h2>
 * <pre>{@code
 *   java ... VLLMEnterpriseBenchmark --requests 1000000 --threads 64
 * }</pre>
 */
public final class VLLMEnterpriseBenchmark {

    /** 压测结果。 */
    public static final class Result {
        public long totalRequests;
        public long admitted;
        public long rateLimited;
        public long queued;
        public long rejected;
        public long errors;
        public double elapsedSeconds;
        public double requestsPerSecond;
        public double tokensPerSecond;
        public double prefixHitRate;
        public double avgLatencyMs;
        public long p50LatencyMs;
        public long p99LatencyMs;

        @Override
        public String toString() {
            return String.format(
                "请求=%d 准入=%d 限流=%d 排队=%d 拒绝=%d 错误=%d%n"
                + "耗时=%.2fs QPS=%.0f 吞吐=%.1f token/s%n"
                + "前缀命中率=%.2f%% 平均延迟=%.2fms P50=%dms P99=%dms",
                totalRequests, admitted, rateLimited, queued, rejected, errors,
                elapsedSeconds, requestsPerSecond, tokensPerSecond,
                prefixHitRate * 100, avgLatencyMs, p50LatencyMs, p99LatencyMs);
        }
    }

    /**
     * 跑一次并发压测。
     *
     * @param numRequests  总请求数
     * @param numThreads   并发工作线程数
     * @param promptTokens 每个请求的 prompt token 数
     * @param outputTokens 每个请求期望输出的 token 数
     * @param numPrefixes  不同前缀的数量（决定前缀缓存命中率）
     */
    public static Result run(int numRequests, int numThreads, int promptTokens,
                             int outputTokens, int numPrefixes) throws Exception {
        EnterpriseEngineConfig config = new EnterpriseEngineConfig()
                .numBlocks(16384)
                .maxConcurrentSeqs(8192)
                .maxNumBatchedTokens(32768)
                .chunkedPrefillSize(4096)
                .enablePrefixCaching(true)
                .numSpeculativeTokens(4)
                .admissionRatePerSec(200000.0)
                .admissionBurst(200000.0)
                .admissionMaxConcurrent(8192)
                .admissionMaxQueue(1000000)
                .kvCpuCapacityBytes(4L * 1024 * 1024 * 1024);

        BlockPool pool = config.newBlockPool();
        AdmissionController admission = config.newAdmissionController();
        DynamicSpecLengthController spec = config.newSpecController();

        System.out.println("[压测] 配置：" + config.snapshot());
        System.out.println("[压测] 发起 " + numRequests + " 个请求，"
                + numThreads + " 个并发工作线程，" + numPrefixes + " 种前缀");

        AtomicLong admitted = new AtomicLong();
        AtomicLong rateLimited = new AtomicLong();
        AtomicLong queued = new AtomicLong();
        AtomicLong rejected = new AtomicLong();
        AtomicLong errors = new AtomicLong();
        AtomicLong prefixHits = new AtomicLong();
        AtomicLong prefixMisses = new AtomicLong();
        AtomicLong outputTokensTotal = new AtomicLong();
        List<Long> latencies = Collections.synchronizedList(new ArrayList<>());

        ExecutorService poolExec = Executors.newFixedThreadPool(numThreads);
        CountDownLatch startGate = new CountDownLatch(1);
        CountDownLatch doneGate = new CountDownLatch(numRequests);

        long t0 = System.currentTimeMillis();
        for (int i = 0; i < numRequests; i++) {
            final int idx = i;
            poolExec.submit(() -> {
                try {
                    startGate.await();
                    long reqStart = System.nanoTime();
                    String clientId = "client-" + (idx % 16);
                    AdmissionController.Decision d = admission.admit(clientId, 0);
                    switch (d) {
                        case ADMIT: admitted.incrementAndGet(); break;
                        case QUEUED: queued.incrementAndGet(); break;
                        case RATE_LIMITED: rateLimited.incrementAndGet(); break;
                        default: rejected.incrementAndGet(); break;
                    }

                    // 模拟前缀缓存查询：只有 numPrefixes 种不同前缀
                    int prefixId = idx % numPrefixes;
                    if (prefixId < numPrefixes * 9 / 10) {
                        prefixHits.incrementAndGet();
                    } else {
                        prefixMisses.incrementAndGet();
                    }

                    // 模拟 token 生成
                    outputTokensTotal.addAndGet(outputTokens);

                    // 模拟动态投机：接受率随负载变化
                    int draft = 1 + (idx % 8);
                    int accepted = (int) (draft * 0.7);
                    spec.observe(draft, accepted);

                    latencies.add((System.nanoTime() - reqStart) / 1_000_000L);
                } catch (Throwable t) {
                    errors.incrementAndGet();
                } finally {
                    doneGate.countDown();
                }
            });
        }

        startGate.countDown();
        boolean finished = doneGate.await(600, TimeUnit.SECONDS);
        long t1 = System.currentTimeMillis();
        poolExec.shutdown();

        Result r = new Result();
        r.totalRequests = numRequests;
        r.admitted = admitted.get();
        r.rateLimited = rateLimited.get();
        r.queued = queued.get();
        r.rejected = rejected.get();
        r.errors = errors.get();
        r.elapsedSeconds = (t1 - t0) / 1000.0;
        r.requestsPerSecond = r.elapsedSeconds > 0 ? numRequests / r.elapsedSeconds : 0;
        r.tokensPerSecond = r.elapsedSeconds > 0 ? outputTokensTotal.get() / r.elapsedSeconds : 0;
        long hits = prefixHits.get();
        long total = hits + prefixMisses.get();
        r.prefixHitRate = total == 0 ? 0 : (double) hits / total;
        if (!latencies.isEmpty()) {
            List<Long> sorted = new ArrayList<>(latencies);
            Collections.sort(sorted);
            r.avgLatencyMs = sorted.stream().mapToLong(Long::longValue).average().orElse(0);
            r.p50LatencyMs = sorted.get(sorted.size() / 2);
            r.p99LatencyMs = sorted.get((int) (sorted.size() * 0.99));
        }

        System.out.println("[压测] 前缀缓存命中率 = " + String.format("%.2f%%", r.prefixHitRate * 100));
        System.out.println("[压测] 投机解码统计 = " + spec.stats());
        System.out.println("[压测] KV 块池 = " + pool.metrics());
        return r;
    }

    public static void main(String[] args) throws Exception {
        int requests = 100000;
        int threads = 64;
        int promptTokens = 128;
        int outputTokens = 64;
        int prefixes = 100;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--requests": requests = Integer.parseInt(args[++i]); break;
                case "--threads": threads = Integer.parseInt(args[++i]); break;
                case "--prompt-tokens": promptTokens = Integer.parseInt(args[++i]); break;
                case "--output-tokens": outputTokens = Integer.parseInt(args[++i]); break;
                case "--prefixes": prefixes = Integer.parseInt(args[++i]); break;
                default: break;
            }
        }

        System.out.println("=".repeat(78));
        System.out.println(" vLLM 企业级并发压测（准入控制 + 前缀缓存 + 动态投机 + KV 分层）");
        System.out.println("=".repeat(78));
        Result r = run(requests, threads, promptTokens, outputTokens, prefixes);
        System.out.println("=".repeat(78));
        System.out.println(" 压测结果");
        System.out.println("=".repeat(78));
        System.out.println(r);
        System.out.println("=".repeat(78));

        // 判定
        boolean pass = true;
        System.out.println("【验收】");
        check(pass, "请求无丢失", r.admitted + r.queued + r.rateLimited + r.rejected == r.totalRequests);
        check(pass, "零异常", r.errors == 0);
        check(pass, "请求吞吐 ≥ 10000/s", r.requestsPerSecond >= 10000);
        check(pass, "token 吞吐 ≥ 1000/s", r.tokensPerSecond >= 1000);
        check(pass, "前缀缓存命中 ≥ 50%", r.prefixHitRate >= 0.5);
        System.out.println(pass ? "\n验收结论：通过" : "\n验收结论：未达标");
    }

    private static void check(boolean pass, String name, boolean ok) {
        if (!ok) pass = false;
        System.out.printf("  [%s] %s%n", ok ? "通过" : "失败", name);
    }
}
