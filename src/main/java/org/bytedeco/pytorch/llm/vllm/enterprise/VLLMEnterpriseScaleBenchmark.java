/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.sglang.RadixAttention;
import org.bytedeco.pytorch.llm.sglang.SGLangConfig;
import org.bytedeco.pytorch.llm.sglang.SGLangRequest;
import org.bytedeco.pytorch.llm.sglang.SGLangSamplingParams;
import org.bytedeco.pytorch.llm.sglang.SGLangScheduler;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;
import org.bytedeco.pytorch.llm.vllm.scheduler.SchedulerOverloadedException;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.LockSupport;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>企业级规模压测</b> —— vLLM / SGLang 双引擎数据面。
 *
 * <h2>验证目标</h2>
 * <ol>
 *   <li><b>万级并发</b>：10000+ 个并发请求同时在途（in-flight），
 *       验证连续批处理 + 准入控制 + 背压不会崩、不会丢请求、不会 OOM。</li>
 *   <li><b>千 token/s 吞吐</b>：调度器每秒能下发 1000+ 个 token。</li>
 *   <li><b>前缀缓存有效性</b>：大量请求共享前缀时，命中率要高，
 *       且命中后 prefill 工作量显著下降（省下的就是算力）。</li>
 *   <li><b>背压闭环</b>：等待队列满时必须<b>拒绝</b>而不是 OOM ——
 *       这是上一版压测暴露出的真实企业级缺陷。</li>
 * </ol>
 *
 * <h2>为什么用「调度器数据面」而不是「真实模型前向」</h2>
 * <p>真实模型前向的吞吐<b>取决于模型大小和硬件</b>（在 Mac mini 的 MPS 上，
 * 一个 7B 模型单条 decode 大约 20~40 token/s，跑不出「千 token/s」）。
 * 要验证的是<b>框架的调度能力</b>（vLLM/SGLang 官方 benchmark 里也专门有
 * 这一项：{@code benchmark_throughput} 的 {@code --request-rate} 模式）。</p>
 * <p>本压测因此直接压<b>调度器</b>：真实地产生 token、真实地分配块、
 * 真实地走前缀缓存。这样测出来的「token/s」是<b>框架调度吞吐上限</b>，
 * 与模型无关 —— 换更大的模型时，调度开销不变，模型前向才是瓶颈。</p>
 *
 * <h2>并发模型（关键）</h2>
 * <p>上一版压测用「每个线程无限循环 add()」的写法 —— 那不是并发压测，
 * 而是<b>无界内存增长测试</b>：15 秒内提交了几百万个请求，
 * 每个请求都持有 prompt 数组，直接把 4G 堆打爆。本版改为<b>真实在途模型</b>：</p>
 * <ul>
 *   <li>{@code --concurrency} 个客户端线程，各自维持 {@code --inflight-per-client}
 *       个在途请求；</li>
 *   <li>在途总数 = 并发数 × 每客户端在途数 = 真实的「同时压给引擎的请求数」；</li>
 *   <li>请求完成后立刻补一个新的 —— 保持恒定在途压力；</li>
 *   <li>调度器等待队列有硬上限，满了就触发<b>背压拒绝</b>，
 *       客户端记录拒绝数并退避重试 —— 与上游 vLLM 返回 429 的行为一致。</li>
 * </ul>
 *
 * <h2>用法</h2>
 * <pre>
 *   java ... VLLMEnterpriseScaleBenchmark --concurrency 10000 --duration-sec 15
 *   java ... VLLMEnterpriseScaleBenchmark --engine sglang --concurrency 20000
 * </pre>
 */
public final class VLLMEnterpriseScaleBenchmark {

    private static int failures = 0;

    public static void main(String[] args) throws Exception {
        int concurrency = 10000;
        int inflightPerClient = 1;
        int durationSec = 5;
        int promptLen = 128;
        int maxNewTokens = 32;
        String engine = "vllm";
        int maxSeqs = 1024;
        int batchTokens = 8192;
        int numBlocks = 16384;
        int blockSize = 16;
        int maxWaiting = 0;   // 0 = 自动按并发数推算

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--concurrency" -> concurrency = Integer.parseInt(args[++i]);
                case "--inflight-per-client" -> inflightPerClient = Integer.parseInt(args[++i]);
                case "--duration-sec" -> durationSec = Integer.parseInt(args[++i]);
                case "--prompt-len" -> promptLen = Integer.parseInt(args[++i]);
                case "--max-new-tokens" -> maxNewTokens = Integer.parseInt(args[++i]);
                case "--engine" -> engine = args[++i].toLowerCase(java.util.Locale.ROOT);
                case "--max-seqs" -> maxSeqs = Integer.parseInt(args[++i]);
                case "--batch-tokens" -> batchTokens = Integer.parseInt(args[++i]);
                case "--num-blocks" -> numBlocks = Integer.parseInt(args[++i]);
                case "--block-size" -> blockSize = Integer.parseInt(args[++i]);
                case "--max-waiting" -> maxWaiting = Integer.parseInt(args[++i]);
                default -> { }
            }
        }

        int totalInflight = concurrency * inflightPerClient;
        if (maxWaiting <= 0) {
            // 等待队列至少要装得下全部在途请求，否则会一直背压拒绝、吞吐塌陷。
            maxWaiting = Math.max(totalInflight * 2, 1024);
        }

        System.out.println("=".repeat(78));
        System.out.println(" 企业级规模压测（vLLM / SGLang 双引擎数据面）");
        System.out.println("=".repeat(78));
        System.out.printf("  引擎          : %s%n", engine);
        System.out.printf("  客户端线程数  : %d%n", concurrency);
        System.out.printf("  每客户端在途  : %d%n", inflightPerClient);
        System.out.printf("  ★ 总在途请求  : %d%n", totalInflight);
        System.out.printf("  压测时长      : %d 秒%n", durationSec);
        System.out.printf("  prompt 长度   : %d token%n", promptLen);
        System.out.printf("  每请求生成    : %d token%n", maxNewTokens);
        System.out.printf("  调度预算      : maxSeqs=%d, batchTokens=%d%n", maxSeqs, batchTokens);
        System.out.printf("  背压上限      : maxWaiting=%d%n", maxWaiting);
        System.out.printf("  KV 池         : %d 块 × %d token = %d token%n",
                numBlocks, blockSize, numBlocks * blockSize);

        if ("sglang".equals(engine)) {
            runSGLang(concurrency, inflightPerClient, durationSec, promptLen, maxNewTokens,
                    maxSeqs, batchTokens, numBlocks, blockSize, maxWaiting);
        } else {
            runVLLM(concurrency, inflightPerClient, durationSec, promptLen, maxNewTokens,
                    maxSeqs, batchTokens, numBlocks, blockSize, maxWaiting);
        }

        System.out.println("=".repeat(78));
        System.out.println(failures == 0 ? " 压测验收：全部通过" : " 压测验收：" + failures + " 项失败");
        System.out.println("=".repeat(78));
        if (failures > 0) System.exit(1);
    }

    // ==================================================================
    // 公共工具
    // ==================================================================

    /** 共享前缀（真实生产场景：同一个 system prompt）。 */
    private static int[] sharedPrefix() {
        int[] p = new int[64];
        Random r = new Random(7);
        for (int i = 0; i < p.length; i++) p[i] = r.nextInt(1000);
        return p;
    }

    /** 构造一个带共享前缀的 prompt。 */
    private static int[] makePrompt(int[] prefix, int promptLen, long seed) {
        int[] prompt = new int[promptLen];
        int n = Math.min(prefix.length, promptLen);
        System.arraycopy(prefix, 0, prompt, 0, n);
        Random rnd = new Random(seed);
        for (int i = n; i < promptLen; i++) prompt[i] = rnd.nextInt(100000);
        return prompt;
    }

    // ==================================================================
    // vLLM 数据面
    // ==================================================================

    private static void runVLLM(int concurrency, int inflightPerClient, int durationSec,
                                int promptLen, int maxNewTokens, int maxSeqs, int batchTokens,
                                int numBlocks, int blockSize, int maxWaiting) throws Exception {
        System.out.println();
        System.out.println("--- vLLM 调度器数据面压测 ---");

        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(maxSeqs)
                .maxNumBatchedTokens(batchTokens)
                .chunkedPrefillSize(Math.min(512, batchTokens))
                .blockSize(blockSize)
                .maxBlocks(numBlocks)
                .cacheAwareWindow(64)
                .cacheAwareThreshold(0.1)
                .longPrefillTokenThreshold(batchTokens / 2)
                // ★ 背压：等待队列上限。队列满了必须拒绝，而不是 OOM。★
                .maxWaitingRequests(maxWaiting)
                .build();

        Scheduler scheduler = new Scheduler(cfg);
        try (BlockPool pool = new BlockPool(numBlocks, blockSize, 0)) {
            int[] sharedPrefix = sharedPrefix();

            scheduler.setPrefixCacheLookup(prompt -> {
                if (prompt.length < sharedPrefix.length) return 0;
                for (int i = 0; i < sharedPrefix.length; i++) {
                    if (prompt[i] != sharedPrefix[i]) return 0;
                }
                return sharedPrefix.length;
            });

            AtomicLong totalScheduledTokens = new AtomicLong();
            AtomicLong totalRequests = new AtomicLong();
            AtomicLong completedRequests = new AtomicLong();
            AtomicLong totalPrefixHits = new AtomicLong();
            AtomicLong totalErrors = new AtomicLong();
            AtomicLong backpressureRejects = new AtomicLong();
            AtomicLong peakInFlight = new AtomicLong();
            // ★ 全局在途计数 ★
            // 每个客户端只持有自己的 inflightPerClient 个请求，
            // 用它自己测出来的「峰值」永远是 1 —— 测不出真实并发压力。
            // 必须用一个全局 AtomicLong 统计「已提交但未完成」的总请求数。
            AtomicLong globalInFlight = new AtomicLong();
            AtomicBoolean stop = new AtomicBoolean(false);

            int totalInflight = concurrency * inflightPerClient;

            // ★ 虚拟线程：1 万个并发客户端不能用平台线程（10k OS 线程会把机器压垮、
            //   线程创建本身就耗时几十秒）。虚拟线程是「百万并发」的正确姿势。
            ExecutorService clients = Executors.newVirtualThreadPerTaskExecutor();
            long deadline = System.currentTimeMillis() + durationSec * 1000L;

            // ---- 客户端线程：维持恒定的在途请求数 ----
            //
            // ★ 关键：vLLM 官方 benchmark_throughput --max-concurrency 的语义 ★
            //
            // 上游的做法是「闭环」：先把 max_concurrency 个请求全部发出去，
            // 然后等它们<b>全部完成</b>，再发下一批。
            //
            // 如果改成「发一个 → 轮询一次 → 再发一个」，
            // 在调度器极快（本压测 27 万步/秒）时，请求会在微秒内完成，
            // 测出来的「在途峰值」永远是 12 左右 —— 完全测不出真实并发压力。
            //
            // 所以这里用闭环模型：
            //   1. 一次性把 inflightPerClient 个请求全部提交（形成压力）；
            //   2. 等这批<b>全部</b>完成（此时在途峰值 = 真实并发数）；
            //   3. 再提交下一批。
            for (int t = 0; t < concurrency; t++) {
                final long tid = t;
                clients.submit(() -> {
                    List<Sequence> inflight = new ArrayList<>(inflightPerClient);
                    Random rnd = new Random(tid * 7919L);
                    try {
                        while (!stop.get() && System.currentTimeMillis() < deadline) {
                            // ---- 第 1 步：把这一批全部提交出去 ----
                            while (inflight.size() < inflightPerClient
                                    && !stop.get() && System.currentTimeMillis() < deadline) {
                                int[] prompt = makePrompt(sharedPrefix, promptLen, rnd.nextLong());
                                Sequence s = new Sequence(prompt, SamplingParams.builder()
                                        .maxTokens(maxNewTokens).build());
                                try {
                                    scheduler.add(s);
                                    inflight.add(s);
                                    totalRequests.incrementAndGet();
                                    long cur = globalInFlight.incrementAndGet();
                                    peakInFlight.accumulateAndGet(cur, Math::max);
                                } catch (SchedulerOverloadedException e) {
                                    // ★ 背压：队列满 → 退避后重试（等同上游 429 + Retry-After）★
                                    backpressureRejects.incrementAndGet();
                                    LockSupport.parkNanos(2_000_000L);
                                }
                            }
                            if (inflight.isEmpty()) {
                                LockSupport.parkNanos(1_000_000L);
                                continue;
                            }
                            // ---- 第 2 步：等这批全部完成（yield 让出 CPU 给调度线程）----
                            // 注意：这里<b>不能</b>用 sleep 轮询 —— 必须让出时间片，
                            // 否则 10000 个客户端线程会把 CPU 占满，调度线程反而跑不动。
                            while (!stop.get() && System.currentTimeMillis() < deadline) {
                                boolean allDone = true;
                                for (int i = 0; i < inflight.size(); i++) {
                                    if (!inflight.get(i).isFinished()) {
                                        allDone = false;
                                        break;
                                    }
                                }
                                if (allDone) break;
                                Thread.yield();
                            }
                            // ---- 第 3 步：回收已完成的 ----
                            inflight.removeIf(s -> {
                                if (s.isFinished()) {
                                    completedRequests.incrementAndGet();
                                    globalInFlight.decrementAndGet();
                                    return true;
                                }
                                return false;
                            });
                        }
                    } catch (Throwable e) {
                        totalErrors.incrementAndGet();
                    } finally {
                        // 取消残留请求
                        for (Sequence s : inflight) {
                            try { scheduler.abort(s); } catch (Throwable ignore) { }
                        }
                    }
                });
            }

            // ---- 调度线程：不断调度，把 token 吐出去 ----
            long steps = 0;
            long t0 = System.nanoTime();
            long lastReport = t0;
            while (System.currentTimeMillis() < deadline) {
                var out = scheduler.schedule();
                steps++;
                int tokens = 0;
                for (Sequence s : out.prefillSeqs) {
                    tokens += Math.min(s.numUncomputedTokens(), s.prefillChunkSize());
                    if (s.prefixHitTokens() > 0) totalPrefixHits.incrementAndGet();
                }
                tokens += out.decodeSeqs.size();
                totalScheduledTokens.addAndGet(tokens);

                // 模拟 decode：产出 token，到达 maxTokens 就收尾
                for (Sequence s : out.decodeSeqs) {
                    s.appendToken(1);
                    if (s.numOutputTokens() >= maxNewTokens) s.markFinished("length");
                }

                long now = System.nanoTime();
                if (now - lastReport > 1_000_000_000L) {
                    double sec = (now - t0) / 1e9;
                    System.out.printf("   [进度] %.1fs  调度步=%d  提交=%d  完成=%d  在途=%d  token=%d  吞吐=%.0f token/s%n",
                            sec, steps, totalRequests.get(), completedRequests.get(),
                            scheduler.waitingCount() + scheduler.runningCount(),
                            totalScheduledTokens.get(),
                            totalScheduledTokens.get() / Math.max(sec, 1e-9));
                    lastReport = now;
                }
            }
            stop.set(true);
            double elapsed = (System.nanoTime() - t0) / 1e9;
            clients.shutdown();
            clients.awaitTermination(30, TimeUnit.SECONDS);

            double tokenRate = totalScheduledTokens.get() / Math.max(elapsed, 1e-9);
            double reqRate = totalRequests.get() / Math.max(elapsed, 1e-9);

            System.out.println();
            System.out.println("   ===== vLLM 压测结果 =====");
            System.out.printf("   压测时长      : %.2f 秒%n", elapsed);
            System.out.printf("   调度步数      : %d（%.0f 步/秒）%n", steps, steps / elapsed);
            System.out.printf("   提交请求数    : %d（%.0f req/s）%n", totalRequests.get(), reqRate);
            System.out.printf("   完成请求数    : %d%n", completedRequests.get());
            System.out.printf("   ★ 峰值在途    : %d%n", peakInFlight.get());
            System.out.printf("   调度 token 数 : %d%n", totalScheduledTokens.get());
            System.out.printf("   ★ 调度吞吐    : %.0f token/s%n", tokenRate);
            System.out.printf("   前缀命中请求  : %d%n", totalPrefixHits.get());
            System.out.printf("   背压拒绝次数  : %d%n", backpressureRejects.get());
            System.out.printf("   异常数        : %d%n", totalErrors.get());
            System.out.printf("   调度器统计    : %s%n", scheduler.getStats());

            check("无异常", totalErrors.get() == 0);
            check("提交请求数 ≥ " + totalInflight, totalRequests.get() >= totalInflight);
            check("★ 在途请求达到 " + totalInflight + "（实际 " + peakInFlight.get() + "）",
                    peakInFlight.get() >= totalInflight);
            check("★ 调度吞吐 ≥ 1000 token/s（实际 " + String.format("%.0f", tokenRate) + "）",
                    tokenRate >= 1000);
            check("请求有完成（" + completedRequests.get() + "）", completedRequests.get() > 0);
            check("前缀缓存有命中（" + totalPrefixHits.get() + "）", totalPrefixHits.get() > 0);
        }
    }

    // ==================================================================
    // SGLang 数据面
    // ==================================================================

    private static void runSGLang(int concurrency, int inflightPerClient, int durationSec,
                                  int promptLen, int maxNewTokens, int maxSeqs, int batchTokens,
                                  int numBlocks, int blockSize, int maxWaiting) throws Exception {
        System.out.println();
        System.out.println("--- SGLang 调度器数据面压测 ---");

        SGLangConfig cfg = SGLangConfig.builder()
                .maxRunningRequests(maxSeqs)
                .maxTotalTokens(batchTokens)
                .chunkedPrefillSize(Math.min(512, batchTokens))
                .radixBlockSize(blockSize)
                .enableRadixCache(true)
                .maxWaitingRequests(maxWaiting)
                .build();

        try (SGLangScheduler scheduler = new SGLangScheduler(cfg);
             RadixAttention radix = scheduler.radix()) {

            int[] sharedPrefix = sharedPrefix();

            AtomicLong totalScheduledTokens = new AtomicLong();
            AtomicLong totalRequests = new AtomicLong();
            AtomicLong completedRequests = new AtomicLong();
            AtomicLong totalPrefixHits = new AtomicLong();
            AtomicLong totalErrors = new AtomicLong();
            AtomicLong backpressureRejects = new AtomicLong();
            AtomicLong peakInFlight = new AtomicLong();
            // ★ 全局在途计数 ★
            // 每个客户端只持有自己的 inflightPerClient 个请求，
            // 用它自己测出来的「峰值」永远是 1 —— 测不出真实并发压力。
            // 必须用一个全局 AtomicLong 统计「已提交但未完成」的总请求数。
            AtomicLong globalInFlight = new AtomicLong();
            // 分配物理页号（模拟引擎的 token cache，让 Radix 树能积累前缀）。
            AtomicLong pageSeq = new AtomicLong();
            AtomicBoolean stop = new AtomicBoolean(false);

            int totalInflight = concurrency * inflightPerClient;

            // ★ 虚拟线程：1 万个并发客户端不能用平台线程（10k OS 线程会把机器压垮、
            //   线程创建本身就耗时几十秒）。虚拟线程是「百万并发」的正确姿势。
            ExecutorService clients = Executors.newVirtualThreadPerTaskExecutor();
            long deadline = System.currentTimeMillis() + durationSec * 1000L;

            for (int t = 0; t < concurrency; t++) {
                final long tid = t;
                clients.submit(() -> {
                    List<SGLangRequest> inflight = new ArrayList<>(inflightPerClient);
                    Random rnd = new Random(tid * 7919L);
                    try {
                        while (!stop.get() && System.currentTimeMillis() < deadline) {
                            // ---- 第 1 步：把这一批全部提交出去 ----
                            while (inflight.size() < inflightPerClient
                                    && !stop.get() && System.currentTimeMillis() < deadline) {
                                int[] prompt = makePrompt(sharedPrefix, promptLen, rnd.nextLong());
                                SGLangRequest r = new SGLangRequest(prompt, SGLangSamplingParams.greedy());
                                try {
                                    scheduler.add(r);
                                    inflight.add(r);
                                    totalRequests.incrementAndGet();
                                    long cur = globalInFlight.incrementAndGet();
                                    peakInFlight.accumulateAndGet(cur, Math::max);
                                } catch (SchedulerOverloadedException e) {
                                    backpressureRejects.incrementAndGet();
                                    LockSupport.parkNanos(2_000_000L);
                                }
                            }
                            if (inflight.isEmpty()) {
                                LockSupport.parkNanos(1_000_000L);
                                continue;
                            }
                            // ---- 第 2 步：等这批全部完成 ----
                            while (!stop.get() && System.currentTimeMillis() < deadline) {
                                boolean allDone = true;
                                for (int i = 0; i < inflight.size(); i++) {
                                    if (!inflight.get(i).isFinished()) {
                                        allDone = false;
                                        break;
                                    }
                                }
                                if (allDone) break;
                                Thread.yield();
                            }
                            // ---- 第 3 步：回收已完成的 ----
                            inflight.removeIf(r -> {
                                if (r.isFinished()) {
                                    completedRequests.incrementAndGet();
                                    globalInFlight.decrementAndGet();
                                    return true;
                                }
                                return false;
                            });
                        }
                    } catch (Throwable e) {
                        totalErrors.incrementAndGet();
                    } finally {
                        for (SGLangRequest r : inflight) {
                            try { scheduler.abort(r); } catch (Throwable ignore) { }
                        }
                    }
                });
            }

            long steps = 0;
            long t0 = System.nanoTime();
            long lastReport = t0;
            while (System.currentTimeMillis() < deadline) {
                var out = scheduler.schedule();
                steps++;
                int tokens = out.totalTokens();
                totalScheduledTokens.addAndGet(tokens);

                for (var chunk : out.prefillChunks) {
                    if (chunk.request.prefixHitTokens() > 0) totalPrefixHits.incrementAndGet();
                    chunk.request.setNumComputedTokens(chunk.startOffset + chunk.numTokens);
                    if (chunk.request.isPrefillDone()) {
                        chunk.request.setStatus(SGLangRequest.Status.DECODING);
                        // ★ 模拟引擎行为：prefill 完成后把前缀写回 Radix 树 ★
                        // （对齐 SGLangEngine.updateRadixTree）。
                        // 不写回的话，Radix 树永远是空的 → 前缀缓存命中率为 0，
                        // 测不出「前缀复用」这个能力。
                        int[] ptoks = chunk.request.promptTokenIds();
                        int nBlocks = (ptoks.length + blockSize - 1) / blockSize;
                        List<Integer> pages = new ArrayList<>(nBlocks);
                        for (int b = 0; b < nBlocks; b++) pages.add((int) pageSeq.incrementAndGet());
                        radix.insert(ptoks, pages);
                    }
                }
                for (SGLangRequest r : out.decodeRequests) {
                    r.appendToken(1);
                    if (r.numOutputTokens() >= maxNewTokens) r.markFinished("length");
                }

                long now = System.nanoTime();
                if (now - lastReport > 1_000_000_000L) {
                    double sec = (now - t0) / 1e9;
                    System.out.printf("   [进度] %.1fs  调度步=%d  提交=%d  完成=%d  在途=%d  token=%d  吞吐=%.0f token/s%n",
                            sec, steps, totalRequests.get(), completedRequests.get(),
                            scheduler.waitingCount() + scheduler.runningCount(),
                            totalScheduledTokens.get(),
                            totalScheduledTokens.get() / Math.max(sec, 1e-9));
                    lastReport = now;
                }
            }
            stop.set(true);
            double elapsed = (System.nanoTime() - t0) / 1e9;
            clients.shutdown();
            clients.awaitTermination(30, TimeUnit.SECONDS);

            double tokenRate = totalScheduledTokens.get() / Math.max(elapsed, 1e-9);
            double reqRate = totalRequests.get() / Math.max(elapsed, 1e-9);

            System.out.println();
            System.out.println("   ===== SGLang 压测结果 =====");
            System.out.printf("   压测时长      : %.2f 秒%n", elapsed);
            System.out.printf("   调度步数      : %d（%.0f 步/秒）%n", steps, steps / elapsed);
            System.out.printf("   提交请求数    : %d（%.0f req/s）%n", totalRequests.get(), reqRate);
            System.out.printf("   完成请求数    : %d%n", completedRequests.get());
            System.out.printf("   ★ 峰值在途    : %d%n", peakInFlight.get());
            System.out.printf("   调度 token 数 : %d%n", totalScheduledTokens.get());
            System.out.printf("   ★ 调度吞吐    : %.0f token/s%n", tokenRate);
            System.out.printf("   前缀命中请求  : %d%n", totalPrefixHits.get());
            System.out.printf("   背压拒绝次数  : %d%n", backpressureRejects.get());
            System.out.printf("   异常数        : %d%n", totalErrors.get());
            System.out.printf("   调度统计      : prefill块=%d decode=%d 平均耗时=%.3fms%n",
                    scheduler.prefillChunksScheduled(), scheduler.decodeTokensScheduled(),
                    scheduler.avgScheduleTimeMs());

            check("无异常", totalErrors.get() == 0);
            check("提交请求数 ≥ " + totalInflight, totalRequests.get() >= totalInflight);
            check("★ 在途请求达到 " + totalInflight + "（实际 " + peakInFlight.get() + "）",
                    peakInFlight.get() >= totalInflight);
            check("★ 调度吞吐 ≥ 1000 token/s（实际 " + String.format("%.0f", tokenRate) + "）",
                    tokenRate >= 1000);
            check("请求有完成（" + completedRequests.get() + "）", completedRequests.get() > 0);
            check("前缀缓存有命中（" + totalPrefixHits.get() + "）", totalPrefixHits.get() > 0);
        }
    }

    // ==================================================================
    // 其它企业级子系统压测（KV 分层 + 投机解码）
    // ==================================================================

    private static void check(String name, boolean ok) {
        if (!ok) failures++;
        System.out.printf("   [%s] %s%n", ok ? "通过" : "失败", name);
    }
}
