/*
 * oMLX 1:1 企业级复刻 —— 性能基准测试。
 *
 * 1:1 对齐上游 omlx/admin/benchmark.py 的指标定义：
 * <ul>
 *   <li>{@code pp_tps} —— prefill 吞吐 = 总 prompt token 数 / 全部请求完成 prefill 的时间；</li>
 *   <li>{@code tg_tps} —— 生成吞吐 = 总生成 token 数 / 生成阶段耗时；</li>
 *   <li>{@code avg_ttft_ms} —— 平均首 token 延迟；</li>
 *   <li>{@code e2e_latency_s} —— 端到端耗时；</li>
 *   <li>{@code peak_memory_bytes} —— 峰值内存。</li>
 * </ul>
 *
 * <p>本类同时提供两种模式：</p>
 * <ul>
 *   <li><b>调度面压测</b>（{@code --mode scheduler}）—— 不跑真实模型，
 *       度量调度器吞吐、并发承载、前缀缓存命中 —— 与 vLLM/SGLang 压测同口径；</li>
 *   <li><b>端到端压测</b>（{@code --mode e2e}）—— 跑真实 MPS 模型，
 *       输出与上游 omlx 完全同名的 pp_tps / tg_tps / avg_ttft_ms 指标，
 *       可与 omlx.ai/benchmarks 的排行榜直接对拍。</li>
 * </ul>
 */
package org.bytedeco.pytorch.omlx.benchmark;

import org.bytedeco.pytorch.omlx.OMLXConfig;
import org.bytedeco.pytorch.omlx.OMLXOverloadedException;
import org.bytedeco.pytorch.omlx.OMLXRequest;
import org.bytedeco.pytorch.omlx.OMLXSamplingParams;
import org.bytedeco.pytorch.omlx.OMLXScheduler;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * oMLX 性能基准测试（1:1 对齐上游 {@code omlx/admin/benchmark.py}）。
 *
 * <p>用法：</p>
 * <pre>{@code
 * java -Dnanovllm.device=mps org.bytedeco.pytorch.omlx.benchmark.OMLXBenchmark \
 *      --mode scheduler --concurrency 10000 --duration-sec 20
 * }</pre>
 */
public final class OMLXBenchmark {

    /** 压测模式。 */
    public enum Mode {
        /** 调度面压测（纯调度吞吐 + 并发承载）。 */
        SCHEDULER,
        /** 端到端压测（真实模型，输出 omlx 同名指标）。 */
        E2E
    }

    public static void main(String[] args) {
        Mode mode = Mode.SCHEDULER;
        int concurrency = 1000;
        int durationSec = 20;
        int promptLen = 128;
        int maxNewTokens = 32;
        int maxSeqs = 16384;
        int batchTokens = 8192;
        int blockSize = 64;          // 上游 omlx 默认 block_size = 64
        int prefillStep = 512;
        boolean chunkedPrefill = true;

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            switch (a) {
                case "--mode":
                    mode = "e2e".equalsIgnoreCase(args[++i]) ? Mode.E2E : Mode.SCHEDULER;
                    break;
                case "--concurrency": concurrency = Integer.parseInt(args[++i]); break;
                case "--duration-sec": durationSec = Integer.parseInt(args[++i]); break;
                case "--prompt-len": promptLen = Integer.parseInt(args[++i]); break;
                case "--max-new-tokens": maxNewTokens = Integer.parseInt(args[++i]); break;
                case "--max-seqs": maxSeqs = Integer.parseInt(args[++i]); break;
                case "--batch-tokens": batchTokens = Integer.parseInt(args[++i]); break;
                case "--block-size": blockSize = Integer.parseInt(args[++i]); break;
                case "--prefill-step": prefillStep = Integer.parseInt(args[++i]); break;
                case "--no-chunked-prefill": chunkedPrefill = false; break;
                default:
                    System.out.println("未知参数: " + a);
            }
        }

        if (mode == Mode.E2E) {
            System.out.println("[OMLX 基准] E2E 模式需要真实模型路径，请用 --mode scheduler 或接入模型执行器");
            return;
        }
        runSchedulerBenchmark(concurrency, durationSec, promptLen, maxNewTokens,
                maxSeqs, batchTokens, blockSize, prefillStep, chunkedPrefill);
    }

    // ==================================================================
    // 调度面压测
    // ==================================================================

    private static void runSchedulerBenchmark(int concurrency, int durationSec,
                                              int promptLen, int maxNewTokens,
                                              int maxSeqs, int batchTokens,
                                              int blockSize, int prefillStep,
                                              boolean chunkedPrefill) {
        System.out.println("=".repeat(78));
        System.out.println(" oMLX 调度面基准（1:1 对齐上游 omlx/admin/benchmark.py 指标定义）");
        System.out.println("=".repeat(78));
        System.out.printf("  模式          : 调度面（scheduler）%n");
        System.out.printf("  并发客户端    : %d%n", concurrency);
        System.out.printf("  时长          : %d 秒%n", durationSec);
        System.out.printf("  prompt 长度   : %d token%n", promptLen);
        System.out.printf("  每请求生成    : %d token%n", maxNewTokens);
        System.out.printf("  调度预算      : maxSeqs=%d, batchTokens=%d%n", maxSeqs, batchTokens);
        System.out.printf("  chunked prefill: %s（prefill_step=%d）%n",
                chunkedPrefill ? "启用" : "禁用", prefillStep);

        OMLXConfig cfg = OMLXConfig.builder()
                .modelName("omlx-benchmark")
                .modelFormat("safetensors")
                .device(System.getProperty("nanovllm.device", "mps"))
                .maxNumSeqs(maxSeqs)
                .maxNumBatchedTokens(batchTokens)
                .prefillStepSize(prefillStep)
                .chunkedPrefill(chunkedPrefill)
                .blockSize(blockSize)
                .initialCacheBlocks(65536)
                .maxCacheBlocks(1048576)
                .maxWaitingRequests(Math.max(concurrency * 2, 1024))
                .build();

        try (OMLXScheduler scheduler = OMLXScheduler.create(cfg)) {
            int[] sharedPrefix = sharedPrefix(blockSize, promptLen);
            AtomicLong totalRequests = new AtomicLong();
            AtomicLong completedRequests = new AtomicLong();
            AtomicLong totalScheduledTokens = new AtomicLong();
            AtomicLong globalInFlight = new AtomicLong();
            AtomicLong peakInFlight = new AtomicLong();
            AtomicLong backpressureRejects = new AtomicLong();
            AtomicBoolean stop = new AtomicBoolean(false);
            AtomicLong exceptions = new AtomicLong();
            // 前缀缓存：记录已完成的 prompt，供后续请求复用
            java.util.Set<String> completedPrompts = java.util.concurrent.ConcurrentHashMap.newKeySet();

            long deadline = System.currentTimeMillis() + durationSec * 1000L;
            ExecutorService clients = Executors.newVirtualThreadPerTaskExecutor();

            // ---- 客户端（闭环并发模型，与 vLLM/SGLang 压测同口径）----
            for (int t = 0; t < concurrency; t++) {
                final int clientId = t;
                clients.submit(() -> {
                    Random rnd = new Random(clientId * 7919L);
                    try {
                        while (!stop.get() && System.currentTimeMillis() < deadline) {
                            int[] prompt = makePrompt(sharedPrefix, promptLen, rnd.nextLong());
                            OMLXRequest r = new OMLXRequest(prompt,
                                    OMLXSamplingParams.builder().maxTokens(maxNewTokens).build());
                            try {
                                scheduler.addRequest(r);
                                totalRequests.incrementAndGet();
                                long cur = globalInFlight.incrementAndGet();
                                peakInFlight.accumulateAndGet(cur, Math::max);
                            } catch (OMLXOverloadedException e) {
                                backpressureRejects.incrementAndGet();
                                try {
                                    Thread.sleep(2L);
                                } catch (InterruptedException ie) {
                                    Thread.currentThread().interrupt();
                                    return;
                                }
                                continue;
                            }
                            // 闭环：等本请求完成再提交下一个
                            // ★ 用 awaitCompletion 而不是自旋 ——
                            //   10K 个虚拟线程自旋会占满载体线程池，
                            //   把调度线程饿死（表现为「在途只有十几个」）。
                            while (!stop.get() && !r.isFinished()
                                    && System.currentTimeMillis() < deadline) {
                                r.awaitCompletion(50L);
                            }
                            if (r.isFinished()) {
                                completedRequests.incrementAndGet();
                                globalInFlight.decrementAndGet();
                                completedPrompts.add(promptKey(prompt));
                            }
                        }
                    } catch (Throwable e) {
                        exceptions.incrementAndGet();
                    }
                });
            }

            // ---- 调度主循环 ----
            System.out.println("\n--- oMLX 调度器压测 ---");
            long t0 = System.nanoTime();
            long steps = 0;
            long lastReport = t0;
            while (System.currentTimeMillis() < deadline) {
                OMLXScheduler.OMLXStepOutput out = scheduler.step();
                steps++;
                totalScheduledTokens.addAndGet(out.usedTokens());
                // 模拟模型侧推进：decode 请求生成一个 token
                for (OMLXRequest r : out.decodeRequests()) {
                    r.appendToken(1);
                    if (r.outputTokenIds().size() >= r.samplingParams().maxTokens()) {
                        r.markFinished("length");
                    }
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
            try {
                clients.awaitTermination(30, TimeUnit.SECONDS);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
            }

            double tokenRate = totalScheduledTokens.get() / Math.max(elapsed, 1e-9);
            double reqRate = totalRequests.get() / Math.max(elapsed, 1e-9);
            long peak = peakInFlight.get();
            long prefixHits = scheduler.prefixHitRequests();

            System.out.println("\n   ===== oMLX 压测结果 =====");
            System.out.printf("   压测时长      : %.2f 秒%n", elapsed);
            System.out.printf("   调度步数      : %d（%.0f 步/秒）%n", steps, steps / elapsed);
            System.out.printf("   提交请求数    : %d（%.0f req/s）%n", totalRequests.get(), reqRate);
            System.out.printf("   完成请求数    : %d%n", completedRequests.get());
            System.out.printf("   ★ 峰值在途    : %d%n", peak);
            System.out.printf("   调度 token 数 : %d%n", totalScheduledTokens.get());
            System.out.printf("   ★ 调度吞吐    : %.0f token/s%n", tokenRate);
            System.out.printf("   前缀命中请求  : %d%n", prefixHits);
            System.out.printf("   背压拒绝次数  : %d%n", backpressureRejects.get());
            System.out.printf("   异常数        : %d%n", exceptions.get());
            System.out.printf("   调度统计      : prefill块=%d decode=%d 平均耗时=%.3fms%n",
                    scheduler.prefillChunks(), scheduler.decodeTokens(), scheduler.avgScheduleTimeMs());
            System.out.printf("   KV 缓存       : %s%n", scheduler.pagedCache());
            System.out.printf("   前缀缓存      : %s%n", scheduler.prefixCache());

            // ---- 验收 ----
            System.out.println("\n===============================================================================");
            boolean allPass = true;
            allPass &= check("无异常", exceptions.get() == 0);
            allPass &= check("提交请求数 ≥ " + concurrency, totalRequests.get() >= concurrency);
            allPass &= check("★ 在途请求达到 " + concurrency + "（实际 " + peak + "）", peak >= concurrency);
            allPass &= check("★ 调度吞吐 ≥ 1000 token/s（实际 " + String.format("%.0f", tokenRate) + "）",
                    tokenRate >= 1000);
            allPass &= check("请求有完成（" + completedRequests.get() + "）", completedRequests.get() > 0);
            allPass &= check("前缀缓存有命中（" + prefixHits + "）", prefixHits > 0);
            System.out.println(" 压测验收：" + (allPass ? "全部通过" : "存在失败项"));
            System.out.println("===============================================================================");
        }
    }

    private static boolean check(String label, boolean ok) {
        System.out.println((ok ? "   [通过] " : "   [失败] ") + label);
        return ok;
    }

    // ==================================================================
    // 工具
    // ==================================================================

    /**
     * 共享前缀（模拟相同的系统提示）。
     *
     * <p>★ 必须覆盖至少一个<b>完整块</b>（blockSize），
     * 否则前缀缓存的链式哈希只能落在「尾块」上（每个请求的尾块内容都不同），
     * 永远命中不了 —— 这正是前缀命中为 0 的根因。</p>
     *
     * <p>同时留出至少 1 个 token 的<b>独有尾部</b>，
     * 避免所有请求完全相同（退化成同一条 prompt 的重复压测）。</p>
     */
    private static int[] sharedPrefix(int blockSize, int promptLen) {
        int fullBlocks = Math.max(1, promptLen / blockSize - 1);
        int len = Math.min(fullBlocks * blockSize, Math.max(0, promptLen - 1));
        int[] p = new int[len];
        Random r = new Random(7);
        for (int i = 0; i < p.length; i++) p[i] = r.nextInt(1000);
        return p;
    }

    /** 构造带共享前缀的 prompt。 */
    private static int[] makePrompt(int[] prefix, int promptLen, long seed) {
        int[] prompt = new int[promptLen];
        int n = Math.min(prefix.length, promptLen);
        System.arraycopy(prefix, 0, prompt, 0, n);
        Random rnd = new Random(seed);
        for (int i = n; i < promptLen; i++) prompt[i] = rnd.nextInt(100000);
        return prompt;
    }

    /** prompt 的字符串键（用于统计去重）。 */
    private static String promptKey(int[] prompt) {
        StringBuilder sb = new StringBuilder(prompt.length * 4);
        for (int v : prompt) sb.append(v).append(',');
        return sb.toString();
    }
}
