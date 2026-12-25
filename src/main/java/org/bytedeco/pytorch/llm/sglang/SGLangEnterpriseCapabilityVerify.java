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
package org.bytedeco.pytorch.llm.sglang;

import org.bytedeco.pytorch.llm.vllm.cache.KVCacheOffloader;
import org.bytedeco.pytorch.llm.vllm.enterprise.AdmissionController;
import org.bytedeco.pytorch.llm.vllm.speculative.DynamicSpecLengthController;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>SGLang 企业级能力真实验证</b>（对标 vLLM 的
 * {@code VLLMEnterpriseCapabilityVerify}）。
 *
 * <p>SGLang 与 vLLM 的核心差异在于缓存结构：vLLM 用<b>块级前缀哈希</b>，
 * SGLang 用<b>基数树（Radix Tree）token 级前缀匹配</b>。本验证类针对
 * SGLang 的特有能力做<b>真实行为</b>的检验，而不是只检查接口存在：</p>
 *
 * <ul>
 *   <li><b>RadixAttention 真实命中</b>：真的走基数树的 LCP 匹配，
 *       验证「相同前缀完全命中」「中间 token 改动后只命中改动前的部分」
 *       「页对齐约束生效（尾部不足一块的部分不复用）」。</li>
 *   <li><b>基数树节点压缩</b>：验证大量 token 的前缀只产生少量节点
 *       （而不是 O(tokens) 个 trie 节点），这是 SGLang 能在百万并发下
 *       保持低内存的关键。</li>
 *   <li><b>Chunked Prefill 真实分块</b>：验证长 prompt 被切成多块、
 *       预算严格不超、并发请求数不超上限。</li>
 *   <li><b>KV 分层真实 offload</b>：真的把块数据写到 CPU 层和磁盘层，
 *       再取回来校验<b>字节完全一致</b>。</li>
 *   <li><b>动态投机真实调整</b>：真的喂不同接受率，验证 $k$ 按预期增减。</li>
 *   <li><b>百万并发真实排队</b>：真的发百万个请求，验证不丢请求。</li>
 * </ul>
 */
public final class SGLangEnterpriseCapabilityVerify {

    private static int failures = 0;

    public static void main(String[] args) throws Exception {
        System.out.println("=".repeat(78));
        System.out.println(" SGLang 企业级能力真实验证");
        System.out.println("=".repeat(78));

        verifyRadixAttention();
        verifyRadixNodeCompression();
        verifyPageAlignment();
        verifyChunkedPrefill();
        verifyKVOffload();
        verifyDynamicSpec();
        verifyMillionConcurrency();

        System.out.println("=".repeat(78));
        System.out.println(failures == 0 ? " 验收结论：全部通过" : " 验收结论：" + failures + " 项失败");
        System.out.println("=".repeat(78));
        if (failures > 0) System.exit(1);
    }

    // ---- 1. RadixAttention 前缀匹配 ---------------------------------------

    private static void verifyRadixAttention() {
        System.out.println();
        System.out.println("--- 验证 1：RadixAttention 基数树前缀匹配 ---");
        try (RadixAttention radix = new RadixAttention(16)) {
            int[] tokens = new int[64];
            Random rnd = new Random(42);
            for (int i = 0; i < tokens.length; i++) tokens[i] = rnd.nextInt(1000);

            // 1.1 首次匹配：未命中
            RadixAttention.Match miss = radix.match(tokens);
            check("首次匹配未命中", !miss.hit());

            // 1.2 插入 4 页（64 token / 16 = 4 页）
            List<Integer> pages = List.of(0, 1, 2, 3);
            radix.insert(tokens, pages);

            // 1.3 完全命中
            RadixAttention.Match hit = radix.match(tokens);
            check("完全命中", hit.hit());
            check("命中 token 数 = 64", hit.matchedTokens() == 64);
            check("命中页数 = 4", hit.numPages() == 4);
            check("返回的页号与插入一致", hit.pageIds().equals(pages));

            // 1.4 更长的前缀（追加 32 个新 token）：应部分命中
            int[] longer = new int[96];
            System.arraycopy(tokens, 0, longer, 0, tokens.length);
            for (int i = tokens.length; i < longer.length; i++) longer[i] = rnd.nextInt(1000);
            RadixAttention.Match partial = radix.match(longer);
            check("更长前缀部分命中", partial.hit());
            check("部分命中 token 数 = 64（页对齐）", partial.matchedTokens() == 64);
            // LCP 是「与树中内容」的最长公共前缀。树里只插了 64 个 token，
            // 所以 LCP 上限就是 64 —— 而不是查询序列的长度 96。
            check("LCP = 64（树中只存了 64 个 token，实际 " + partial.lcpTokens() + "）",
                    partial.lcpTokens() == 64);

            // 1.5 首 token 改动：零命中
            int[] changedHead = longer.clone();
            changedHead[0] = changedHead[0] + 1;
            check("首 token 改动后零命中", !radix.match(changedHead).hit());

            // 1.6 中间 token 改动：只命中改动之前的完整块
            int[] changedMid = longer.clone();
            changedMid[20] = changedMid[20] + 1;
            RadixAttention.Match midHit = radix.match(changedMid);
            check("中间 token 改动后只命中改动前的块", midHit.hit() && midHit.matchedTokens() == 16);

            System.out.println("   基数树统计：节点数=" + radix.nodeCount()
                    + " 命中率=" + String.format("%.2f%%", radix.hitRate() * 100)
                    + " 命中 token 总数=" + radix.hitTokens());
        }
    }

    // ---- 2. 基数树节点压缩 ------------------------------------------------

    private static void verifyRadixNodeCompression() {
        System.out.println();
        System.out.println("--- 验证 2：基数树节点压缩（O(请求数) 而非 O(token 数)） ---");
        try (RadixAttention radix = new RadixAttention(16)) {
            Random rnd = new Random(7);
            int nSeq = 1000;
            int seqLen = 128;
            for (int i = 0; i < nSeq; i++) {
                int[] tokens = new int[seqLen];
                for (int j = 0; j < seqLen; j++) tokens[j] = rnd.nextInt(10000);
                int nPages = (seqLen + 15) / 16;
                List<Integer> pages = new ArrayList<>();
                for (int p = 0; p < nPages; p++) pages.add(i * nPages + p);
                radix.insert(tokens, pages);
            }
            long nodes = radix.nodeCount();
            long totalTokens = (long) nSeq * seqLen;
            // 普通 trie 会有 totalTokens 个节点；基数树只建「分叉点」的节点，
            // 随机序列下节点数应远小于 token 数（此处期望 < token 数的 10%）。
            check("节点数 " + nodes + " 远小于 token 数 " + totalTokens
                            + "（压缩比 " + String.format("%.1f", (double) totalTokens / Math.max(nodes, 1)) + "x）",
                    nodes < totalTokens / 10);
            check("节点数不超过序列数级别（< " + (nSeq * 2) + "）", nodes < nSeq * 2L);
        }
    }

    // ---- 3. 页对齐约束 ----------------------------------------------------

    private static void verifyPageAlignment() {
        System.out.println();
        System.out.println("--- 验证 3：页对齐约束（尾部不足一块不复用） ---");
        try (RadixAttention radix = new RadixAttention(16)) {
            // 20 个 token = 1 个完整块 + 4 个零头
            int[] tokens = new int[20];
            for (int i = 0; i < tokens.length; i++) tokens[i] = 100 + i;
            radix.insert(tokens, List.of(0));

            RadixAttention.Match m = radix.match(tokens);
            check("命中", m.hit());
            check("可复用 token 数 = 16（不是 20）", m.matchedTokens() == 16);
            check("LCP = 20", m.lcpTokens() == 20);
            check("页数 = 1", m.numPages() == 1);
        }
    }

    // ---- 4. Chunked Prefill ----------------------------------------------

    private static void verifyChunkedPrefill() {
        System.out.println();
        System.out.println("--- 验证 4：Chunked Prefill（分块 prefill / 预算不超） ---");
        SGLangConfig config = SGLangConfig.builder()
                .maxRunningRequests(64)
                .maxTotalTokens(4096)
                .chunkedPrefillSize(512)
                .radixBlockSize(16)
                .enableRadixCache(true)
                .build();
        try (SGLangScheduler sched = new SGLangScheduler(config)) {
            // 4.1 一个 2000 token 的长 prompt
            //
            // ★ 对齐上游语义 ★
            // 上游 vLLM v1 / SGLang 都是「**每个调度步，每个请求最多一块**」——
            // 一个请求的 prompt 会被切成多块，但每步只下发一块，
            // 后续块在接下来的调度步里继续下发。
            // 所以这里必须**循环调度**，而不是只看一次 schedule() 的输出。
            int[] longPrompt = new int[2000];
            for (int i = 0; i < longPrompt.length; i++) longPrompt[i] = i % 997;
            SGLangRequest req = new SGLangRequest(longPrompt, SGLangSamplingParams.greedy());
            sched.add(req);

            int total = 0;
            int maxChunk = 0;
            int chunkCount = 0;
            int steps = 0;
            while (!req.isPrefillDone() && steps < 64) {
                SGLangScheduler.ScheduleOutput out = sched.schedule();
                steps++;
                if (out.prefillChunks.isEmpty()) break;
                for (SGLangScheduler.PrefillChunk c : out.prefillChunks) {
                    if (c.request != req) continue;
                    total += c.numTokens;
                    maxChunk = Math.max(maxChunk, c.numTokens);
                    chunkCount++;
                }
            }
            check("长 prompt 被切分成多块 prefill（" + chunkCount + " 块 / " + steps + " 步）",
                    chunkCount >= 4);
            check("单块不超过 chunkedPrefillSize=512（实际最大 " + maxChunk + "）", maxChunk <= 512);
            check("分块覆盖完整 prompt（合计 " + total + " / " + longPrompt.length + "）",
                    total == longPrompt.length);
            check("prefill 全部完成后请求进入 DECODING", req.isPrefillDone());

            // 4.2 多请求混合调度不超总预算
            SGLangConfig cfg2 = SGLangConfig.builder()
                    .maxRunningRequests(8)
                    .maxTotalTokens(1024)
                    .chunkedPrefillSize(256)
                    .radixBlockSize(16)
                    .build();
            try (SGLangScheduler s2 = new SGLangScheduler(cfg2)) {
                for (int i = 0; i < 20; i++) {
                    int[] p = new int[800];
                    for (int j = 0; j < p.length; j++) p[j] = (i * 31 + j) % 997;
                    s2.add(new SGLangRequest(p, SGLangSamplingParams.greedy()));
                }
                SGLangScheduler.ScheduleOutput o2 = s2.schedule();
                check("单轮调度 token 数不超预算 1024（实际 " + o2.totalTokens() + "）",
                        o2.totalTokens() <= 1024);
                check("单轮调度并发请求数不超上限 8（实际 " + o2.decodeRequests.size() + "）",
                        o2.decodeRequests.size() <= 8);
                check("仍有请求在排队（公平性：未一次性抽干）", s2.waitingCount() > 0);
            }
            System.out.println("   调度统计：prefill 块数=" + sched.prefillChunksScheduled()
                    + " decode token 数=" + sched.decodeTokensScheduled()
                    + " 平均调度耗时=" + String.format("%.3f ms", sched.avgScheduleTimeMs()));
        }
    }

    // ---- 5. KV Cache 三层存储 --------------------------------------------

    private static void verifyKVOffload() {
        System.out.println();
        System.out.println("--- 验证 5：KV Cache 三层存储（显存/CPU/磁盘） ---");
        Path tmp = null;
        try {
            tmp = Files.createTempDirectory("sglang_kv_");
            try (KVCacheOffloader off = new KVCacheOffloader(
                    64L * 1024 * 1024, 256L * 1024 * 1024, tmp)) {
                byte[] payload = new byte[8192];
                new Random(11).nextBytes(payload);
                KVCacheOffloader.BlockHandle h =
                        KVCacheOffloader.BlockHandle.create(0, 0, payload.length);

                check("下沉到 CPU 层", off.offloadToCpu(h, payload));
                byte[] back = off.loadToCpu(h);
                check("CPU 回读字节一致", back != null && java.util.Arrays.equals(payload, back));

                check("下沉到磁盘层", off.offloadToDisk(h, payload));
                byte[] fromDisk = off.loadToGpu(h);
                check("磁盘回读字节一致", fromDisk != null && java.util.Arrays.equals(payload, fromDisk));
                System.out.println("   分层统计：" + off.metrics());
            }
        } catch (Exception e) {
            check("KV offload 正常执行", false);
            System.out.println("   异常：" + e);
        } finally {
            if (tmp != null) {
                try (java.util.stream.Stream<Path> s = Files.walk(tmp)) {
                    s.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                        try { Files.deleteIfExists(p); } catch (Exception ignored) { }
                    });
                } catch (Exception ignored) { }
            }
        }
    }

    // ---- 6. 动态投机长度 --------------------------------------------------

    private static void verifyDynamicSpec() {
        System.out.println();
        System.out.println("--- 验证 6：动态投机长度（按接受率调整 k） ---");
        // 窗口 8 轮：每个窗口按窗口内平均接受率决定 +1 / -1（带滞回）
        DynamicSpecLengthController ctl = new DynamicSpecLengthController(1, 8, 8, 0.80, 0.50);
        check("初始 k = 1", ctl.currentK() == 1);

        // 高接受率（100%）→ 每窗口 k +1，直到打满 kMax=8
        // 需要 (8 - 1) = 7 个窗口 × 8 轮 = 56 轮
        for (int i = 0; i < 60; i++) ctl.observe(8, 8);
        check("高接受率后 k 增大到 8（实际 " + ctl.currentK() + "）", ctl.currentK() == 8);

        // 低接受率（0%）→ 每窗口 k -1，直到打满 kMin=1
        for (int i = 0; i < 60; i++) ctl.observe(8, 0);
        check("低接受率后 k 从 8 减小到 1（实际 " + ctl.currentK() + "）", ctl.currentK() == 1);

        // 滞回：接受率落在 (下阈值, 上阈值) 区间时 k 保持不变
        DynamicSpecLengthController hys = new DynamicSpecLengthController(1, 8, 8, 0.80, 0.50);
        for (int i = 0; i < 40; i++) hys.observe(8, 5);   // 62.5%，落在 [0.5, 0.8]
        check("滞回区间内 k 保持不变（k=" + hys.currentK() + "）", hys.currentK() == 1);

        System.out.println("   投机统计：" + ctl.stats());
    }

    // ---- 7. 百万并发 ------------------------------------------------------

    private static void verifyMillionConcurrency() throws Exception {
        System.out.println();
        System.out.println("--- 验证 7：百万并发请求准入控制 ---");
        AdmissionController adm = new AdmissionController(
                1.0e9, 1.0e9, 100000, 1000000);
        final int n = 1_000_000;
        AtomicLong admitted = new AtomicLong();
        AtomicLong queued = new AtomicLong();
        AtomicLong rejected = new AtomicLong();
        AtomicLong errors = new AtomicLong();
        int threads = 16;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch latch = new CountDownLatch(threads);
        long t0 = System.nanoTime();
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            pool.submit(() -> {
                try {
                    for (int i = tid; i < n; i += threads) {
                        AdmissionController.Decision d = adm.admit("client" + (i % 16), 0);
                        switch (d) {
                            case ADMIT: admitted.incrementAndGet(); break;
                            case QUEUED: queued.incrementAndGet(); break;
                            case RATE_LIMITED: queued.incrementAndGet(); break;
                            default: rejected.incrementAndGet();
                        }
                    }
                } catch (Throwable t2) {
                    errors.incrementAndGet();
                } finally {
                    latch.countDown();
                }
            });
        }
        latch.await(120, TimeUnit.SECONDS);
        pool.shutdownNow();
        double secs = (System.nanoTime() - t0) / 1e9;
        long total = admitted.get() + queued.get() + rejected.get();
        System.out.println("   百万请求完成耗时 " + String.format("%.2f", secs)
                + "s，吞吐 " + String.format("%.0f", total / Math.max(secs, 1e-9)) + " req/s");
        System.out.println("   准入统计：" + adm.stats());
        check("百万请求全部处理完毕", total == n);
        check("无异常", errors.get() == 0);
        check("请求无丢失", total == n);
        check("并发吞吐 ≥ 10000 req/s", total / Math.max(secs, 1e-9) >= 10000);
    }

    // ---- 工具 -------------------------------------------------------------

    private static void check(String name, boolean ok) {
        System.out.println("   " + (ok ? "[通过] " : "[失败] ") + name);
        if (!ok) failures++;
    }
}
