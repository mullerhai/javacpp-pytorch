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

import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.vllm.cache.KVCacheCoordinator;
import org.bytedeco.pytorch.llm.vllm.cache.KVCacheMetricsCollector;
import org.bytedeco.pytorch.llm.vllm.cache.KVCacheOffloader;
import org.bytedeco.pytorch.llm.vllm.scheduler.RequestQueue;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;
import org.bytedeco.pytorch.llm.vllm.scheduler.SchedulerOutput;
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
 * <b>vLLM 企业级能力真实验证</b>。
 *
 * <p>与 {@link VLLMEnterpriseBenchmark} 的区别：那个测的是「并发控制面」
 * （限流、准入、排队）的吞吐，这个测的是<b>数据面</b>的真实行为：</p>
 *
 * <ul>
 *   <li><b>前缀缓存真实命中</b>：真的走 {@link BlockPool#lookup} 的链式哈希，
 *       验证相同前缀能命中、修改中间 token 不能命中（防「部分匹配误复用」）。</li>
 *   <li><b>KV 分层真实 offload</b>：真的把块数据写到 CPU 层和磁盘层，
 *       再取回来校验<b>字节完全一致</b>。</li>
 *   <li><b>动态投机真实调整</b>：真的喂不同接受率，验证 $k$ 按预期增减。</li>
 *   <li><b>百万并发真实排队</b>：真的发百万个请求，验证不丢请求。</li>
 * </ul>
 */
public final class VLLMEnterpriseCapabilityVerify {

    private static int failures = 0;

    public static void main(String[] args) throws Exception {
        System.out.println("=".repeat(78));
        System.out.println(" vLLM 企业级能力真实验证");
        System.out.println("=".repeat(78));

        verifyPrefixCache();
        verifyKVOffload();
        verifyDynamicSpec();
        verifyMillionConcurrency();
        verifyRequestQueue();
        verifyCacheAwareReorder();
        verifyLongPrefillThreshold();
        verifyKVCacheMetrics();
        verifyBlockEventsAndLookahead();
        verifyKVCacheCoordinator();

        System.out.println("=".repeat(78));
        System.out.println(failures == 0 ? " 验收结论：全部通过" : " 验收结论：" + failures + " 项失败");
        System.out.println("=".repeat(78));
        if (failures > 0) System.exit(1);
    }

    // ---- 1. 前缀缓存 ------------------------------------------------------

    private static void verifyPrefixCache() {
        System.out.println();
        System.out.println("--- 验证 1：前缀缓存（链式哈希 / 命中 / 防误复用） ---");
        try (BlockPool pool = new BlockPool(256, 16, 0)) {
            int[] tokens = new int[64];
            Random rnd = new Random(42);
            for (int i = 0; i < tokens.length; i++) tokens[i] = rnd.nextInt(1000);

            // 1.1 首次查询：未命中
            BlockPool.CacheHit miss = pool.lookup(0L, tokens);
            check("首次查询未命中", miss.blocks.isEmpty());

            // 1.2 分配块并缓存
            int nBlocks = (tokens.length + pool.blockSize() - 1) / pool.blockSize();
            List<BlockPool.KVCacheBlock> blocks = pool.getNewBlocks(nBlocks);
            check("分配块成功", blocks.size() == nBlocks);
            pool.cacheFullBlocks(blocks, 0L, tokens);
            check("已缓存块数 = " + nBlocks, pool.numCachedBlocks() == nBlocks);

            // 1.3 再次查询：完全命中
            BlockPool.CacheHit hit = pool.lookup(0L, tokens);
            check("相同前缀完全命中", hit.blocks.size() == nBlocks);
            check("命中 token 数 = " + tokens.length, hit.numTokens == tokens.length);
            check("完全命中（非部分）", hit.isFull());

            // 1.4 更长的前缀：命中已有的 + 新增部分
            int[] longer = new int[tokens.length + 32];
            System.arraycopy(tokens, 0, longer, 0, tokens.length);
            for (int i = tokens.length; i < longer.length; i++) longer[i] = 9999 + i;
            BlockPool.CacheHit partial = pool.lookup(0L, longer);
            check("更长前缀部分命中 " + partial.blocks.size() + " 块",
                    partial.blocks.size() == nBlocks && !partial.isFull());

            // 1.5 ★ 关键安全属性：改动第 0 个 token → 整条链失效，零命中 ★
            // 链式哈希的性质：只要第一块变了，后面所有块的哈希都会变。
            // 这保证「完全命中」绝不会返回错误的 KV。
            int[] corruptedHead = tokens.clone();
            corruptedHead[0] = corruptedHead[0] + 1;
            BlockPool.CacheHit bad = pool.lookup(0L, corruptedHead);
            check("首 token 改动后零命中（防误复用）", bad.blocks.isEmpty());

            // 1.5b 改动中间 token → 只能命中「改动点之前」的完整块，
            //      改动点所在块及之后必须失效（这是链式哈希的正确语义）。
            int[] corruptedMid = tokens.clone();
            corruptedMid[20] = corruptedMid[20] + 1;
            BlockPool.CacheHit mid = pool.lookup(0L, corruptedMid);
            check("中间 token 改动后仅命中改动前的块（"
                    + mid.blocks.size() + " 块，属正确语义）",
                    mid.blocks.size() == 1 && mid.numTokens == 16);

            // 1.5c 关键：命中部分的 token 数必须精确，不能多算
            check("部分命中的 token 数精确（" + mid.numTokens + "）",
                    mid.numTokens == 16);

            // 1.6 前缀部分相同但更短：应命中
            int[] shorter = new int[32];
            System.arraycopy(tokens, 0, shorter, 0, 32);
            BlockPool.CacheHit sh = pool.lookup(0L, shorter);
            check("相同前缀的短版本命中 " + sh.blocks.size() + " 块", sh.blocks.size() == 2);

            // 1.7 释放后 LRU 回收
            pool.freeBlocks(blocks);
            System.out.println("   块池统计：" + pool.metrics());
        }
    }

    // ---- 2. KV 分层 offload ------------------------------------------------

    private static void verifyKVOffload() throws Exception {
        System.out.println();
        System.out.println("--- 验证 2：KV Cache 三层存储（显存/CPU/磁盘） ---");
        Path diskDir = Path.of(System.getProperty("java.io.tmpdir"),
                "kv_offload_verify_" + System.nanoTime());
        try (KVCacheOffloader off = new KVCacheOffloader(16 * 1024 * 1024,
                64 * 1024 * 1024, diskDir)) {

            byte[] data = new byte[4096];
            new Random(7).nextBytes(data);

            // 2.1 GPU → CPU
            KVCacheOffloader.BlockHandle h = KVCacheOffloader.BlockHandle.create(
                    0, 0, data.length);
            check("下沉到 CPU 层", off.offloadToCpu(h, data));
            check("层级已变为 CPU", h.tier() == KVCacheOffloader.Tier.CPU);

            // 2.2 CPU → GPU 回读，字节一致
            byte[] back = off.loadToGpu(h);
            check("CPU 回读字节一致", back != null && java.util.Arrays.equals(data, back));
            check("层级已变回 GPU", h.tier() == KVCacheOffloader.Tier.GPU);

            // 2.3 CPU → 磁盘
            check("下沉到磁盘层", off.offloadToDisk(h, data));
            check("层级已变为 DISK", h.tier() == KVCacheOffloader.Tier.DISK);

            // 2.4 磁盘 → GPU 回读，字节一致
            byte[] back2 = off.loadToGpu(h);
            check("磁盘回读字节一致", back2 != null && java.util.Arrays.equals(data, back2));
            check("层级已变回 GPU", h.tier() == KVCacheOffloader.Tier.GPU);

            // 2.5 磁盘 → CPU 回读
            byte[] back3 = off.loadToCpu(h);
            check("磁盘→CPU 字节一致", back3 != null && java.util.Arrays.equals(data, back3));
            check("层级已变为 CPU", h.tier() == KVCacheOffloader.Tier.CPU);

            System.out.println("   分层统计：" + off.metrics());

            // 2.6 磁盘文件确实存在
            long files = Files.list(diskDir).count();
            check("磁盘层文件已落盘（" + files + " 个）", files >= 1);
        } finally {
            if (Files.exists(diskDir)) {
                try (java.util.stream.Stream<Path> s = Files.list(diskDir)) {
                    s.forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) { } });
                }
                Files.deleteIfExists(diskDir);
            }
        }
    }

    // ---- 3. 动态投机解码 ---------------------------------------------------

    private static void verifyDynamicSpec() {
        System.out.println();
        System.out.println("--- 验证 3：动态投机长度（按接受率调整 k） ---");
        DynamicSpecLengthController c = new DynamicSpecLengthController(1, 8, 8, 0.80, 0.50);
        check("初始 k = " + c.currentK(), c.currentK() == 1);

        // 高接受率 → k 增大
        for (int i = 0; i < 200; i++) c.observe(8, 8);
        check("高接受率后 k 增大到 " + c.currentK(), c.currentK() > 1);

        // 低接受率 → k 减小
        int kBefore = c.currentK();
        for (int i = 0; i < 500; i++) c.observe(8, 0);
        check("低接受率后 k 从 " + kBefore + " 减小到 " + c.currentK(),
                c.currentK() < kBefore);

        // 滞回：接受率在中间区间时保持不变
        DynamicSpecLengthController h = new DynamicSpecLengthController(1, 8, 8, 0.80, 0.50);
        for (int i = 0; i < 50; i++) h.observe(8, 5);   // 62.5%，在 [0.5, 0.8] 区间
        check("滞回区间内 k 保持不变（k=" + h.currentK() + "）", h.currentK() == 1);

        System.out.println("   投机统计：" + h.stats());
    }

    // ---- 4. 百万并发 -------------------------------------------------------

    private static void verifyMillionConcurrency() throws Exception {
        System.out.println();
        System.out.println("--- 验证 4：百万并发请求准入控制 ---");
        final int n = 1_000_000;
        AdmissionController ac = new AdmissionController(1e9, 1e9, 100000, 2000000);
        AtomicLong admit = new AtomicLong();
        AtomicLong queued = new AtomicLong();
        AtomicLong other = new AtomicLong();
        AtomicLong errors = new AtomicLong();

        int threads = 64;
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        CountDownLatch gate = new CountDownLatch(1);
        CountDownLatch done = new CountDownLatch(n);

        long t0 = System.currentTimeMillis();
        for (int i = 0; i < n; i++) {
            final int idx = i;
            ex.submit(() -> {
                try {
                    gate.await();
                    switch (ac.admit("c" + (idx & 15), 0)) {
                        case ADMIT: admit.incrementAndGet(); break;
                        case QUEUED: queued.incrementAndGet(); break;
                        default: other.incrementAndGet(); break;
                    }
                } catch (Throwable t) {
                    errors.incrementAndGet();
                } finally {
                    done.countDown();
                }
            });
        }
        gate.countDown();
        boolean ok = done.await(300, TimeUnit.SECONDS);
        long t1 = System.currentTimeMillis();
        ex.shutdown();

        double qps = n / ((t1 - t0) / 1000.0);
        System.out.printf("   百万请求完成耗时 %.2fs，吞吐 %.0f req/s%n",
                (t1 - t0) / 1000.0, qps);
        System.out.println("   准入统计：" + ac.stats());
        check("百万请求全部处理完毕", ok);
        check("无异常", errors.get() == 0);
        check("请求无丢失（准入+排队+其它 = 百万）",
                admit.get() + queued.get() + other.get() == n);
        check("并发吞吐 ≥ 10000 req/s", qps >= 10000);
    }

    // ---- 5. 请求队列（FCFS / 优先级）-------------------------------------

    private static void verifyRequestQueue() {
        System.out.println();
        System.out.println("--- 验证 5：请求队列（FCFS / 优先级 / 批量移除） ---");

        // 5.1 FCFS：先来先服务
        RequestQueue fcfs = RequestQueue.create(false);
        Sequence[] made = new Sequence[5];
        for (int i = 0; i < made.length; i++) {
            made[i] = new Sequence(new int[]{i, i + 1}, SamplingParams.builder().maxTokens(4).build());
            fcfs.addRequest(made[i]);
        }
        check("FCFS 队列长度 = 5", fcfs.size() == 5);
        check("FCFS 队首 = 第一个入队的请求", fcfs.peekRequest() == made[0]);
        check("FCFS 出队顺序 = 入队顺序",
                fcfs.popRequest() == made[0] && fcfs.popRequest() == made[1]);

        // 5.2 优先级队列：priority 小的先服务，同 priority 按到达时间
        RequestQueue pri = RequestQueue.create(true);
        Sequence lowPrio = new Sequence(new int[]{1}, SamplingParams.builder().maxTokens(4).build());
        Sequence highPrio = new Sequence(new int[]{2}, SamplingParams.builder().maxTokens(4).build());
        Sequence normal = new Sequence(new int[]{3}, SamplingParams.builder().maxTokens(4).build());
        RequestQueue.setPriority(lowPrio, 10);
        RequestQueue.setPriority(highPrio, -5);
        RequestQueue.setPriority(normal, 0);
        pri.addRequest(lowPrio);
        pri.addRequest(normal);
        pri.addRequest(highPrio);
        check("优先级队列长度 = 3", pri.size() == 3);
        check("优先级 -5 最先出队", pri.popRequest() == highPrio);
        check("优先级 0 次之", pri.popRequest() == normal);
        check("优先级 10 最后", pri.popRequest() == lowPrio);

        // 5.3 批量移除
        RequestQueue q = RequestQueue.create(false);
        List<Sequence> all = new ArrayList<>();
        for (int i = 0; i < 6; i++) {
            Sequence s = new Sequence(new int[]{i}, SamplingParams.builder().maxTokens(4).build());
            all.add(s);
            q.addRequest(s);
        }
        q.removeRequests(List.of(all.get(1), all.get(3)));
        check("批量移除 2 条后长度 = 4", q.size() == 4);
        check("被移除的请求不再出现", !q.snapshot().contains(all.get(1))
                && !q.snapshot().contains(all.get(3)));

        // 5.4 prepend 保持相对顺序
        RequestQueue q2 = RequestQueue.create(false);
        List<Sequence> batch = new ArrayList<>();
        for (int i = 0; i < 3; i++) {
            Sequence s = new Sequence(new int[]{100 + i}, SamplingParams.builder().maxTokens(4).build());
            batch.add(s);
        }
        q2.prependRequests(batch);
        check("批量置顶保持相对顺序",
                q2.peekRequest() == batch.get(0) && q2.snapshot().get(1) == batch.get(1));
    }

    // ---- 6. 前缀缓存感知的队列重排 ----------------------------------------

    private static void verifyCacheAwareReorder() {
        System.out.println();
        System.out.println("--- 验证 6：前缀缓存感知的等待队列重排（窗口式） ---");

        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(1)                 // 每步只调度 1 个 → 其余留在 waiting
                .maxNumBatchedTokens(256)
                .chunkedPrefillSize(64)
                .cacheAwareWindow(4)
                .cacheAwareThreshold(0.0)
                .build();

        // 前缀缓存查询：token[0] == 42 的请求有 32 个 token 被缓存
        Scheduler scheduler = new Scheduler(cfg);
        scheduler.setPrefixCacheLookup(prompt -> prompt.length > 0 && prompt[0] == 42 ? 32 : 0);
        scheduler.setKvUsageProvider(() -> 0.9);

        // 窗口内 4 个：3 个未命中（64 token 全量 prefill）+ 1 个命中（前 32 个复用）
        for (int i = 0; i < 3; i++) {
            int[] p = new int[64];
            p[0] = 1;
            scheduler.add(new Sequence(p, SamplingParams.builder().maxTokens(4).build()));
        }
        int[] cp = new int[64];
        cp[0] = 42;
        Sequence cached = new Sequence(cp, SamplingParams.builder().maxTokens(4).build());
        scheduler.add(cached);

        // 触发一轮调度（重排在调度前发生）
        scheduler.schedule();

        List<Sequence> waiting = scheduler.waiting();
        check("缓存感知重排已触发", scheduler.cacheAwareReorders() > 0);
        // 重排把「命中前缀」的请求挪到队首 → 它被第一个调度（进入 running），
        // 其它 3 个未命中请求仍留在 waiting 队列里。
        check("命中前缀的请求被优先调度（进入 running）",
                scheduler.running().contains(cached));
        check("未命中前缀的请求仍在排队",
                waiting.size() == 3 && !waiting.contains(cached));
        check("命中前缀的请求复用了 32 个 token（实际 "
                        + cached.prefixHitTokens() + "）",
                cached.prefixHitTokens() == 32);
        check("命中前缀的请求剩余 prefill 工作量更少（实际 "
                        + cached.numUncomputedTokens() + "，未命中的是 64）",
                cached.numUncomputedTokens() == 32);

        // 窗口外的请求不受影响
        EngineConfig cfg2 = cfg.toBuilder().cacheAwareWindow(2).build();
        Scheduler s2 = new Scheduler(cfg2);
        s2.setPrefixCacheLookup(prompt -> prompt.length > 0 && prompt[0] == 42 ? 32 : 0);
        s2.setKvUsageProvider(() -> 0.9);
        for (int i = 0; i < 3; i++) {
            int[] p = new int[64];
            p[0] = 1;
            s2.add(new Sequence(p, SamplingParams.builder().maxTokens(4).build()));
        }
        int[] cp2 = new int[64];
        cp2[0] = 42;
        Sequence cached2 = new Sequence(cp2, SamplingParams.builder().maxTokens(4).build());
        s2.add(cached2);
        s2.schedule();
        // 窗口只有 2 条 → 命中请求在窗口外 → 不会被优先调度
        check("窗口外的请求不被优先调度（命中请求仍在排队）",
                !s2.running().contains(cached2) && s2.waiting().contains(cached2));
    }

    // ---- 7. 长 prefill 阈值 ------------------------------------------------

    private static void verifyLongPrefillThreshold() {
        System.out.println();
        System.out.println("--- 验证 7：长 prefill 阈值（长请求不让短请求饿死） ---");

        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(8)
                .maxNumBatchedTokens(1024)
                .chunkedPrefillSize(1024)
                .longPrefillTokenThreshold(256)
                .build();

        Scheduler s = new Scheduler(cfg);
        // 一个 2000 token 的长请求
        int[] longPrompt = new int[2000];
        s.add(new Sequence(longPrompt, SamplingParams.builder().maxTokens(4).build()));
        // 一个 32 token 的短请求
        s.add(new Sequence(new int[32], SamplingParams.builder().maxTokens(4).build()));

        SchedulerOutput out = s.schedule();
        check("长请求让出预算（触发长 prefill 阈值）", s.longPrefillDeferrals() > 0);
        boolean shortScheduled = false;
        for (Sequence q : out.prefillSeqs) {
            if (q.promptLen() == 32) shortScheduled = true;
        }
        check("短请求被优先调度", shortScheduled);

        // 只有长请求时：允许它用完整个预算（否则永远推不动）
        Scheduler s2 = new Scheduler(cfg);
        s2.add(new Sequence(new int[2000], SamplingParams.builder().maxTokens(4).build()));
        SchedulerOutput out2 = s2.schedule();
        check("队列里没有别人时，长请求独占预算（不让出）",
                !out2.prefillSeqs.isEmpty() && s2.longPrefillDeferrals() == 0);
    }

    // ---- 8. KV Cache 驻留指标 ---------------------------------------------

    private static void verifyKVCacheMetrics() {
        System.out.println();
        System.out.println("--- 验证 8：KV Cache 驻留指标（块生命周期 / 驱逐事件） ---");

        KVCacheMetricsCollector c = new KVCacheMetricsCollector(1.0);   // 全采样
        c.onBlockAllocated(7);
        c.onBlockAccessed(7);
        c.onBlockAccessed(7);
        c.onBlockAccessed(7);
        check("分配后跟踪块数 = 1", c.trackedBlocks() == 1);
        c.onBlockEvicted(7);
        check("驱逐后跟踪块数 = 0", c.trackedBlocks() == 0);

        List<KVCacheMetricsCollector.KVCacheEvictionEvent> evs = c.drainEvents();
        check("产生 1 条驱逐事件", evs.size() == 1);
        if (!evs.isEmpty()) {
            KVCacheMetricsCollector.KVCacheEvictionEvent e = evs.get(0);
            check("驱逐事件含块 id", e.blockId == 7);
            check("驱逐事件含生命周期（>= 0）", e.lifetimeSeconds >= 0);
            check("驱逐事件含空闲时长（>= 0）", e.idleSeconds >= 0);
            check("驱逐事件含复用间隔（访问 3 次 → 2 个间隔）",
                    e.reuseGapsSeconds.length == 2);
        }
        check("事件取出后被清空", c.drainEvents().isEmpty());

        // 采样率：低采样率下大部分块不被跟踪
        KVCacheMetricsCollector sparse = new KVCacheMetricsCollector(0.01);
        for (int i = 0; i < 1000; i++) sparse.onBlockAllocated(i);
        check("采样率 1% 时跟踪块数远小于 1000（实际 " + sparse.trackedBlocks() + "）",
                sparse.trackedBlocks() < 100);
    }

    // ---- 9. 块事件 + 前瞻令牌 ---------------------------------------------

    private static void verifyBlockEventsAndLookahead() {
        System.out.println();
        System.out.println("--- 验证 9：块事件流 / 投机前瞻令牌 ---");
        try (BlockPool pool = new BlockPool(64, 16, 0)) {
            int[] tokens = new int[40];
            for (int i = 0; i < tokens.length; i++) tokens[i] = i;

            List<BlockPool.KVCacheBlock> blocks = pool.getNewBlocks(2);
            pool.cacheFullBlocks(blocks, 0L, tokens);
            List<BlockPool.BlockEvent> events = pool.takeEvents();
            check("分配 + 缓存产生块事件（实际 " + events.size() + "）", events.size() >= 4);

            boolean hasAlloc = false, hasCached = false;
            for (BlockPool.BlockEvent e : events) {
                if (e.type == BlockPool.BlockEventType.ALLOCATED) hasAlloc = true;
                if (e.type == BlockPool.BlockEventType.CACHED) hasCached = true;
            }
            check("事件含 ALLOCATED", hasAlloc);
            check("事件含 CACHED", hasCached);
            check("事件取出后被清空", pool.takeEvents().isEmpty());

            // 前瞻令牌：块末尾之后的 token
            int[] la = BlockPool.getLookaheadTokenIds(tokens, 32, 4);
            check("前瞻令牌数 = 4", la.length == 4);
            check("前瞻令牌内容正确（token[32..35]）",
                    la[0] == 32 && la[3] == 35);

            // 带前瞻的哈希：不同前瞻内容 → 不同哈希（不能错误命中同一份 KV）
            long h1 = BlockPool.hashBlockWithLookahead(0L, tokens, 0, 16, new int[]{1, 2});
            long h2 = BlockPool.hashBlockWithLookahead(0L, tokens, 0, 16, new int[]{1, 3});
            check("前瞻内容不同 → 哈希不同", h1 != h2);
            long h3 = BlockPool.hashBlockWithLookahead(0L, tokens, 0, 16, new int[]{1, 2});
            check("前瞻内容相同 → 哈希相同", h1 == h3);
        }
    }

    // ---- 10. 多类型 KV Cache 协调（混合注意力）-----------------------------

    private static void verifyKVCacheCoordinator() {
        System.out.println();
        System.out.println("--- 验证 10：多类型 KV Cache 协调（全注意力 + 滑动窗口） ---");
        try (KVCacheCoordinator coord = new KVCacheCoordinator(16)) {
            KVCacheCoordinator.SingleTypeKVCacheManager full = coord.addFullAttentionGroup();
            KVCacheCoordinator.SingleTypeKVCacheManager sw = coord.addSlidingWindowGroup(256);
            check("协调器含 2 个组", coord.managers().size() == 2);
            check("组 0 = 全注意力", full.type() == KVCacheCoordinator.GroupType.FULL_ATTENTION);
            check("组 1 = 滑动窗口", sw.type() == KVCacheCoordinator.GroupType.SLIDING_WINDOW);

            // 滑动窗口命中需要连续块数 = cdiv(W-1, blockSize)
            // W=256, blockSize=16 → cdiv(255,16) = 16
            check("滑动窗口命中需 16 个连续块（实际 " + sw.contiguousBlocksForHit() + "）",
                    sw.contiguousBlocksForHit() == 16);
            check("全注意力组不需要连续块约束",
                    full.contiguousBlocksForHit() == Integer.MAX_VALUE);

            // 公共命中长度取各组最小值
            check("公共命中取各组最小值（128 vs 256 → 128）",
                    coord.longestCommonCacheHit(List.of(128, 256)) == 128);
            check("公共命中取各组最小值（256 vs 128 → 128）",
                    coord.longestCommonCacheHit(List.of(256, 128)) == 128);
            check("公共命中（0 vs 128 → 0）",
                    coord.longestCommonCacheHit(List.of(0, 128)) == 0);
            check("无组时公共命中 = 0",
                    coord.longestCommonCacheHit(List.of()) == 0);

            // 跳过（可释放）的 token 数
            // 已算 1000 token，窗口 256 → 只保留最近 256 → 可跳过 744
            check("滑动窗口可跳过 744 个 token（实际 "
                            + KVCacheCoordinator.skippedTokens(1000, 256) + "）",
                    KVCacheCoordinator.skippedTokens(1000, 256) == 744);
            check("未超窗口时可跳过 0 个 token",
                    KVCacheCoordinator.skippedTokens(100, 256) == 0);
            check("静态方法与实例方法一致",
                    sw.skippedTokens(1000) == KVCacheCoordinator.skippedTokens(1000, 256));
        }
    }

    private static void check(String name, boolean ok) {        if (!ok) failures++;
        System.out.printf("   [%s] %s%n", ok ? "通过" : "失败", name);
    }
}
