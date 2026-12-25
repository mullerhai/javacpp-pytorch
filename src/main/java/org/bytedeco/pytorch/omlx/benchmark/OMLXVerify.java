/*
 * oMLX 1:1 企业级复刻 —— 正确性验证。
 *
 * 验证 Java 侧复刻与上游 omlx（Python + MLX）语义的一致性：
 * <ol>
 *   <li>块哈希：与 Python 的 {@code compute_block_hash} 逐字节一致；</li>
 *   <li>分页缓存：分配 / 引用计数 / LRU 驱逐 / 前缀复用；</li>
 *   <li>前缀缓存：fetch / store / 精确前缀；</li>
 *   <li>调度器：准入 / chunked prefill / decode 推进 / 背压；</li>
 *   <li>投机解码：接受率与重采样。</li>
 * </ol>
 */
package org.bytedeco.pytorch.omlx.benchmark;

import org.bytedeco.pytorch.omlx.OMLXConfig;
import org.bytedeco.pytorch.omlx.OMLXOverloadedException;
import org.bytedeco.pytorch.omlx.OMLXRequest;
import org.bytedeco.pytorch.omlx.OMLXSamplingParams;
import org.bytedeco.pytorch.omlx.OMLXScheduler;
import org.bytedeco.pytorch.omlx.cache.OMLXBlockAwarePrefixCache;
import org.bytedeco.pytorch.omlx.cache.OMLXBlockHash;
import org.bytedeco.pytorch.omlx.cache.OMLXCacheBlock;
import org.bytedeco.pytorch.omlx.cache.OMLXFreeBlockQueue;
import org.bytedeco.pytorch.omlx.cache.OMLXPagedCacheManager;
import org.bytedeco.pytorch.omlx.speculative.OMLXSpeculativeDecoder;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;

/**
 * oMLX 复刻正确性验证。
 *
 * <p>所有断言失败会抛异常并以非 0 退出码结束。</p>
 */
public final class OMLXVerify {

    private static int passed;
    private static int failed;

    public static void main(String[] args) {
        System.out.println("=".repeat(78));
        System.out.println(" oMLX 1:1 复刻正确性验证");
        System.out.println("=".repeat(78));

        testBlockHashMatchesPython();
        testFreeBlockQueue();
        testPagedCacheAllocation();
        testPrefixCacheReuse();
        testTieredCache();
        testSchedulerPrefillAndDecode();
        testSchedulerBackpressure();
        testSpeculativeDecoding();

        System.out.println("\n===============================================================================");
        System.out.printf(" 验证结果：通过 %d，失败 %d%n", passed, failed);
        System.out.println("===============================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. 块哈希：与 Python compute_block_hash 逐字节一致
    // ==================================================================

    /**
     * 用 Python 真实实现的等价逻辑交叉验证。
     *
     * <p>参考实现（上游 omlx/cache/paged_cache.py）：</p>
     * <pre>{@code
     * def compute_block_hash(parent_hash, token_ids, extra_keys=None, model_name=None):
     *     hasher = hashlib.sha256()
     *     if model_name: hasher.update(model_name.encode("utf-8"))
     *     if parent_hash: hasher.update(parent_hash)
     *     else:           hasher.update(b"omlx-root")
     *     hasher.update(bytes(str(tuple(token_ids)), "utf-8"))
     *     if extra_keys: hasher.update(bytes(str(extra_keys), "utf-8"))
     *     return BlockHash(hasher.digest())
     * }</pre>
     */
    private static void testBlockHashMatchesPython() {
        section("块哈希（与 Python compute_block_hash 逐字节一致）");

        // 根哈希
        OMLXBlockHash root = OMLXBlockHash.compute(null, new int[]{1, 2, 3}, "test-model");
        String expectedRoot = pythonComputeBlockHash(null, new int[]{1, 2, 3}, null, "test-model");
        assertEquals("根块哈希与 Python 一致", expectedRoot, root.toString());

        // 链式哈希
        OMLXBlockHash child = OMLXBlockHash.compute(root, new int[]{4, 5, 6}, "test-model");
        String expectedChild = pythonComputeBlockHash(root.digest(), new int[]{4, 5, 6}, null, "test-model");
        assertEquals("链式子块哈希与 Python 一致", expectedChild, child.toString());

        // 单元素元组（Python 会渲染成 "(1,)" —— 易错点）
        OMLXBlockHash single = OMLXBlockHash.compute(null, new int[]{7}, "m");
        String expectedSingle = pythonComputeBlockHash(null, new int[]{7}, null, "m");
        assertEquals("单元素元组哈希与 Python 一致", expectedSingle, single.toString());

        // 空元组（Python 渲染成 "()"）
        OMLXBlockHash empty = OMLXBlockHash.compute(null, new int[0], "m");
        String expectedEmpty = pythonComputeBlockHash(null, new int[0], null, "m");
        assertEquals("空元组哈希与 Python 一致", expectedEmpty, empty.toString());
    }

    /** Python 参考实现（逐字节复刻上游）。 */
    private static String pythonComputeBlockHash(byte[] parentHash, int[] tokenIds,
                                                Object[] extraKeys, String modelName) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            if (modelName != null && !modelName.isEmpty()) {
                md.update(modelName.getBytes(StandardCharsets.UTF_8));
            }
            if (parentHash != null) md.update(parentHash);
            else md.update("omlx-root".getBytes(StandardCharsets.UTF_8));
            md.update(pythonTupleBytes(tokenIds));
            if (extraKeys != null && extraKeys.length > 0) md.update(pythonTupleBytes(extraKeys));
            StringBuilder sb = new StringBuilder();
            for (byte b : md.digest()) sb.append(String.format("%02x", b));
            return sb.toString();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /** Python 的 str(tuple(x)) 渲染。 */
    private static byte[] pythonTupleBytes(int[] values) {
        StringBuilder sb = new StringBuilder();
        sb.append('(');
        for (int i = 0; i < values.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(values[i]);
        }
        if (values.length == 1) sb.append(',');
        sb.append(')');
        return sb.toString().getBytes(StandardCharsets.UTF_8);
    }

    private static byte[] pythonTupleBytes(Object[] values) {
        StringBuilder sb = new StringBuilder();
        sb.append('(');
        for (int i = 0; i < values.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(values[i]);
        }
        if (values.length == 1) sb.append(',');
        sb.append(')');
        return sb.toString().getBytes(StandardCharsets.UTF_8);
    }

    // ==================================================================
    // 2. 空闲块队列
    // ==================================================================

    private static void testFreeBlockQueue() {
        section("空闲块队列（LRU 双向链表）");
        List<OMLXCacheBlock> blocks = new ArrayList<>();
        for (int i = 0; i < 5; i++) blocks.add(new OMLXCacheBlock(i));
        OMLXFreeBlockQueue q = new OMLXFreeBlockQueue(blocks);

        assertEquals("初始空闲块数", 5, q.numFreeBlocks());
        OMLXCacheBlock b0 = q.popleft();
        assertEquals("popleft 返回队首（LRU）", 0, b0.blockId());
        assertEquals("分配后空闲块数", 4, q.numFreeBlocks());

        // 从中间摘除
        OMLXCacheBlock b2 = blocks.get(2);
        q.remove(b2);
        assertEquals("remove 后空闲块数", 3, q.numFreeBlocks());

        // 放回队尾
        q.append(b0);
        assertEquals("append 后空闲块数", 4, q.numFreeBlocks());
        List<OMLXCacheBlock> all = q.getAllFreeBlocks();
        assertEquals("队尾是最近使用", 0, all.get(all.size() - 1).blockId());

        // 批量
        List<OMLXCacheBlock> two = q.popleftN(2);
        assertEquals("popleftN 取到 2 个", 2, two.size());
        assertEquals("popleftN 后空闲块数", 2, q.numFreeBlocks());
    }

    // ==================================================================
    // 3. 分页缓存分配
    // ==================================================================

    private static void testPagedCacheAllocation() {
        section("分页缓存（分配 / 引用计数 / 动态扩容）");
        OMLXPagedCacheManager m = new OMLXPagedCacheManager(16, 4, 64, "m", true);
        assertEquals("初始块数", 4, m.totalBlocks());

        List<OMLXCacheBlock> blocks = m.getNewBlocks(3);
        assertEquals("分配到 3 个块", 3, blocks.size());
        assertEquals("已分配计数", 3, m.currentAllocatedCount());

        // 引用计数：free_block 是「硬释放」—— 引用归零即回收
        // （对齐上游 paged_cache.py::free_block：ref_count -= 1，归零则
        //   从哈希索引摘除 + 移出 allocated_blocks + 放回空闲队列）
        // 注意：请求正常结束走的是 release_for_eviction（只减计数、保留块可复用）
        m.freeBlock(blocks.get(0).blockId());
        assertEquals("硬释放后已分配计数 -1", 2, m.currentAllocatedCount());

        // 动态扩容
        int grown = m.growBlocks(10);
        assertTrue("扩容成功", grown == 10);
        assertEquals("扩容后总块数", 14, m.totalBlocks());

        // 前缀查找：登记哈希后应命中
        int[] tokens = {1, 2, 3, 4};
        OMLXBlockHash h = OMLXBlockHash.compute(null, tokens, null, "m");
        m.registerBlockHash(h, blocks.get(1));
        OMLXPagedCacheManager.CachedPrefix p = m.findCachedPrefix(tokens, null, 10);
        assertTrue("前缀查找命中", p.hit());
        assertEquals("命中 token 数", 4, p.matchedTokens());
    }

    // ==================================================================
    // 4. 前缀缓存复用
    // ==================================================================

    private static void testPrefixCacheReuse() {
        section("前缀缓存（fetch / store / 精确前缀）");
        OMLXPagedCacheManager paged = new OMLXPagedCacheManager(8, 16, 64, "m", true);
        OMLXBlockAwarePrefixCache prefix = new OMLXBlockAwarePrefixCache(paged);

        int[] prompt = new int[32];
        for (int i = 0; i < prompt.length; i++) prompt[i] = 100 + i;

        // 第一次：未命中
        OMLXBlockAwarePrefixCache.FetchResult r1 = prefix.fetchCache("r1", prompt, null);
        assertTrue("首次 fetch 未命中", !r1.hit());
        assertEquals("首次 fetch 剩余 token 数", 32, r1.remainingTokens().length);

        // 模拟计算后写回
        List<Integer> blockIds = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            OMLXCacheBlock b = paged.allocateBlock();
            blockIds.add(b.blockId());
        }
        prefix.storeCache("r1", prompt, blockIds, null, 32);

        // 第二次：应命中
        OMLXBlockAwarePrefixCache.FetchResult r2 = prefix.fetchCache("r2", prompt, null);
        assertTrue("二次 fetch 命中", r2.hit());
        assertTrue("二次 fetch 命中 token 数 > 0", r2.matchedTokens() > 0);
        assertTrue("二次 fetch 剩余 token 减少", r2.remainingTokens().length < 32);

        // 精确前缀
        prefix.storeExactPrefix(prompt, null);
        assertEquals("精确前缀命中 token 数", 32, prefix.fetchExactPrefix(prompt, null));
        assertEquals("精确前缀未命中返回 0", 0, prefix.fetchExactPrefix(new int[]{9, 9, 9}, null));
    }

    // ==================================================================
    // 5. 分层缓存
    // ==================================================================

    private static void testTieredCache() {
        section("分层 KV 缓存（内存热层 + SSD 冷层）");
        java.nio.file.Path dir;
        try {
            dir = java.nio.file.Files.createTempDirectory("omlx-tiered-test");
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
        try (org.bytedeco.pytorch.omlx.cache.OMLXTieredKvCache tiered =
                     new org.bytedeco.pytorch.omlx.cache.OMLXTieredKvCache(
                             dir.toString(), 10L * 1024 * 1024, 1024 * 1024, true, "m", 8)) {
            OMLXBlockHash h = OMLXBlockHash.compute(null, new int[]{1, 2, 3, 4}, "m");
            byte[] payload = new byte[256];
            tiered.saveBlock(h, payload, 4, null);
            assertEquals("写入冷层块数", 1, tiered.coldBlocks());
            byte[] read = tiered.loadBlock(h);
            assertTrue("从分层缓存读回", read != null && read.length == 256);
            assertTrue("读回走热层", tiered.hotBlocks() > 0);

            // 前缀查找
            int[] tokens = {1, 2, 3, 4};
            org.bytedeco.pytorch.omlx.cache.OMLXTieredKvCache.PrefixLookup lp =
                    tiered.lookupPrefix(tokens, null);
            assertTrue("分层前缀查找命中", lp.hit());
        } finally {
            try {
                java.nio.file.Files.walk(dir).sorted(java.util.Comparator.reverseOrder())
                        .forEach(p -> { try { java.nio.file.Files.deleteIfExists(p); } catch (Exception ignored) { } });
            } catch (Exception ignored) { }
        }
    }

    // ==================================================================
    // 6. 调度器：prefill 推进 + decode
    // ==================================================================

    private static void testSchedulerPrefillAndDecode() {
        section("调度器（准入 / chunked prefill / decode 推进）");
        OMLXConfig cfg = OMLXConfig.builder()
                .modelName("verify")
                .maxNumSeqs(8)
                .maxNumBatchedTokens(64)
                .prefillStepSize(16)
                .chunkedPrefill(true)
                .blockSize(8)
                .initialCacheBlocks(64)
                .maxCacheBlocks(256)
                .build();
        try (OMLXScheduler sched = OMLXScheduler.create(cfg)) {
            int[] prompt = new int[32];
            for (int i = 0; i < prompt.length; i++) prompt[i] = i;
            OMLXRequest r = new OMLXRequest(prompt, OMLXSamplingParams.builder().maxTokens(4).build());
            sched.addRequest(r);

            // 第 1 步：准入 + 第一个 prefill chunk
            OMLXScheduler.OMLXStepOutput o1 = sched.step();
            assertTrue("第 1 步产生 prefill chunk", !o1.prefillChunks().isEmpty());
            assertEquals("第 1 步 chunk 大小 = prefillStepSize", 16, o1.prefillChunks().get(0).numTokens());
            assertEquals("调度器已推进 numComputedTokens", 16, r.numComputedTokens());

            // 继续直到 prefill 完成
            int guard = 0;
            while (!r.isPrefillDone() && guard++ < 20) sched.step();
            assertTrue("prefill 完成", r.isPrefillDone());
            assertEquals("prefill 后 computed = prompt 长度", 32, r.numComputedTokens());

            // decode：请求进入 DECODING
            OMLXScheduler.OMLXStepOutput o2 = sched.step();
            assertTrue("进入 decode 阶段", !o2.decodeRequests().isEmpty());
        }
    }

    // ==================================================================
    // 7. 调度器：背压
    // ==================================================================

    private static void testSchedulerBackpressure() {
        section("调度器背压（maxWaitingRequests）");
        OMLXConfig cfg = OMLXConfig.builder()
                .modelName("verify")
                .maxNumSeqs(4)
                .maxWaitingRequests(10)
                .blockSize(8)
                .initialCacheBlocks(16)
                .build();
        try (OMLXScheduler sched = OMLXScheduler.create(cfg)) {
            boolean threw = false;
            for (int i = 0; i < 20; i++) {
                try {
                    sched.addRequest(new OMLXRequest(new int[]{1, 2, 3, 4},
                            OMLXSamplingParams.greedy()));
                } catch (OMLXOverloadedException e) {
                    threw = true;
                    break;
                }
            }
            assertTrue("队列满时抛出 OMLXOverloadedException", threw);
            assertTrue("拒绝计数 > 0", sched.rejectedRequests() > 0);
        }
    }

    // ==================================================================
    // 8. 投机解码
    // ==================================================================

    private static void testSpeculativeDecoding() {
        section("投机解码（草稿 / 验证 / 接受率）");
        // 草稿模型总是产出 "正确答案" → 接受率应为 100%
        OMLXSpeculativeDecoder.DraftModel perfectDraft = (ctx, count) -> {
            int[] d = new int[count];
            for (int i = 0; i < count; i++) d[i] = 42;
            return d;
        };
        OMLXSpeculativeDecoder.TargetModel target = new OMLXSpeculativeDecoder.TargetModel() {
            @Override
            public float[] verify(int[] context, int[] candidates, boolean[] acceptOut) {
                for (int i = 0; i < acceptOut.length; i++) acceptOut[i] = (candidates[i] == 42);
                float[] logits = new float[64];
                logits[42] = 10f;
                return logits;
            }

            @Override
            public int vocabSize() { return 64; }
        };
        OMLXSpeculativeDecoder dec = new OMLXSpeculativeDecoder(perfectDraft, target, 2, 4);
        int[] out = dec.decode(new int[]{1, 2, 3}, 8);
        assertEquals("生成 token 数达到上限", 8, out.length);
        assertTrue("完美草稿的接受率 = 100%", dec.acceptanceRate() >= 0.999);
        assertTrue("目标模型前向次数少于生成的 token 数",
                dec.targetForwardCalls() < out.length);
    }

    // ==================================================================
    // 断言工具
    // ==================================================================

    private static void section(String name) {
        System.out.println("\n--- " + name + " ---");
    }

    private static void assertEquals(String label, Object expected, Object actual) {
        boolean ok = (expected == null) ? actual == null : expected.equals(actual);
        report(label, ok, ok ? "" : ("期望 " + expected + "，实际 " + actual));
    }

    private static void assertTrue(String label, boolean ok) {
        report(label, ok, ok ? "" : "条件不成立");
    }

    private static void report(String label, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("   [通过] " + label);
        } else {
            failed++;
            System.out.println("   [失败] " + label + (detail.isEmpty() ? "" : " —— " + detail));
        }
    }
}
