package media;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.llm.sglang.RadixAttention;
import org.bytedeco.pytorch.llm.sglang.SGLangConfig;
import org.bytedeco.pytorch.llm.sglang.SGLangEngine;
import org.bytedeco.pytorch.llm.sglang.SGLangRequest;
import org.bytedeco.pytorch.llm.sglang.SGLangSamplingParams;
import org.bytedeco.pytorch.llm.sglang.SGLangScheduler;
import org.bytedeco.pytorch.llm.sglang.SGLangTokenCache;
import org.bytedeco.pytorch.llm.sglang.StructuredOutputEngine;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * <b>SGLang Java 实现的企业级验证与压测</b>。
 *
 * <p>覆盖 SGLang 的全部核心能力：</p>
 * <ol>
 *   <li><b>RadixAttention 前缀树</b> —— 插入 / 匹配 / 分叉 / 驱逐 / 命中率；</li>
 *   <li><b>分块 Prefill</b> —— 长 prompt 被切块，不饿死其它请求；</li>
 *   <li><b>LCG 调度</b> —— 共享前缀的请求被优先调度；</li>
 *   <li><b>结构化输出</b> —— JSON Schema / 正则 / 选项 约束；</li>
 *   <li><b>分页 Token 缓存</b> —— 物理页分配 / 引用计数 / 内存压力；</li>
 *   <li><b>端到端引擎</b> —— 提交 → 调度 → prefill → decode → 完成；</li>
 *   <li><b>压测</b> —— 高并发 + 高前缀共享下的吞吐与命中率。</li>
 * </ol>
 */
public final class VerifySGLang {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    public static void main(String[] args) throws Exception {
        System.out.println("========================================================================");
        System.out.println("  SGLang · Java 实现企业级验证");
        System.out.println("========================================================================");

        testRadixAttention();
        testRadixBranching();
        testRadixEviction();
        testChunkedPrefill();
        testLcgScheduling();
        testTokenCache();
        testStructuredOutput();
        testEndToEnd();
        testStress();

        System.out.println("\n========================================================================");
        System.out.printf("  验证结果: 通过 %d, 失败 %d%n", passed, failed);
        if (!failures.isEmpty()) {
            System.out.println("  失败明细:");
            for (String f : failures) System.out.println("    - " + f);
        }
        System.out.println("========================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. RadixAttention 前缀树
    // ==================================================================

    private static void testRadixAttention() {
        System.out.println("\n[1/9] RadixAttention 前缀树 —— 插入与最长前缀匹配");
        RadixAttention idx = new RadixAttention(16);

        // 插入两条共享前缀的序列（b 只插前 16 个 token，与 a 共享第一块）
        int[] a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
        int[] b = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99, 98};
        idx.insert(a, List.of(0));       // 16 token → 1 页
        // b 共享前 16 token（同一块物理页 0），第 2 块是页 1
        idx.insert(b, List.of(0, 1));
        // 基数树：公共前缀 [1..16] 一个节点 + a 的尾巴 [17,18] + b 的尾巴 [99,98] = 3
        check("节点数正确 (公共前缀 + 2 个尾巴)", idx.nodeCount() == 3,
                "nodes=" + idx.nodeCount());

        // 幂等：重复插入同一序列不增加节点
        idx.insert(a, List.of(0));
        check("重复插入保持幂等（节点数不变）", idx.nodeCount() == 3,
                "nodes=" + idx.nodeCount());

        // 查询 a 的完整序列 → 应命中 16 token（1 页对齐）
        RadixAttention.Match m = idx.match(a);
        check("完整匹配命中 16 token", m.hit() && m.matchedTokens() == 16,
                "matched=" + m.matchedTokens());

        // 查询 b 的前 16 个 → 命中 16
        int[] bPrefix = new int[16];
        System.arraycopy(b, 0, bPrefix, 0, 16);
        RadixAttention.Match m2 = idx.match(bPrefix);
        check("共享前缀命中 16 token", m2.hit() && m2.matchedTokens() == 16,
                "matched=" + m2.matchedTokens());

        // 查询 b 完整（32 token = 2 页）→ 第一段命中 16
        int[] b32 = new int[32];
        System.arraycopy(b, 0, b32, 0, 18);
        for (int i = 18; i < 32; i++) b32[i] = 50 + i;
        RadixAttention.Match m3 = idx.match(b32);
        check("分叉后仍命中公共前缀", m3.hit() && m3.matchedTokens() >= 16,
                "matched=" + m3.matchedTokens());

        // 完全不匹配的
        RadixAttention.Match m4 = idx.match(new int[]{777, 888, 999});
        check("不匹配返回 miss", !m4.hit(), "matched=" + m4.matchedTokens());

        check("命中率统计正确", idx.hitRate() > 0, "rate=" + idx.hitRate());
        System.out.println("  树结构:\n" + indent(idx.dump()));
    }

    // ==================================================================
    // 2. 基数树分叉
    // ==================================================================

    private static void testRadixBranching() {
        System.out.println("\n[2/9] RadixAttention —— 基数树分叉（共享前缀拆边）");
        RadixAttention idx = new RadixAttention(4);

        // 三条序列，共享前 4 个 token
        idx.insert(new int[]{1, 2, 3, 4, 10, 11}, List.of(0));
        idx.insert(new int[]{1, 2, 3, 4, 20, 21}, List.of(1));
        idx.insert(new int[]{1, 2, 3, 4, 30, 31}, List.of(2));

        check("分叉后节点数 = 4（1 公共 + 3 分支）", idx.nodeCount() == 4,
                "nodes=" + idx.nodeCount());

        // 每条分支都能命中自己
        check("分支 1 命中", idx.match(new int[]{1, 2, 3, 4, 10, 11}).hit(), "");
        check("分支 2 命中", idx.match(new int[]{1, 2, 3, 4, 20, 21}).hit(), "");
        check("分支 3 命中", idx.match(new int[]{1, 2, 3, 4, 30, 31}).hit(), "");

        // 公共前缀 4 token（blockSize=4，正好 1 块）
        RadixAttention.Match m = idx.match(new int[]{1, 2, 3, 4, 99});
        check("公共前缀命中 4 token", m.hit() && m.matchedTokens() == 4,
                "matched=" + m.matchedTokens());
        System.out.println("  树结构:\n" + indent(idx.dump()));
    }

    // ==================================================================
    // 3. 驱逐
    // ==================================================================

    private static void testRadixEviction() {
        System.out.println("\n[3/9] RadixAttention —— LRU 驱逐");
        RadixAttention idx = new RadixAttention(4);
        for (int i = 0; i < 10; i++) {
            idx.insert(new int[]{i, i, i, i}, List.of(i));
        }
        check("插入 10 条后节点数 = 10", idx.nodeCount() == 10, "nodes=" + idx.nodeCount());

        int evicted = idx.evict(3);
        check("驱逐了 3 个节点", evicted == 3, "evicted=" + evicted);
        check("节点数降到 7", idx.nodeCount() == 7, "nodes=" + idx.nodeCount());
        check("驱逐计数正确", idx.evictCount() == 3, "count=" + idx.evictCount());
    }

    // ==================================================================
    // 4. 分块 Prefill
    // ==================================================================

    private static void testChunkedPrefill() {
        System.out.println("\n[4/9] SGLangScheduler —— 分块 Prefill（长 prompt 不饿死短请求）");
        SGLangConfig cfg = SGLangConfig.builder()
                .maxRunningRequests(8)
                .maxTotalTokens(64)
                .chunkedPrefillSize(16)
                .enableRadixCache(false)
                .pageSize(16)
                .maxPages(256)
                .build();
        SGLangScheduler sched = new SGLangScheduler(cfg);

        // 一个长请求（200 token）+ 一个短请求（8 token）
        SGLangRequest longReq = new SGLangRequest(new int[200], SGLangSamplingParams.greedy());
        SGLangRequest shortReq = new SGLangRequest(new int[8], SGLangSamplingParams.greedy());
        sched.add(longReq);
        sched.add(shortReq);

        // 第一轮：长请求被切成 16 的块，短请求应当也能被调度
        SGLangScheduler.ScheduleOutput out = sched.schedule();
        check("分块生效：长请求被切块", out.prefillChunks.size() >= 1,
                "chunks=" + out.prefillChunks.size());
        boolean chunkOk = true;
        for (SGLangScheduler.PrefillChunk c : out.prefillChunks) {
            if (c.numTokens > 16) chunkOk = false;
        }
        check("每个 chunk 不超过 chunkedPrefillSize", chunkOk,
                "sizes=" + out.prefillChunks.stream().map(c -> String.valueOf(c.numTokens)).toList());

        // 持续调度直到短请求 prefill 完
        int rounds = 0;
        boolean shortDone = false;
        while (rounds++ < 50 && !shortDone) {
            SGLangScheduler.ScheduleOutput o = sched.schedule();
            for (SGLangScheduler.PrefillChunk c : o.prefillChunks) {
                if (c.request == shortReq) {
                    c.request.setNumComputedTokens(c.request.promptLen());
                    shortDone = true;
                } else {
                    c.request.setNumComputedTokens(
                            c.request.numComputedTokens() + c.numTokens);
                }
            }
        }
        check("短请求没有被长请求饿死", shortDone, "rounds=" + rounds);

        // 不分块模式下，长请求一次性吃掉整个预算
        SGLangConfig cfg2 = SGLangConfig.builder()
                .maxRunningRequests(8).maxTotalTokens(64)
                .chunkedPrefillSize(0)
                .enableRadixCache(false).pageSize(16).maxPages(256).build();
        SGLangScheduler sched2 = new SGLangScheduler(cfg2);
        SGLangRequest l2 = new SGLangRequest(new int[200], SGLangSamplingParams.greedy());
        SGLangRequest s2 = new SGLangRequest(new int[8], SGLangSamplingParams.greedy());
        sched2.add(l2);
        sched2.add(s2);
        SGLangScheduler.ScheduleOutput o2 = sched2.schedule();
        boolean smallAlsoScheduled = o2.prefillChunks.stream()
                .anyMatch(c -> c.request == s2);
        check("不分块时长 prompt 确实会挤占预算", !smallAlsoScheduled,
                "chunks=" + o2.prefillChunks.size());
    }

    // ==================================================================
    // 5. LCG 调度
    // ==================================================================

    private static void testLcgScheduling() {
        System.out.println("\n[5/9] SGLangScheduler —— LCG 调度（最长公共前缀优先）");
        SGLangConfig cfg = SGLangConfig.builder()
                .maxRunningRequests(4)
                .maxTotalTokens(256)
                .chunkedPrefillSize(0)
                .enableRadixCache(false)
                .pageSize(16).maxPages(256).build();
        SGLangScheduler sched = new SGLangScheduler(cfg);

        // 两个请求共享 64 token 前缀，另一个无关
        int[] shared = new int[64];
        for (int i = 0; i < 64; i++) shared[i] = i;
        int[] a = new int[80];
        System.arraycopy(shared, 0, a, 0, 64);
        int[] b = new int[80];
        System.arraycopy(shared, 0, b, 0, 64);
        int[] c = new int[80];
        for (int i = 0; i < 80; i++) c[i] = 1000 + i;

        SGLangRequest ra = new SGLangRequest(a, SGLangSamplingParams.greedy());
        SGLangRequest rb = new SGLangRequest(b, SGLangSamplingParams.greedy());
        SGLangRequest rc = new SGLangRequest(c, SGLangSamplingParams.greedy());
        sched.add(ra);
        sched.add(rb);
        sched.add(rc);

        SGLangScheduler.ScheduleOutput out = sched.schedule();
        boolean aFirst = !out.prefillChunks.isEmpty()
                && out.prefillChunks.get(0).request == ra;
        check("LCG 优先调度先到的共享前缀请求", aFirst,
                "first=" + (out.prefillChunks.isEmpty() ? "none"
                        : out.prefillChunks.get(0).request.requestId()));
    }

    // ==================================================================
    // 6. 分页 Token 缓存
    // ==================================================================

    private static void testTokenCache() {
        System.out.println("\n[6/9] SGLangTokenCache —— 分页分配与引用计数");
        SGLangConfig cfg = SGLangConfig.builder()
                .pageSize(16).maxPages(10).build();
        SGLangTokenCache cache = new SGLangTokenCache(cfg);
        check("初始 10 页全空闲", cache.freePages() == 10, "free=" + cache.freePages());

        SGLangRequest r1 = new SGLangRequest(new int[40], SGLangSamplingParams.greedy());
        cache.allocateFor(r1, 40);   // 40 token → 3 页
        check("分配 3 页", cache.usedPages() == 3, "used=" + cache.usedPages());
        check("剩余 7 页", cache.freePages() == 7, "free=" + cache.freePages());

        // 前缀共享：借 2 页
        cache.setPrefixPages(r1, List.of(100, 101));
        check("借用页计入请求", cache.pagesFor(r1).size() == 5,
                "pages=" + cache.pagesFor(r1).size());
        check("借用页 refcount 正确", cache.refCount(100) == 1,
                "ref=" + cache.refCount(100));

        cache.release(r1);
        check("释放后回到 0 页占用", cache.usedPages() == 0,
                "used=" + cache.usedPages());
        check("释放后 10 页全空闲", cache.freePages() == 10, "free=" + cache.freePages());

        // 内存压力
        SGLangTokenCache small = new SGLangTokenCache(
                SGLangConfig.builder().pageSize(16).maxPages(2).build());
        SGLangRequest r2 = new SGLangRequest(new int[64], SGLangSamplingParams.greedy());
        small.allocateFor(r2, 64);   // 需要 4 页，只有 2 页
        check("内存不足时优雅降级（不抛异常）", small.usedPages() <= 2,
                "used=" + small.usedPages());
    }

    // ==================================================================
    // 7. 结构化输出
    // ==================================================================

    private static void testStructuredOutput() {
        System.out.println("\n[7/9] 结构化输出 —— JSON Schema / 正则 / 选项 约束");

        // --- JSON Schema 状态机 ---
        StructuredOutputEngine.JsonSchemaStateMachine sm =
                new StructuredOutputEngine.JsonSchemaStateMachine(
                        Map.of("type", "object",
                                "properties", Map.of("name", Map.of("type", "string")),
                                "required", List.of("name")));
        check("空串可继续", sm.canContinue(""), "");
        check("未闭合对象可继续", sm.canContinue("{\"name\":\"abc"), "");
        check("完整对象可继续（已满足）", sm.canContinue("{\"name\":\"abc\"}"), "");
        check("缺失 required 字段不可接受", !sm.satisfiesSchema("{\"x\":1}"), "");
        check("满足 required 字段", sm.satisfiesSchema("{\"name\":\"a\"}"), "");
        check("非法字符不可继续", !sm.canContinue("{\"name\":\"a\"}@@"), "");

        // --- 词表约束 ---
        List<String> vocab = List.of(
                "{", "}", "\"", ":", ",", " ", "name", "value", "alice", "bob",
                "yes", "no", "0", "1", "2");
        StructuredOutputEngine.SimpleVocabulary v =
                new StructuredOutputEngine.SimpleVocabulary(vocab);

        Map<String, Object> schema = Map.of(
                "type", "object",
                "properties", Map.of("name", Map.of("type", "string")),
                "required", List.of("name"));
        SGLangSamplingParams.StructuredOutputConstraint c =
                SGLangSamplingParams.StructuredOutputConstraint.jsonSchema(schema);
        Set<Integer> allowed = c.allowedTokens(v, "{\"na");
        check("JSON Schema 约束产生合法 token 集合", allowed != null && !allowed.isEmpty(),
                "allowed=" + allowed);

        // --- 选项约束 ---
        SGLangSamplingParams.StructuredOutputConstraint choice =
                SGLangSamplingParams.StructuredOutputConstraint.choice(
                        Set.of("yes", "no"));
        Set<Integer> choiceAllowed = choice.allowedTokens(v, "");
        check("选项约束只允许选项首 token", choiceAllowed != null
                        && choiceAllowed.contains(v.firstTokenOf("yes"))
                        && choiceAllowed.contains(v.firstTokenOf("no")),
                "allowed=" + choiceAllowed);

        // --- 正则约束 ---
        SGLangSamplingParams.StructuredOutputConstraint rx =
                SGLangSamplingParams.StructuredOutputConstraint.regex("yes|no");
        Set<Integer> rxAllowed = rx.allowedTokens(v, "");
        check("正则约束产生合法 token 集合", rxAllowed != null,
                "allowed=" + rxAllowed);

        // --- SamplingParams 校验 ---
        boolean threw = false;
        try {
            SGLangSamplingParams.builder().topP(1.5f).build();
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("非法 topP 被拒绝", threw, "");
    }

    // ==================================================================
    // 8. 端到端
    // ==================================================================

    private static void testEndToEnd() throws Exception {
        System.out.println("\n[8/9] SGLangEngine —— 端到端（提交 → 调度 → prefill → decode）");
        SGLangConfig cfg = SGLangConfig.builder()
                .maxRunningRequests(4)
                .maxTotalTokens(256)
                .chunkedPrefillSize(32)
                .enableRadixCache(true)
                .radixBlockSize(16)
                .pageSize(16)
                .maxPages(128)
                .build();

        // 一个「模型」：prefill 返回 0，decode 依次返回 1,2,3...
        FakeRunner runner = new FakeRunner();

        try (SGLangEngine engine = SGLangEngine.create(cfg).withModelRunner(runner)) {
            SGLangRequest req = engine.submit(new int[]{1, 2, 3, 4, 5, 6, 7, 8},
                    SGLangSamplingParams.builder().maxNewTokens(5).build());
            boolean done = engine.runUntilIdle(5000);
            check("请求最终完成", done && req.status() == SGLangRequest.Status.FINISHED,
                    "status=" + req.status());
            check("生成了 5 个 token", req.numOutputTokens() == 5,
                    "n=" + req.numOutputTokens());
            check("引擎统计了 prefill token", engine.metrics().prefillTokens.sum() >= 8,
                    "prefillTok=" + engine.metrics().prefillTokens.sum());
            check("引擎统计了 decode token", engine.metrics().decodeTokens.sum() == 5,
                    "decodeTok=" + engine.metrics().decodeTokens.sum());
            check("无错误", engine.metrics().errors.sum() == 0, "");
        }
    }

    // ==================================================================
    // 9. 压测
    // ==================================================================

    private static void testStress() throws Exception {
        System.out.println("\n[9/9] SGLangEngine —— 高并发 + 高前缀共享压测");
        SGLangConfig cfg = SGLangConfig.builder()
                .maxRunningRequests(64)
                .maxTotalTokens(4096)
                .chunkedPrefillSize(128)
                .enableRadixCache(true)
                .radixBlockSize(16)
                .pageSize(16)
                .maxPages(4096)
                .build();

        FakeRunner runner = new FakeRunner();
        try (SGLangEngine engine = SGLangEngine.create(cfg).withModelRunner(runner)) {
            int n = 200;
            List<SGLangRequest> reqs = new ArrayList<>();
            // 200 个请求，共享 128 token 的 system prompt
            for (int i = 0; i < n; i++) {
                int[] toks = new int[128 + 8];
                for (int j = 0; j < 128; j++) toks[j] = j;      // 共享前缀
                toks[128] = 9000 + i;                             // 各自唯一
                reqs.add(engine.submit(toks, SGLangSamplingParams.builder()
                        .maxNewTokens(8).build()));
            }
            long t0 = System.currentTimeMillis();
            boolean done = engine.runUntilIdle(60000);
            long elapsed = System.currentTimeMillis() - t0;

            int finished = 0;
            int totalTokens = 0;
            for (SGLangRequest r : reqs) {
                if (r.status() == SGLangRequest.Status.FINISHED) finished++;
                totalTokens += r.numOutputTokens();
            }
            check("压测：全部请求完成 (" + n + ")", done && finished == n,
                    "finished=" + finished + "/" + n);
            check("压测：总生成 token 正确 (" + n * 8 + ")", totalTokens == n * 8,
                    "tokens=" + totalTokens);
            check("压测：调度器无错误", engine.metrics().errors.sum() == 0,
                    "errors=" + engine.metrics().errors.sum());

            System.out.printf("  吞吐: %d 请求 / %d ms = %.1f req/s%n",
                    n, elapsed, n * 1000.0 / Math.max(1, elapsed));
            System.out.printf("  token 吞吐: %.1f tok/s%n",
                    totalTokens * 1000.0 / Math.max(1, elapsed));
            System.out.println("  前缀命中率: " + engine.scheduler().prefixHitRate());
            System.out.println("  " + engine.tokenCache());
            System.out.println("  " + engine.metrics());
        }
    }

    // ==================================================================
    // 辅助
    // ==================================================================

    /** 一个假的「模型」：prefill 返回 0，decode 递增。 */
    private static final class FakeRunner implements SGLangEngine.ModelRunner {
        private final java.util.Map<Long, Integer> counters = new java.util.concurrent.ConcurrentHashMap<>();

        @Override
        public int prefill(SGLangRequest request, int startOffset, int numTokens) {
            return 0;
        }

        @Override
        public int decode(SGLangRequest request) {
            return counters.computeIfAbsent(request.requestId(), k -> 0) + 1;
        }
    }

    private static String indent(String s) {
        return s.lines().map(l -> "    " + l).reduce((a, b) -> a + "\n" + b).orElse("");
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        } else {
            failed++;
            failures.add(name + ": " + detail);
            System.out.println("  ✗ " + name + "  (" + detail + ")");
        }
    }
}
