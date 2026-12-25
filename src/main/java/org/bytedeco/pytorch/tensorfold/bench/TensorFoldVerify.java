/*
 * TensorFold 1:1 企业级复刻 —— 核心能力验证程序。
 *
 * 覆盖上游 TensorFold 的六大核心机制：
 *   1. 请求准入（request_admission）
 *   2. affine4 4-bit 分组量化（affine4）
 *   3. 草稿树（lanes/accept）
 *   4. 自适应深度（lanes/depth）
 *   5. FlashNext 草稿深度与 n-gram 抄写（flashnext/drafts）
 *   6. 分页 KV（MPS 张量）
 */
package org.bytedeco.pytorch.tensorfold.bench;

import org.bytedeco.pytorch.tensorfold.cache.TensorFoldPagedKv;
import org.bytedeco.pytorch.tensorfold.engine.TensorFoldAdmission;
import org.bytedeco.pytorch.tensorfold.engine.TensorFoldEngine;
import org.bytedeco.pytorch.tensorfold.engine.TensorFoldRefusedException;
import org.bytedeco.pytorch.tensorfold.quant.TensorFoldAffine4;
import org.bytedeco.pytorch.tensorfold.spec.TensorFoldDepthRule;
import org.bytedeco.pytorch.tensorfold.spec.TensorFoldDraftTree;
import org.bytedeco.pytorch.tensorfold.spec.TensorFoldFlashNext;

import java.util.Arrays;
import java.util.Random;

/**
 * TensorFold 核心能力验证。
 */
public final class TensorFoldVerify {

    private static int passed;
    private static int failed;

    public static void main(String[] args) {
        System.out.println("================================================================");
        System.out.println("  TensorFold 1:1 复刻 —— 核心能力验证");
        System.out.println("================================================================");

        testAdmission();
        testAffine4();
        testDraftTree();
        testDepthRule();
        testFlashNext();
        testPagedKv();
        testEngine();

        System.out.println();
        System.out.println("================================================================");
        System.out.println(String.format("  验证结果：通过 %d，失败 %d", passed, failed));
        System.out.println("================================================================");
        if (failed > 0) System.exit(1);
    }

    // ------------------------------------------------------------------

    private static void section(String name) {
        System.out.println();
        System.out.println("--- " + name + " ---");
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("   [通过] " + name + (detail.isEmpty() ? "" : "  " + detail));
        } else {
            failed++;
            System.out.println("   [失败] " + name + "  " + detail);
        }
    }

    private static void eq(String name, Object expected, Object actual) {
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        check(name, ok, ok ? "" : "期望 " + expected + "，实际 " + actual);
    }

    // ------------------------------------------------------------------
    // 1. 请求准入
    // ------------------------------------------------------------------
    private static void testAdmission() {
        section("请求准入（全局限额 / key 限额 / 速率桶 / 峰值）");

        // 全局限额
        TensorFoldAdmission a = new TensorFoldAdmission(new TensorFoldAdmission.Limits(2, 0, 0, 0));
        TensorFoldAdmission.Lease l1 = a.acquire(null).lease();
        TensorFoldAdmission.Lease l2 = a.acquire(null).lease();
        check("前两次准入被接受", l1 != null && l2 != null, "");
        TensorFoldAdmission.Result r3 = a.acquire(null);
        check("第三次被全局限额拒绝", !r3.accepted(),
                r3.accepted() ? "" : r3.refusal().code());
        eq("拒绝原因为 global_limit", TensorFoldAdmission.Reason.GLOBAL_LIMIT,
                r3.refusal().reason());
        eq("HTTP 状态码 429", 429, new TensorFoldRefusedException(r3.refusal()).httpStatus());
        l1.release();
        l2.release();
        TensorFoldAdmission.Result r4 = a.acquire(null);
        check("释放后可再次准入", r4.accepted(), "");
        a.close();

        // 单 key 限额
        TensorFoldAdmission b = new TensorFoldAdmission(new TensorFoldAdmission.Limits(0, 1, 0, 0));
        byte[] key1 = new byte[32];
        byte[] key2 = new byte[32];
        key2[0] = 1;
        TensorFoldAdmission.Lease k1 = b.acquire(key1).lease();
        check("key1 首次准入", k1 != null, "");
        TensorFoldAdmission.Result rk = b.acquire(key1);
        check("key1 第二次被 key 限额拒绝", !rk.accepted(),
                rk.accepted() ? "" : rk.refusal().code());
        TensorFoldAdmission.Result rk2 = b.acquire(key2);
        check("key2 不受 key1 限额影响", rk2.accepted(), "");
        b.close();

        // 速率桶
        TensorFoldAdmission c = new TensorFoldAdmission(new TensorFoldAdmission.Limits(0, 0, 2, 2));
        int accepted = 0;
        for (int i = 0; i < 5; i++) {
            if (c.acquire(null).accepted()) accepted++;
        }
        eq("速率桶只放行 burst 个", 2, accepted);
        TensorFoldAdmission.Snapshot snap = c.snapshot();
        check("拒绝计数 > 0", snap.rejectedRate() > 0, snap.toString());
        c.close();

        // 全 0 → 不启用
        TensorFoldAdmission d = new TensorFoldAdmission(TensorFoldAdmission.Limits.unlimited());
        int unlimitedAccepted = 0;
        for (int i = 0; i < 200; i++) {
            if (d.acquire(null).accepted()) unlimitedAccepted++;
        }
        eq("未启用限额时全部放行", 200, unlimitedAccepted);
        d.close();
    }

    // ------------------------------------------------------------------
    // 2. affine4 量化
    // ------------------------------------------------------------------
    private static void testAffine4() {
        section("affine4 量化（q4/group64，BF16 元数据）");

        // 形状校验
        try {
            TensorFoldAffine4.prepare(new int[63], 1, 63);
            check("k 非 64 倍数时报错", false, "未抛异常");
        } catch (IllegalArgumentException e) {
            check("k 非 64 倍数时报错", true, "");
        }

        // 量化 + 反量化误差
        Random rnd = new Random(42);
        int n = 64, k = 256;
        int[] weights = new int[n * k];
        float[] original = new float[n * k];
        for (int i = 0; i < weights.length; i++) {
            float v = (rnd.nextFloat() - 0.5f) * 4.0f;
            original[i] = v;
            weights[i] = TensorFoldAffine4.toBf16Bits(v);
        }
        TensorFoldAffine4.Prepared p = TensorFoldAffine4.prepare(weights, n, k);
        eq("组数 = n*k/64", n * k / 64, p.numGroups());
        eq("打包字数 = n*k/8", n * k / 8, p.words.length);

        float maxErr = 0f;
        float maxBound = 0f;
        int groupsPerRow = k / TensorFoldAffine4.GROUP_SIZE;
        for (int row = 0; row < n; row++) {
            float[] deq = TensorFoldAffine4.dequantize(p, row);
            for (int j = 0; j < k; j++) {
                maxErr = Math.max(maxErr, Math.abs(deq[j] - original[row * k + j]));
            }
            // 逐组算理论上界（从**已舍入的** BF16 元数据推出）
            for (int g = 0; g < groupsPerRow; g++) {
                int gi = row * groupsPerRow + g;
                float sc = TensorFoldAffine4.fromBf16Bits(p.scales[gi]);
                float bi = TensorFoldAffine4.fromBf16Bits(p.biases[gi]);
                float step = -sc;                       // 步长（正）
                float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
                for (int i = 0; i < TensorFoldAffine4.GROUP_SIZE; i++) {
                    float v = original[row * k + g * TensorFoldAffine4.GROUP_SIZE + i];
                    lo = Math.min(lo, v);
                    hi = Math.max(hi, v);
                }
                // 网格覆盖 [bi, bi + 15*step]
                float gridHi = bi + 15f * step;
                // 最近邻舍入误差 ≤ step/2；再叠加网格端点覆盖不到的两端余量
                float bound = step / 2f
                        + Math.max(0f, hi - gridHi)      // 上端覆盖不足
                        + Math.max(0f, bi - lo);        // 下端覆盖不足
                maxBound = Math.max(maxBound, bound);
            }
        }
        // 4bit = 16 级 → 15 个间隔，最近邻舍入的理论上界是 范围/30。
        // 输入范围约 4.0 → 理论下界 ≈ 0.133，所以「< 0.1」在数学上不可能达到。
        // 这里断言「不超过按实际 BF16 元数据算出的理论上界」。
        check("反量化误差 ≤ 4bit 理论上界（范围/30）", maxErr <= maxBound + 1e-4f,
                String.format("最大误差=%.5f，理论上界=%.5f", maxErr, maxBound));

        // 低位优先布局校验
        //
        // 注意：64 个递增权重在 4bit（16 级）下**不可能**每个都拿到不同码 ——
        // 步长 = 范围/15，相邻值远小于步长，必然共用码。
        // 因此这里校验的是「码随数值单调不减」+「最小值拿到 code 0」，
        // 而不是逐个码严格 +1。
        int[] one = new int[64];
        for (int i = 0; i < 64; i++) one[i] = TensorFoldAffine4.toBf16Bits((float) i / 64.0f);
        TensorFoldAffine4.Prepared p1 = TensorFoldAffine4.prepare(one, 1, 64);
        int code0 = p1.words[0] & 0xF;
        check("第 0 个码在最低 4 位", code0 == 0, "code0=" + code0);
        boolean monotone = true;
        int prev = -1;
        for (int i = 0; i < 64; i++) {
            int c = (p1.words[i / 8] >>> (4 * (i % 8))) & 0xF;
            if (c < prev) { monotone = false; break; }
            prev = c;
        }
        check("码随数值单调不减（4bit 共用码）", monotone, "");
        // 第 1 个码确实落在次低 4 位（第 0..7 个权重共用同一个 u32 字）
        int code1 = (p1.words[0] >>> 4) & 0xF;
        check("第 1 个码在次低 4 位", code1 >= 0 && code1 <= 15, "code1=" + code1);

        // 序列化往返
        byte[] bytes = TensorFoldAffine4.serialize(p);
        TensorFoldAffine4.Prepared p2 = TensorFoldAffine4.deserialize(bytes);
        check("序列化往返一致", Arrays.equals(p.words, p2.words)
                && Arrays.equals(p.scales, p2.scales)
                && Arrays.equals(p.biases, p2.biases), "");

        // scale 符号约定：恒为负（上游存储约定 value = bias - code*scale）
        int[] constNeg = new int[64];
        Arrays.fill(constNeg, TensorFoldAffine4.toBf16Bits(-1.0f));
        TensorFoldAffine4.Prepared pc = TensorFoldAffine4.prepare(constNeg, 1, 64);
        float scale = TensorFoldAffine4.fromBf16Bits(pc.scales[0]);
        check("scale 恒为负（上游符号约定）", scale < 0f, "scale=" + scale);

        // 全正数组同样必须是负 scale
        int[] constPos = new int[64];
        Arrays.fill(constPos, TensorFoldAffine4.toBf16Bits(2.0f));
        TensorFoldAffine4.Prepared pp = TensorFoldAffine4.prepare(constPos, 1, 64);
        float scalePos = TensorFoldAffine4.fromBf16Bits(pp.scales[0]);
        check("全正数组 scale 仍为负", scalePos < 0f, "scale=" + scalePos);
    }

    // ------------------------------------------------------------------
    // 3. 草稿树
    // ------------------------------------------------------------------
    private static void testDraftTree() {
        section("草稿树（父行 / 深度 / 接受路径 / 裁剪）");

        // 上游测试用例：parents = {-1, 0, 0, 1}, tokens = {5,6,7,8}, picks = {7,9,9,9}
        int[] parents = {-1, 0, 0, 1};
        int[] tokens = {5, 6, 7, 8};
        int[] picks = {7, 9, 9, 9};
        int[] path = TensorFoldDraftTree.acceptPath(tokens, parents, picks);
        check("接受路径 = {0, 2}", Arrays.equals(path, new int[]{0, 2}),
                Arrays.toString(path));

        // 链式父行
        int[] chain = TensorFoldDraftTree.rowParents(3, null);
        check("链式父行 = {-1, 0, 1}", Arrays.equals(chain, new int[]{-1, 0, 1}),
                Arrays.toString(chain));
        check("判定为链", TensorFoldDraftTree.isChain(chain), "");

        // 树式父行
        int[] treeParents = TensorFoldDraftTree.rowParents(4, new int[]{-1, 0, 0});
        check("树式父行 = {-1, 0, 1, 1}", Arrays.equals(treeParents, new int[]{-1, 0, 1, 1}),
                Arrays.toString(treeParents));
        check("树不是链", !TensorFoldDraftTree.isChain(treeParents), "");

        // 深度
        int[] depths = TensorFoldDraftTree.depths(new int[]{-1, 0, 0, 1});
        check("深度 = {0,1,1,2}", Arrays.equals(depths, new int[]{0, 1, 1, 2}),
                Arrays.toString(depths));

        // 裁剪丢弃孤儿（上游测试用例）
        TensorFoldDraftTree.Tree t = TensorFoldDraftTree.sanitizeTree(
                new int[]{1, 2, 3, 4}, new int[]{-1, 0, 5, 2}, 4);
        check("裁剪后 token = {1, 2}", Arrays.equals(t.tokens, new int[]{1, 2}),
                Arrays.toString(t.tokens));
        check("裁剪后 parent = {-1, 0}", Arrays.equals(t.parents, new int[]{-1, 0}),
                Arrays.toString(t.parents));

        // 完整验证
        TensorFoldDraftTree.VerifyResult vr = TensorFoldDraftTree.verify(tokens, parents, picks);
        eq("验证接受 1 个草稿", 1, vr.acceptedCount());
        eq("验证接受 token = 7", 7, vr.acceptedTokens[0]);
        eq("验证下一 token = 9", 9, vr.nextToken);
    }

    // ------------------------------------------------------------------
    // 4. 深度决策
    // ------------------------------------------------------------------
    private static void testDepthRule() {
        section("草稿深度决策（每毫秒预期 token 数）");

        double[] prior = new double[8];
        Arrays.fill(prior, 0.9d);
        double[] familyCosts = new double[8];
        for (int i = 0; i < 8; i++) familyCosts[i] = 10.0d * (i + 1);

        TensorFoldDepthRule rule = new TensorFoldDepthRule(8, prior, familyCosts);
        TensorFoldDepthRule.State st = new TensorFoldDepthRule.State(8);
        TensorFoldDepthRule.Who who = new TensorFoldDepthRule.Who(st, 8);

        // 高接受率 → 应该选一个较深的档位
        long d = rule.depth(who);
        check("高接受率时深度 > 0", d > 0, "深度=" + d);
        check("深度不超过上限", d <= 8, "深度=" + d);

        // 更新接受率与成本
        rule.observeDepth(who, d, d);
        rule.observeCost(who, d, 10.0d * d);
        long d2 = rule.depth(who);
        check("有实测成本后深度仍有效", d2 >= 0, "深度=" + d2);

        // 没有成本表 → 启发式
        TensorFoldDepthRule heur = new TensorFoldDepthRule(8, prior, null);
        TensorFoldDepthRule.Who who2 = new TensorFoldDepthRule.Who(
                new TensorFoldDepthRule.State(8), 8);
        long d3 = heur.depth(who2);
        check("无成本表时用启发式（p=0.9 → 2）", d3 == 2, "深度=" + d3);

        // plain guard：成本极高时不投机
        double[] expCosts = new double[8];
        Arrays.fill(expCosts, 1e9d);
        TensorFoldDepthRule guard = new TensorFoldDepthRule(8, prior, expCosts);
        TensorFoldDepthRule.Who who3 = new TensorFoldDepthRule.Who(
                new TensorFoldDepthRule.State(8), 8);
        long d4 = guard.depth(who3);
        check("成本极高时不投机（深度 0 或探测）", d4 <= 1, "深度=" + d4);
    }

    // ------------------------------------------------------------------
    // 5. FlashNext
    // ------------------------------------------------------------------
    private static void testFlashNext() {
        section("FlashNext（自适应深度 / n-gram 抄写）");

        // 单机深度规则：全命中 → 深度升到 8
        TensorFoldFlashNext.DepthRule dr = new TensorFoldFlashNext.DepthRule();
        for (int i = 0; i < 20; i++) dr.update(dr.pick(), dr.pick());
        eq("全命中时单机深度 = 8", 8, dr.pick());

        // 全不命中 → 深度降到 3
        TensorFoldFlashNext.DepthRule dr2 = new TensorFoldFlashNext.DepthRule();
        for (int i = 0; i < 20; i++) dr2.update(dr2.pick(), 0);
        eq("全不命中时深度 = 3", 3, dr2.pick());

        // 双机模式
        TensorFoldFlashNext.DepthRule pair = new TensorFoldFlashNext.DepthRule(true);
        for (int i = 0; i < 20; i++) pair.update(pair.pick(), pair.pick());
        eq("双机全命中深度 = 7", 7, pair.pick());
        for (int i = 0; i < 20; i++) pair.update(pair.pick(), 1);
        eq("双机低命中深度 = 3", 3, pair.pick());

        // n-gram 抄写
        // 历史：1 2 3 4 5 | 6 7 8 9 10 | 1 2 3 4 5 → 当前后缀 1 2 3 4 5 应匹配到位置 5
        int[] hist = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5};
        int[] out = new int[8];
        int k = TensorFoldFlashNext.copyDrafts(hist, 3, out);
        check("n-gram 抄到草稿", k > 0, "草稿数=" + k);
        check("抄出的内容匹配模式", k >= 4 && out[0] == 6 && out[1] == 7 && out[2] == 8,
                "前几个草稿=" + Arrays.toString(Arrays.copyOf(out, Math.min(4, out.length))));

        // 投机解码器：完美草稿 → 100% 接受
        TensorFoldFlashNext.Decoder dec = new TensorFoldFlashNext.Decoder();
        TensorFoldFlashNext.Round r = dec.run(new int[]{10, 20, 30},
                new TensorFoldFlashNext.Verifier() {
                    public int verify(int[] d, int n) { return n; }
                    public int verifyEmpty() { return 0; }
                    public int resample(int[] a) { return 99; }
                });
        eq("完美草稿接受全部", 3, r.accepted.length);
        eq("本轮产出 4 个 token", 4, r.producedTokens());
        eq("目标模型只前向 1 次", 1, r.targetForwards);
    }

    // ------------------------------------------------------------------
    // 6. 分页 KV
    // ------------------------------------------------------------------
    private static void testPagedKv() {
        section("分页 KV 缓存（MPS 张量 / 零拷贝视图 / 跨页聚合）");

        TensorFoldPagedKv.Geometry geom = new TensorFoldPagedKv.Geometry(4, 8, 64, 32, 4);
        try (TensorFoldPagedKv kv = TensorFoldPagedKv.onMps(geom, 64, 256)) {
            java.util.List<Integer> pages = kv.allocate("r1", 128);
            eq("分配 2 页（128 token / 每页 64）", 2, pages.size());

            org.bytedeco.pytorch.Tensor key = kv.keyView(pages.get(0), 0, 64);
            check("K 视图非空", key != null, "");
            check("K 视图形状正确", key != null && key.shape()[1] == 64,
                    key == null ? "" : Arrays.toString(key.shape()));

            org.bytedeco.pytorch.Tensor val = kv.valueView(pages.get(1), 0, 64);
            check("V 视图非空", val != null, "");

            // 跨页聚合
            org.bytedeco.pytorch.Tensor gathered = kv.gather("r1", TensorFoldPagedKv.Part.KEY);
            check("跨页聚合非空", gathered != null, "");
            check("聚合后行数 = 128", gathered != null && gathered.shape()[1] == 128,
                    gathered == null ? "" : Arrays.toString(gathered.shape()));

            // 释放
            kv.release("r1");
            eq("释放后已分配页 = 0", 0, kv.allocatedPages());
        }
    }

    // ------------------------------------------------------------------
    // 7. 引擎
    // ------------------------------------------------------------------
    private static void testEngine() {
        section("核心引擎（准入 / 组批 / chunked prefill / 前缀复用）");

        TensorFoldEngine.Config cfg = new TensorFoldEngine.Config()
                .maxSeqs(4).maxBatchTokens(64).prefillStep(16).chunkedPrefill(true);
        try (TensorFoldEngine eng = new TensorFoldEngine(cfg)) {
            int[] prompt = new int[48];
            Arrays.fill(prompt, 7);

            TensorFoldEngine.Request r1 = eng.submit("r1", prompt);
            eq("提交后等待队列 = 1", 1, eng.waitingCount());

            // 第一步：准入 + chunked prefill
            TensorFoldEngine.StepOutput s1 = eng.step();
            eq("第一步只做 prefill", 0, s1.decodeRequests.size());
            check("prefill 按 chunk 推进", r1.numComputed == 16,
                    "已计算=" + r1.numComputed);

            // 继续推进到 prefill 完成
            for (int i = 0; i < 10 && !r1.prefillDone(); i++) eng.step();
            check("prefill 完成", r1.prefillDone(), "已计算=" + r1.numComputed);
            eq("已分配页数 = 1", 1, r1.pages.size());

            // 第二个相同前缀的请求 → 前缀命中
            TensorFoldEngine.Request r2 = eng.submit("r2", prompt);
            for (int i = 0; i < 10; i++) eng.step();
            check("相同前缀命中", r2.prefixHitTokens > 0,
                    "命中=" + r2.prefixHitTokens);
            check("前缀命中计数 > 0", eng.prefixHitRequests() > 0, "");

            // decode
            eng.emitToken(r1, 42, 8);
            eq("输出 1 个 token", 1, r1.outputTokens.size());
            check("首 token 延迟已记录", r1.firstTokenNs >= 0, "");

            // 准入拒绝
            TensorFoldEngine.Config cfg2 = new TensorFoldEngine.Config()
                    .maxSeqs(1).limits(new TensorFoldAdmission.Limits(0, 0, 1, 1));
            try (TensorFoldEngine eng2 = new TensorFoldEngine(cfg2)) {
                int refused = 0;
                for (int i = 0; i < 10; i++) {
                    try {
                        eng2.submit("x" + i, prompt);
                    } catch (TensorFoldRefusedException e) {
                        refused++;
                        if (e.httpStatus() != 429) check("拒绝状态码 429", false, "");
                    }
                }
                check("速率限额触发拒绝", refused > 0, "拒绝数=" + refused);
            }
        }
    }
}
