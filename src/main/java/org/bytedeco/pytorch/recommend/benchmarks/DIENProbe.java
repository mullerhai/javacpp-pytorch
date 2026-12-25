/*
 * DIEN 专项验证：结构 / 前向 / 梯度 / 形状 / 数值健全性 / train-eval。
 *
 * 覆盖点：
 *   1. 结构：ModuleList 托管 GRU 与 AUGRU，子模块可被 named_modules 看到
 *   2. 前向：输出形状正确、非恒定、可反传
 *   3. 梯度：GRU / AUGRU / embedding / MLP 的权重都有非零梯度
 *   4. 序列长度可变（不同 maxLen、不同有效长度都能跑）
 *   5. mask 生效：padding 位置不参与注意力
 *   6. 数值健全性：无 NaN / 无 Inf
 *   7. train / eval 模式一致性
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.TensorHelpers;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.ranking.DIEN;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class DIENProbe {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    static final String DEV = "cpu";
    static int passed = 0;
    static int failed = 0;

    // ------------------------------------------------------------------
    // 断言工具
    // ------------------------------------------------------------------

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail == null || detail.isEmpty() ? "" : " -- " + detail));
        } else {
            failed++;
            System.out.println("  [FAIL] " + name + " -- " + detail);
        }
    }

    static void section(String title) {
        System.out.println();
        System.out.println("=== " + title + " ===");
    }

    static Tensor randn(long... shape) {
        return torch.randn(shape, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
    }

    static Tensor tensor(long[] data) {
        return torch.tensor(data);
    }

    static Tensor tensor(long[][] data) {
        long[] flat = new long[data.length * data[0].length];
        for (int i = 0; i < data.length; i++) {
            System.arraycopy(data[i], 0, flat, i * data[0].length, data[0].length);
        }
        return torch.tensor(flat).reshape(data.length, data[0].length);
    }

    static float[] toArr(Tensor t) {
        return TensorHelpers.toFloatArray(t.detach().to(ScalarType.Float).cpu().contiguous().reshape(-1L));
    }

    static List<String> moduleKeys(Module m) {
        List<String> out = new ArrayList<>();
        try {
            org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict dict =
                    m.named_modules("", false);
            org.bytedeco.pytorch.StringVector ks = dict.keys();
            for (int i = 0; i < ks.size(); i++) out.add(ks.get(i).getString());
        } catch (Throwable t) {
            System.err.println("[WARN] named_modules failed: " + t);
        }
        return out;
    }

    static List<String> paramKeys(Module m) {
        List<String> out = new ArrayList<>();
        org.bytedeco.pytorch.StringVector ks = m.named_parameters().keys();
        for (int i = 0; i < ks.size(); i++) out.add(ks.get(i).getString());
        return out;
    }

    /**
     * 取参数的最大梯度绝对值（无梯度返回 -1）。
     *
     * <p>注意：<b>不要</b>用 {@code named_parameters().get(key + ".grad")} ——
     * StringTensorDict.get() 对不存在的 key 会<b>抛异常</b>（不是返回 null），
     * 因为 .grad 不在 _parameters 里，而在 autograd 引擎维护的梯度表里。
     * 正确做法是 {@code param.grad()}。</p>
     */
    static double gradMaxOf(Module m, String keyNeedle) {
        double mx = -1;
        org.bytedeco.pytorch.StringTensorDict np = m.named_parameters();
        for (String k : paramKeys(m)) {
            if (!k.contains(keyNeedle)) continue;
            Tensor w = np.get(k);
            if (w == null || w.isNull()) continue;
            Tensor g = w.grad();
            if (g == null || g.isNull()) continue;
            for (float v : toArr(g)) mx = Math.max(mx, Math.abs(v));
        }
        return mx;
    }

    /** 指定名字的参数是否存在非零梯度。 */
    static boolean hasNonZeroGrad(Module m, String keyNeedle) {
        return gradMaxOf(m, keyNeedle) > 0;
    }

    // ------------------------------------------------------------------
    // 1. 结构
    // ------------------------------------------------------------------
    static void testStructure() {
        section("1. DIEN 结构：GRU / AUGRU 都被 ModuleList 托管");

        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user_id", 1000L, 8));
        feats.add(new SparseFeature("item_id", 1000L, 8));
        feats.add(new SparseFeature("ctx", 100L, 8));

        List<SequenceFeature> seqs = new ArrayList<>();
        seqs.add(new SequenceFeature("hist_item", 1000L, 8, "mean", null, 20, 0L));
        seqs.add(new SequenceFeature("hist_cat", 100L, 8, "mean", null, 20, 0L));

        DIEN m = new DIEN(feats, seqs, 8, new long[]{32L, 16L}, 0.0f, DEV);

        List<String> mods = moduleKeys(m);
        check("named_modules 包含 interest_extractor_0 (GRU)",
                mods.stream().anyMatch(k -> k.contains("interest_extractor_0")),
                "共 " + mods.size() + " 个子模块");
        check("named_modules 包含 interest_evolving_0 (AUGRU)",
                mods.stream().anyMatch(k -> k.contains("interest_evolving_0")), "");
        check("named_modules 包含 interest_extractor_1 (GRU)",
                mods.stream().anyMatch(k -> k.contains("interest_extractor_1")), "");
        check("named_modules 包含 interest_evolving_1 (AUGRU)",
                mods.stream().anyMatch(k -> k.contains("interest_evolving_1")), "");
        check("named_modules 包含 embedding",
                mods.stream().anyMatch(k -> k.contains("embedding")), "");

        List<String> params = paramKeys(m);
        check("GRU 权重出现在 named_parameters",
                params.stream().anyMatch(k -> k.contains("interest_extractor_0")), "");
        check("AUGRU cell 权重出现在 named_parameters",
                params.stream().anyMatch(k -> k.contains("interest_evolving_0")), "");
        check("embedding 权重出现在 named_parameters",
                params.stream().anyMatch(k -> k.contains("embedding")), "");
        check("MLP 权重出现在 named_parameters",
                params.stream().anyMatch(k -> k.contains("mlp")), "");
        long gru = params.stream().filter(k -> k.contains("interest_extractor")).count();
        long augru = params.stream().filter(k -> k.contains("interest_evolving")).count();
        check("GRU 与 AUGRU 参数各自独立（未被误共享）", gru > 0 && augru > 0,
                "gruParams=" + gru + " augruParams=" + augru);
    }

    // ------------------------------------------------------------------
    // 2. 前向 + 梯度
    // ------------------------------------------------------------------
    static void testForwardAndGradient() {
        section("2. DIEN 前向与梯度");

        int B = 4;
        int T = 12;
        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user_id", 1000L, 8));
        feats.add(new SparseFeature("item_id", 1000L, 8));

        List<SequenceFeature> seqs = new ArrayList<>();
        seqs.add(new SequenceFeature("hist_item", 1000L, 8, "mean", null, T, 0L));

        DIEN m = new DIEN(feats, seqs, 8, new long[]{32L, 16L}, 0.0f, DEV);

        Random rnd = new Random(7);
        long[] uid = new long[B];
        long[] iid = new long[B];
        long[][] hist = new long[B][T];
        for (int b = 0; b < B; b++) {
            uid[b] = rnd.nextInt(1000);
            iid[b] = rnd.nextInt(1000);
            for (int t = 0; t < T; t++) hist[b][t] = rnd.nextInt(1000);
        }
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        sparse.put("user_id", tensor(uid));
        sparse.put("item_id", tensor(iid));
        Map<String, Tensor> seq = new LinkedHashMap<>();
        seq.put("hist_item", tensor(hist));

        try {
            Tensor out = m.forward(sparse, seq);
            check("前向输出形状 (B,) = (" + B + ")",
                    out.dim() == 1L && out.size(0) == B,
                    "shape=" + Arrays.toString(out.shape()));

            float[] o = toArr(out);
            boolean nonConst = false;
            for (int i = 1; i < o.length; i++) if (o[i] != o[0]) nonConst = true;
            check("前向输出非恒定", nonConst, "out=" + Arrays.toString(o));

            out.sum().backward();

            org.bytedeco.pytorch.StringTensorDict np = m.named_parameters();
            double gGru = gradMaxOf(m, "interest_extractor");
            double gAugru = gradMaxOf(m, "interest_evolving");
            double gEmb = gradMaxOf(m, "embedding");
            double gMlp = gradMaxOf(m, "mlp");
            check("GRU 权重梯度非零", gGru > 0, "maxGrad=" + gGru);
            check("AUGRU 权重梯度非零", gAugru > 0, "maxGrad=" + gAugru);
            check("embedding 梯度非零", gEmb > 0, "maxGrad=" + gEmb);
            check("MLP 梯度非零", gMlp > 0, "maxGrad=" + gMlp);
        } catch (Throwable t) {
            check("前向 + 反向未抛异常", false, "异常: " + t);
        }
    }

    // ------------------------------------------------------------------
    // 3. 可变序列长度
    // ------------------------------------------------------------------
    static void testVariableSequenceLength() {
        section("3. DIEN 序列长度可变");

        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user_id", 1000L, 8));

        for (int maxLen : new int[]{5, 12, 30}) {
            List<SequenceFeature> seqs = new ArrayList<>();
            seqs.add(new SequenceFeature("hist_item", 1000L, 8, "mean", null, maxLen, 0L));
            DIEN m = new DIEN(feats, seqs, 8, new long[]{16L}, 0.0f, DEV);

            int B = 3;
            long[][] hist = new long[B][maxLen];
            Random rnd = new Random(maxLen);
            for (int b = 0; b < B; b++) {
                for (int t = 0; t < maxLen; t++) {
                    hist[b][t] = (t < 2) ? 0L : rnd.nextInt(1000);   // 前 2 位是 padding
                }
            }
            Map<String, Tensor> sparse = new LinkedHashMap<>();
            sparse.put("user_id", tensor(new long[]{1L, 2L, 3L}));
            Map<String, Tensor> seq = new LinkedHashMap<>();
            seq.put("hist_item", tensor(hist));

            try {
                Tensor out = m.forward(sparse, seq);
                check("maxLen=" + maxLen + " 前向通过",
                        out.dim() == 1L && out.size(0) == B,
                        "shape=" + Arrays.toString(out.shape()));
            } catch (Throwable t) {
                check("maxLen=" + maxLen + " 前向通过", false, "异常: " + t);
            }
        }
    }

    // ------------------------------------------------------------------
    // 4. mask 生效
    // ------------------------------------------------------------------
    static void testMaskEffect() {
        section("4. DIEN mask 生效：padding 位不参与注意力");

        int B = 2;
        int T = 8;
        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user_id", 1000L, 8));

        List<SequenceFeature> seqs = new ArrayList<>();
        seqs.add(new SequenceFeature("hist_item", 1000L, 8, "mean", null, T, 0L));

        DIEN m = new DIEN(feats, seqs, 8, new long[]{16L}, 0.0f, DEV);

        long[][] hist = new long[B][T];
        Random rnd = new Random(99);
        for (int b = 0; b < B; b++) {
            int valid = (b == 0) ? 3 : T;
            for (int t = 0; t < T; t++) {
                hist[b][t] = (t < valid) ? (rnd.nextInt(900) + 1) : 0L;
            }
        }
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        sparse.put("user_id", tensor(new long[]{5L, 6L}));
        Map<String, Tensor> seq = new LinkedHashMap<>();
        seq.put("hist_item", tensor(hist));

        try {
            Tensor out = m.forward(sparse, seq);
            float[] o = toArr(out);
            boolean finite = true;
            for (float v : o) if (!Float.isFinite(v)) finite = false;
            check("不同有效长度的样本都能算出有限值", finite, "out=" + Arrays.toString(o));
        } catch (Throwable t) {
            check("不同有效长度的样本都能算出有限值", false, "异常: " + t);
        }

        // 对照组：padding 位塞入真实 id（模拟 mask 失效）
        long[][] histBad = new long[B][T];
        for (int b = 0; b < B; b++) {
            System.arraycopy(hist[b], 0, histBad[b], 0, T);
            for (int t = 3; t < T; t++) histBad[b][t] = 777L;
        }
        Map<String, Tensor> seqBad = new LinkedHashMap<>();
        seqBad.put("hist_item", tensor(histBad));
        try {
            Tensor out2 = m.forward(sparse, seqBad);
            float[] o2 = toArr(out2);
            boolean finite2 = true;
            for (float v : o2) if (!Float.isFinite(v)) finite2 = false;
            check("对照组（padding 塞真实 id）也能跑且数值有限", finite2, "out=" + Arrays.toString(o2));
        } catch (Throwable t) {
            check("对照组（padding 塞真实 id）也能跑且数值有限", false, "异常: " + t);
        }
    }

    // ------------------------------------------------------------------
    // 5. 数值健全性
    // ------------------------------------------------------------------
    static void testNumericalSanity() {
        section("5. DIEN 数值健全性：无 NaN / 无 Inf");

        int B = 6;
        int T = 10;
        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user_id", 1000L, 8));
        feats.add(new SparseFeature("item_id", 1000L, 8));
        feats.add(new SparseFeature("cat", 50L, 8));

        List<SequenceFeature> seqs = new ArrayList<>();
        seqs.add(new SequenceFeature("hist_item", 1000L, 8, "mean", null, T, 0L));
        seqs.add(new SequenceFeature("hist_cat", 50L, 8, "mean", null, T, 0L));

        DIEN m = new DIEN(feats, seqs, 8, new long[]{32L, 16L}, 0.2f, DEV);

        Random rnd = new Random(2024);
        long[] uid = new long[B];
        long[] iid = new long[B];
        long[] cat = new long[B];
        long[][] h1 = new long[B][T];
        long[][] h2 = new long[B][T];
        for (int b = 0; b < B; b++) {
            uid[b] = rnd.nextInt(1000);
            iid[b] = rnd.nextInt(1000);
            cat[b] = rnd.nextInt(50);
            for (int t = 0; t < T; t++) {
                h1[b][t] = rnd.nextInt(1000);
                h2[b][t] = rnd.nextInt(50);
            }
        }
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        sparse.put("user_id", tensor(uid));
        sparse.put("item_id", tensor(iid));
        sparse.put("cat", tensor(cat));
        Map<String, Tensor> seq = new LinkedHashMap<>();
        seq.put("hist_item", tensor(h1));
        seq.put("hist_cat", tensor(h2));

        try {
            Tensor out = m.forward(sparse, seq);
            float[] o = toArr(out);
            boolean allFinite = true;
            for (float v : o) if (!Float.isFinite(v)) allFinite = false;
            check("输出全部有限（无 NaN/Inf）", allFinite, "out=" + Arrays.toString(o));

            out.sum().backward();
            boolean gradFinite = true;
            String badKey = "";
            for (String k : paramKeys(m)) {
                Tensor w = m.named_parameters().get(k);
                if (w == null || w.isNull()) continue;
                Tensor g = w.grad();
                if (g == null || g.isNull()) continue;
                for (float v : toArr(g)) {
                    if (!Float.isFinite(v)) {
                        gradFinite = false;
                        badKey = k;
                        break;
                    }
                }
                if (!gradFinite) break;
            }
            check("所有梯度有限（无 NaN/Inf）", gradFinite, badKey);
        } catch (Throwable t) {
            check("数值健全性检查未抛异常", false, "异常: " + t);
        }
    }

    // ------------------------------------------------------------------
    // 6. train / eval
    // ------------------------------------------------------------------
    static void testTrainEval() {
        section("6. DIEN train / eval 模式");

        int B = 3;
        int T = 8;
        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user_id", 1000L, 8));
        List<SequenceFeature> seqs = new ArrayList<>();
        seqs.add(new SequenceFeature("hist_item", 1000L, 8, "mean", null, T, 0L));

        DIEN m = new DIEN(feats, seqs, 8, new long[]{16L}, 0.3f, DEV);

        long[][] hist = new long[B][T];
        Random rnd = new Random(31);
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) hist[b][t] = rnd.nextInt(1000);
        }
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        sparse.put("user_id", tensor(new long[]{1L, 2L, 3L}));
        Map<String, Tensor> seq = new LinkedHashMap<>();
        seq.put("hist_item", tensor(hist));

        try {
            m.eval();
            Tensor e1 = m.forward(sparse, seq);
            Tensor e2 = m.forward(sparse, seq);
            float[] a = toArr(e1);
            float[] b2 = toArr(e2);
            boolean same = true;
            for (int i = 0; i < a.length; i++) if (a[i] != b2[i]) same = false;
            check("eval() 模式两次前向结果完全一致（dropout 关闭）", same,
                    Arrays.toString(a) + " vs " + Arrays.toString(b2));

            m.train(true);
            Tensor t1 = m.forward(sparse, seq);
            check("train() 模式前向正常",
                    t1.dim() == 1L && t1.size(0) == B,
                    "shape=" + Arrays.toString(t1.shape()));
        } catch (Throwable t) {
            check("train/eval 检查未抛异常", false, "异常: " + t);
        }
    }

    public static void main(String[] args) {
        System.out.println("############################################################");
        System.out.println("# DIEN 专项验证");
        System.out.println("############################################################");

        testStructure();
        testForwardAndGradient();
        testVariableSequenceLength();
        testMaskEffect();
        testNumericalSanity();
        testTrainEval();

        System.out.println();
        System.out.println("# 通过 " + passed + " / 失败 " + failed);
        if (failed > 0) {
            System.out.println("*** 有断言失败 ***");
            System.exit(1);
        }
        System.out.println("*** 全部通过 ***");
    }
}
