/*
 * EDCN 专项验证 —— 验证与 DIEN 同源的 JavaCPP 类型擦除修复。
 *
 * 背景：ModuleListImpl.get(i) 返回裸基类 Module peer，
 * 而 Module.forwardT_TensorTensor_T **没有** ModuleAsHelper.recover() 包装，
 * 于是直接落到 torch::nn::Module 的基类 shim，返回空元组 → reg.get0() 为 null
 * → 后续运算 SIGSEGV。EDCN 的 regulationModules.get(i) 正是这个模式。
 *
 * 覆盖：
 *   1. 结构：cross / mlp / bridge / regulation 子模块都可见
 *   2. 前向：输出形状正确、非恒定
 *   3. 梯度：cross / mlp / bridge / regulation / embedding 都有非零梯度
 *   4. 多层数：nCrossLayers = 1 / 2 / 3 都能跑
 *   5. 数值健全性：无 NaN / Inf
 *   6. train / eval 一致性
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.TensorHelpers;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.ranking.EDCN;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class EDCNProbe {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    static final String DEV = "cpu";
    static int passed = 0;
    static int failed = 0;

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

    static List<Feature> feats() {
        List<Feature> fs = new ArrayList<>();
        fs.add(new SparseFeature("user_id", 1000L, 8));
        fs.add(new SparseFeature("item_id", 1000L, 8));
        fs.add(new SparseFeature("cat", 50L, 8));
        return fs;
    }

    static Map<String, Tensor> inputs(int B, long seed) {
        Random rnd = new Random(seed);
        long[] uid = new long[B];
        long[] iid = new long[B];
        long[] cat = new long[B];
        for (int b = 0; b < B; b++) {
            uid[b] = rnd.nextInt(1000);
            iid[b] = rnd.nextInt(1000);
            cat[b] = rnd.nextInt(50);
        }
        Map<String, Tensor> m = new LinkedHashMap<>();
        m.put("user_id", torch.tensor(uid));
        m.put("item_id", torch.tensor(iid));
        m.put("cat", torch.tensor(cat));
        return m;
    }

    public static void main(String[] args) {
        System.out.println("############################################################");
        System.out.println("# EDCN 专项验证");
        System.out.println("############################################################");

        testStructure();
        testForwardAndGradient();
        testVariableLayers();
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

    static void testStructure() {
        section("1. EDCN 结构：cross / mlp / bridge / regulation 子模块可见");
        EDCN m = new EDCN(feats(), 3, null, "hadamard_product", true, 1.0f, DEV);
        List<String> mods = moduleKeys(m);
        check("包含 cross_0", mods.stream().anyMatch(k -> k.contains("cross_0")), "共 " + mods.size());
        check("包含 mlp_0", mods.stream().anyMatch(k -> k.contains("mlp_0")), "");
        check("包含 bridge_0", mods.stream().anyMatch(k -> k.contains("bridge_0")), "");
        check("包含 regulation_0", mods.stream().anyMatch(k -> k.contains("regulation_0")), "");
        check("包含 regulation_2（3 层）", mods.stream().anyMatch(k -> k.contains("regulation_2")), "");
        check("包含 embedding", mods.stream().anyMatch(k -> k.contains("embedding")), "");
        check("包含 final_linear", mods.stream().anyMatch(k -> k.contains("final_linear")), "");
    }

    static void testForwardAndGradient() {
        section("2. EDCN 前向与梯度");
        int B = 4;
        EDCN m = new EDCN(feats(), 3, null, "hadamard_product", true, 1.0f, DEV);
        Map<String, Tensor> in = inputs(B, 11L);
        try {
            Tensor out = m.forward(in);
            check("前向输出形状 (B,) = (" + B + ")",
                    out.dim() == 1L && out.size(0) == B,
                    "shape=" + Arrays.toString(out.shape()));
            float[] o = toArr(out);
            boolean nonConst = false;
            for (int i = 1; i < o.length; i++) if (o[i] != o[0]) nonConst = true;
            check("前向输出非恒定", nonConst, "out=" + Arrays.toString(o));

            out.sum().backward();
            double gCross = gradMaxOf(m, "cross_");
            double gMlp = gradMaxOf(m, "mlp_");
            double gReg = gradMaxOf(m, "regulation_");
            double gEmb = gradMaxOf(m, "embedding");
            double gFinal = gradMaxOf(m, "final_linear");
            check("CrossLayer 梯度非零", gCross > 0, "maxGrad=" + gCross);
            check("MLP 梯度非零", gMlp > 0, "maxGrad=" + gMlp);
            check("RegulationModule 梯度非零", gReg > 0, "maxGrad=" + gReg);
            check("embedding 梯度非零", gEmb > 0, "maxGrad=" + gEmb);
            check("final_linear 梯度非零", gFinal > 0, "maxGrad=" + gFinal);
            // 注意：hadamard_product 类型的 BridgeModule 是纯 x.mul(h)，
            // 本就没有可训练参数，所以「无梯度」是正确行为而非缺陷。
            // concatenation 类型才有 Linear，梯度应当非零。
            EDCN concatModel = new EDCN(feats(), 3, null, "concatenation", true, 1.0f, DEV);
            Tensor cout = concatModel.forward(inputs(B, 11L));
            cout.sum().backward();
            double gBridgeConcat = gradMaxOf(concatModel, "bridge_");
            check("BridgeModule(concatenation) 梯度非零", gBridgeConcat > 0, "maxGrad=" + gBridgeConcat);
        } catch (Throwable t) {
            check("前向 + 反向未抛异常", false, "异常: " + t);
        }
    }

    static void testVariableLayers() {
        section("3. EDCN 不同 nCrossLayers 都能跑");
        for (int n : new int[]{1, 2, 3, 5}) {
            EDCN m = new EDCN(feats(), n, null, "hadamard_product", true, 1.0f, DEV);
            try {
                Tensor out = m.forward(inputs(3, 100L + n));
                check("nCrossLayers=" + n + " 前向通过",
                        out.dim() == 1L && out.size(0) == 3,
                        "shape=" + Arrays.toString(out.shape()));
            } catch (Throwable t) {
                check("nCrossLayers=" + n + " 前向通过", false, "异常: " + t);
            }
        }
        // 不同 bridge 类型
        for (String bt : new String[]{"hadamard_product", "pointwise_addition", "concatenation"}) {
            EDCN m = new EDCN(feats(), 2, null, bt, true, 1.0f, DEV);
            try {
                Tensor out = m.forward(inputs(3, 55L));
                check("bridgeType=" + bt + " 前向通过", out.size(0) == 3, "");
            } catch (Throwable t) {
                check("bridgeType=" + bt + " 前向通过", false, "异常: " + t);
            }
        }
        // 关闭 regulation
        EDCN noReg = new EDCN(feats(), 2, null, "hadamard_product", false, 1.0f, DEV);
        try {
            Tensor out = noReg.forward(inputs(3, 77L));
            check("useRegulationModule=false 前向通过", out.size(0) == 3, "");
        } catch (Throwable t) {
            check("useRegulationModule=false 前向通过", false, "异常: " + t);
        }
    }

    static void testNumericalSanity() {
        section("4. EDCN 数值健全性");
        EDCN m = new EDCN(feats(), 3, null, "hadamard_product", true, 1.0f, DEV);
        try {
            Tensor out = m.forward(inputs(6, 2024L));
            float[] o = toArr(out);
            boolean finite = true;
            for (float v : o) if (!Float.isFinite(v)) finite = false;
            check("输出全部有限", finite, "out=" + Arrays.toString(o));

            out.sum().backward();
            boolean gradFinite = true;
            String bad = "";
            org.bytedeco.pytorch.StringTensorDict np = m.named_parameters();
            for (String k : paramKeys(m)) {
                Tensor w = np.get(k);
                if (w == null || w.isNull()) continue;
                Tensor g = w.grad();
                if (g == null || g.isNull()) continue;
                for (float v : toArr(g)) {
                    if (!Float.isFinite(v)) { gradFinite = false; bad = k; break; }
                }
                if (!gradFinite) break;
            }
            check("所有梯度有限", gradFinite, bad);
        } catch (Throwable t) {
            check("数值健全性未抛异常", false, "异常: " + t);
        }
    }

    static void testTrainEval() {
        section("5. EDCN train / eval");
        EDCN m = new EDCN(feats(), 2, null, "hadamard_product", true, 1.0f, DEV);
        Map<String, Tensor> in = inputs(3, 42L);
        try {
            m.eval();
            Tensor e1 = m.forward(in);
            Tensor e2 = m.forward(in);
            float[] a = toArr(e1);
            float[] b = toArr(e2);
            boolean same = true;
            for (int i = 0; i < a.length; i++) if (a[i] != b[i]) same = false;
            check("eval() 两次前向完全一致", same, Arrays.toString(a) + " vs " + Arrays.toString(b));

            m.train(true);
            Tensor t1 = m.forward(in);
            check("train() 前向正常", t1.size(0) == 3, "shape=" + Arrays.toString(t1.shape()));
        } catch (Throwable t) {
            check("train/eval 未抛异常", false, "异常: " + t);
        }
    }
}
