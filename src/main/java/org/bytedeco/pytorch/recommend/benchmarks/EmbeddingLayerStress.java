/*
 * EmbeddingLayer 专项压测 —— 覆盖本次「LinkedHashMap → ModuleDictImpl」
 * 改造后的全部代码路径。
 *
 * <p>重点覆盖：</p>
 * <ol>
 *   <li><b>keys() 迭代</b>：此前写成 {@code embeddingTables.keys().begin()}
 *       与 {@code embeddingTables.keys().end()} 两次独立调用，
 *       得到两个不同的临时 {@code StringVector}，迭代器越界 →
 *       {@code Iterator.get()} 返回 null → NPE。
 *       本探针强制走「未知特征」分支（缺失 sparse / 缺失 sequence），
 *       该分支正是触发 keys() 迭代的地方。</li>
 *   <li><b>get(embedKey)</b>：ModuleDictImpl.operator[] 走
 *       {@code ModuleAsHelper.recover()} 恢复具体类型，
 *       必须能拿回 {@link EmbeddingImpl} 而非裸 Module。</li>
 *   <li><b>embeddingTables() 快照</b>：经 {@code items()} 导出
 *       key → EmbeddingImpl 映射。</li>
 *   <li><b>forward / forward3D / getEmbedding / getSequenceEmbedding</b>
 *       全部要拿到有限值、形状正确。</li>
 *   <li><b>反向传播</b>：embedding 梯度非空非零。</li>
 * </ol>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class EmbeddingLayerStress {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private static int passed = 0;
    private static int failed = 0;

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " — " + detail));
        } else {
            failed++;
            System.out.println("  [FAIL] " + name + (detail.isEmpty() ? "" : " — " + detail));
        }
    }

    static boolean allFinite(Tensor t) {
        try {
            return t.isfinite().all().item().toDouble() != 0.0;
        } catch (Throwable e) {
            return false;
        }
    }

    public static void main(String[] args) {
        torch.manual_seed(20260728L);

        final int BATCH = 8;
        final int VOCAB = 64;
        final int EMB = 8;

        System.out.println("=".repeat(72));
        System.out.println(" EmbeddingLayer 专项压测");
        System.out.println("=".repeat(72));

        // ================================================================
        // 1. 基础构造：sparse + sequence 特征
        // ================================================================
        List<Feature> feats = new ArrayList<>();
        feats.add(new SparseFeature("user", VOCAB, EMB));
        feats.add(new SparseFeature("item", VOCAB, EMB));
        feats.add(new SparseFeature("ctx", VOCAB, EMB));
        feats.add(new SequenceFeature("hist", VOCAB, EMB));

        EmbeddingLayer layer = new EmbeddingLayer(feats, EMB, "cpu");

        check("构造成功", layer != null, "");
        check("embeddingTables 数量 = 4 (3 sparse + 1 seq)",
                layer.embeddingTables().size() == 4,
                "实际=" + layer.embeddingTables().size());
        check("表名包含 embed_user", layer.embeddingTables().containsKey("embed_user"), "");
        check("表名包含 embed_seq_hist", layer.embeddingTables().containsKey("embed_seq_hist"), "");

        // 快照里拿到的必须是 EmbeddingImpl（而不是裸 Module）
        EmbeddingImpl userTable = layer.embeddingTables().get("embed_user");
        check("embeddingTables() 返回 EmbeddingImpl 实例",
                userTable instanceof EmbeddingImpl,
                userTable == null ? "null" : userTable.getClass().getSimpleName());
        check("embed_user 权重形状 = (VOCAB, EMB)",
                userTable != null && userTable.weight().size(0) == VOCAB
                        && userTable.weight().size(1) == EMB,
                userTable == null ? "null" : userTable.weight().sizes().toString());

        // ================================================================
        // 2. forward：正常路径
        // ================================================================
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        sparse.put("user", torch.randint(VOCAB, new long[]{BATCH}, new org.bytedeco.pytorch.TensorOptions())
                .toType(org.bytedeco.pytorch.global.torch.ScalarType.Long));
        sparse.put("item", torch.randint(VOCAB, new long[]{BATCH}, new org.bytedeco.pytorch.TensorOptions())
                .toType(org.bytedeco.pytorch.global.torch.ScalarType.Long));
        sparse.put("ctx", torch.randint(VOCAB, new long[]{BATCH}, new org.bytedeco.pytorch.TensorOptions())
                .toType(org.bytedeco.pytorch.global.torch.ScalarType.Long));

        Map<String, Tensor> seq = new LinkedHashMap<>();
        seq.put("hist", torch.randint(VOCAB, new long[]{BATCH, 6}, new org.bytedeco.pytorch.TensorOptions())
                .toType(org.bytedeco.pytorch.global.torch.ScalarType.Long));

        Tensor out = layer.forward(sparse, seq, true);
        check("forward 输出形状 = (BATCH, 3*EMB + EMB) = (8, 32)",
                out.size(0) == BATCH && out.size(1) == 4 * EMB,
                out.sizes().toString());
        check("forward 输出全为有限值", allFinite(out), "");

        // ================================================================
        // 3. ★ 缺失特征分支 —— 触发 keys() 迭代（此前的 NPE 根因）★
        // ================================================================
        Map<String, Tensor> sparseMissing = new LinkedHashMap<>();
        sparseMissing.put("user", sparse.get("user"));
        sparseMissing.put("nosuchfield", sparse.get("item"));
        try {
            Tensor o1 = layer.forward(sparseMissing, seq, true);
            check("缺失 sparse 特征不抛异常（keys() 迭代安全）", o1 != null,
                    o1 == null ? "null" : o1.sizes().toString());
        } catch (Throwable t) {
            check("缺失 sparse 特征不抛异常（keys() 迭代安全）", false,
                    t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        Map<String, Tensor> seqMissing = new LinkedHashMap<>();
        seqMissing.put("nosuchseq", seq.get("hist"));
        try {
            Tensor o2 = layer.forward(sparse, seqMissing, true);
            check("缺失 sequence 特征不抛异常（keys() 迭代安全）", o2 != null,
                    o2 == null ? "null" : o2.sizes().toString());
        } catch (Throwable t) {
            check("缺失 sequence 特征不抛异常（keys() 迭代安全）", false,
                    t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        // 重复触发（warned 集合命中后不再打印，但仍会走 forward 主路径）
        try {
            layer.forward(sparseMissing, seqMissing, true);
            check("重复缺失特征调用仍然安全", true, "");
        } catch (Throwable t) {
            check("重复缺失特征调用仍然安全", false, t.toString());
        }

        // ================================================================
        // 4. 全部特征缺失 → 抛 IllegalArgumentException（预期路径）
        // ================================================================
        Map<String, Tensor> allMissing = new LinkedHashMap<>();
        allMissing.put("zzz", sparse.get("user"));
        try {
            layer.forward(allMissing, new LinkedHashMap<>(), true);
            check("全部特征缺失时抛出 IllegalArgumentException", false, "未抛出");
        } catch (IllegalArgumentException e) {
            check("全部特征缺失时抛出 IllegalArgumentException", true, e.getMessage());
        } catch (Throwable t) {
            check("全部特征缺失时抛出 IllegalArgumentException", false,
                    t.getClass().getSimpleName() + ": " + t.getMessage());
        }

        // ================================================================
        // 5. forward3D（field 维）
        // ================================================================
        Tensor out3d = layer.forward3D(sparse, seq);
        // forward3D 覆盖全部 4 个 field（3 sparse + 1 seq）
        check("forward3D 输出形状 = (BATCH, 4, EMB)",
                out3d.size(0) == BATCH && out3d.size(1) == 4 && out3d.size(2) == EMB,
                out3d.sizes().toString());
        check("forward3D 输出全为有限值", allFinite(out3d), "");

        // ================================================================
        // 6. 单特征取值 API
        // ================================================================
        Tensor single = layer.getEmbedding("user", sparse.get("user"));
        check("getEmbedding 输出形状 = (BATCH, EMB)",
                single.size(0) == BATCH && single.size(1) == EMB,
                single.sizes().toString());

        Tensor singleSeq = layer.getSequenceEmbedding("hist", seq.get("hist"));
        // getSequenceEmbedding 返回未 pooling 的 (BATCH, SEQ_LEN, EMB)
        check("getSequenceEmbedding 输出形状 = (BATCH, SEQ_LEN, EMB)",
                singleSeq.size(0) == BATCH && singleSeq.size(1) == 6 && singleSeq.size(2) == EMB,
                singleSeq.sizes().toString());

        // ================================================================
        // 7. 反向传播：梯度非空非零
        // ================================================================
        try {
            Tensor loss = layer.forward(sparse, seq, true).sum();
            loss.backward();
            boolean anyGrad = false;
            var params = layer.named_parameters();
            for (int i = 0; i < params.size(); i++) {
                Tensor p = params.get(i).multiply();
                if (p == null || p.isNull()) continue;
                Tensor g = p.grad();
                if (g != null && !g.isNull() && g.numel() > 0) {
                    double nz = g.ne(new org.bytedeco.pytorch.Scalar(0.0)).any().item().toDouble();
                    if (nz != 0.0) {
                        anyGrad = true;
                        break;
                    }
                }
            }
            check("反向传播后 embedding 梯度非空非零", anyGrad, "");
        } catch (Throwable t) {
            check("反向传播后 embedding 梯度非空非零", false, t.toString());
        }

        // ================================================================
        // 8. 共享 embedding（sharedWith）
        // ================================================================
        List<Feature> sharedFeats = new ArrayList<>();
        sharedFeats.add(new SparseFeature("a", VOCAB, EMB));
        sharedFeats.add(new SparseFeature("b", VOCAB, EMB, "embed_a", null));
        EmbeddingLayer sharedLayer = new EmbeddingLayer(sharedFeats, EMB, "cpu");
        check("共享特征只建一张表",
                sharedLayer.embeddingTables().size() == 1,
                "实际=" + sharedLayer.embeddingTables().size());

        // ================================================================
        // 9. 越界索引被 clamp
        // ================================================================
        Map<String, Tensor> oob = new LinkedHashMap<>();
        Tensor bigIdx = torch.tensor(new long[]{VOCAB + 100, 0, 5, VOCAB + 50},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long)));
        oob.put("user", bigIdx);
        try {
            Tensor o3 = layer.forward(oob, new LinkedHashMap<>(), true);
            check("越界索引被 clamp 且输出有限", o3 != null && allFinite(o3), "");
        } catch (Throwable t) {
            check("越界索引被 clamp 且输出有限", false, t.toString());
        }

        // ================================================================
        // 10. 反复构造 / 释放（GC 压力下的稳定性）
        // ================================================================
        boolean gcStable = true;
        String gcMsg = "";
        for (int i = 0; i < 20; i++) {
            try {
                EmbeddingLayer tmp = new EmbeddingLayer(feats, EMB, "cpu");
                Map<String, Tensor> m = new LinkedHashMap<>();
                m.put("user", torch.randint(VOCAB, new long[]{BATCH},
                        new org.bytedeco.pytorch.TensorOptions())
                        .toType(org.bytedeco.pytorch.global.torch.ScalarType.Long));
                m.put("nosuch", m.get("user"));
                tmp.forward(m, new LinkedHashMap<>(), true);
                if (i % 5 == 0) {
                    System.gc();
                }
            } catch (Throwable t) {
                gcStable = false;
                gcMsg = "iter " + i + ": " + t;
                break;
            }
        }
        check("20 轮构造 + GC 压力下稳定", gcStable, gcMsg);

        System.out.println("=".repeat(72));
        System.out.printf(" 通过 %d / 失败 %d%n", passed, failed);
        System.out.println("=".repeat(72));
        if (failed > 0) {
            System.exit(1);
        }
    }
}
