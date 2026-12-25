package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

/**
 * 「扩展目录二」：补齐 {@link MultiFormatExportVerify} / {@link ExtendedCatalog} /
 * {@link LayerCatalog} 之外的推荐模型，使全量清单覆盖
 * {@code recommend/models} 下所有可独立建模 / 推理的模型。
 *
 * <p>只收录<b>有独立 forward 语义</b>的模型；纯工具类
 * （{@code SemanticID}、{@code ConstrainedBeamSearch}）与不产出 Tensor 的
 * 辅助层不在此列。</p>
 */
final class ExtendedCatalog2 {

    private ExtendedCatalog2() { }

    private static final int BATCH = MultiFormatExportVerify.BATCH;
    private static final int VOCAB = MultiFormatExportVerify.VOCAB;
    private static final int EMB = MultiFormatExportVerify.EMB;
    private static final int SEQ_LEN = MultiFormatExportVerify.SEQ_LEN;
    private static final String DEVICE = MultiFormatExportVerify.DEVICE;

    static List<Map.Entry<String, MultiFormatExportVerify.Case>> build() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> list = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : generative()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : multiTask()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : matching()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : ranking()) list.add(e);
        return list;
    }

    // =================================================================
    // generative
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> generative() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("generative/HLLM", new MultiFormatExportVerify.Case() {
            public Module build() {
                // ★ itemEmbeddings 不能传 null ★
                //
                // HLLM 的构造函数会检查
                //   itemEmbeddings.size(0) == vocabSize
                //   itemEmbeddings.size(1) == dModel
                // 传 null 会直接 NPE：
                //   'Cannot invoke "org.bytedeco.pytorch.Tensor.size(long)"
                //    because "itemEmbeddings" is null'
                //
                // 这里给一张 [VOCAB, EMB] 的随机表（与 LayerCatalog 同一思路）。
                return new org.bytedeco.pytorch.recommend.models.generative.HLLM(
                        MultiFormatExportVerify.randnShape(
                                new long[]{VOCAB, EMB}),
                        VOCAB, EMB, 2, 1, SEQ_LEN, 0.0f,
                        false, false, 0, "", 1.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("tokens", MultiFormatExportVerify.randint(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"tokens"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.HLLM) m)
                        .forward(x.get("tokens"));
            }
        }));

        l.add(e("generative/HSTU", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.generative.HSTU(VOCAB);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("tokens", MultiFormatExportVerify.randint(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"tokens"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.HSTU) m)
                        .forward(x.get("tokens"));
            }
        }));

        // OneRec / OneRecV2 / OpenOneRec 共用「层级量化 + 因果解码」结构，
        // 差别在层次化实现（hist/gen 双塔 vs 单塔）。
        String[] semantic = {"OneRec", "OneRecV2", "OpenOneRec"};
        for (String name : semantic) {
            l.add(e("generative/" + name, new MultiFormatExportVerify.Case() {
                // ★ token 上界必须按模型真实 vocab 走，不能用全局 VOCAB ★
                //
                // 这三个模型的词表是 SemanticID.vocabSize(numLevels, codebookSize)
                //   = SPECIAL(3) + numLevels * codebookSize
                // 例：OneRec(2, 16) → vocab = 3 + 2*16 = 35
                //
                // 而通用 randint(BATCH, SEQ_LEN) 的上界是全局 VOCAB(=64)，
                // 生成的 token id 会超过 35 → embedding 查表越界：
                //   "index out of range in self
                //    Exception raised from operator() at
                //    aten/src/ATen/native/TensorAdvancedIndexing.cpp:1784"
                //
                // 这是【用例数据不合法】，不是模型 bug —— 必须按模型 vocab 收窄。
                static final int NUM_LEVELS = 2;
                static final int CODEBOOK = 16;
                static final int SID_VOCAB =
                        org.bytedeco.pytorch.recommend.models.generative.SemanticID
                                .vocabSize(NUM_LEVELS, CODEBOOK);

                public Module build() {
                    if (name.equals("OneRec")) {
                        return new org.bytedeco.pytorch.recommend.models.generative.OneRec(
                                NUM_LEVELS, CODEBOOK);
                    } else if (name.equals("OneRecV2")) {
                        return new org.bytedeco.pytorch.recommend.models.generative.OneRecV2(
                                NUM_LEVELS, CODEBOOK);
                    }
                    return new org.bytedeco.pytorch.recommend.models.generative.OpenOneRec(
                            NUM_LEVELS, CODEBOOK);
                }
                public Map<String, Tensor> inputs(Module m) {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("tokens", MultiFormatExportVerify.randintIn(
                            SID_VOCAB, 1234L, BATCH, SEQ_LEN));
                    return x;
                }
                public String[] inputOrder() { return new String[]{"tokens"}; }
                public Tensor forward(Module m, Map<String, Tensor> x) {
                    Tensor t = x.get("tokens");
                    if (m instanceof org.bytedeco.pytorch.recommend.models.generative.OneRec mo) {
                        return mo.forward(t);
                    } else if (m instanceof org.bytedeco.pytorch.recommend.models.generative.OneRecV2 mo) {
                        return mo.forward(t);
                    }
                    return ((org.bytedeco.pytorch.recommend.models.generative.OpenOneRec) m)
                            .forward(t);
                }
            }));
        }

        l.add(e("generative/RQVAE", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.generative.RQVAE(
                        EMB, 2, 16, EMB, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // RQVAE 的编码器吃的是「连续特征向量」（embedDim 维），
                // 不是 token id —— 用 int64 会在 encoder 的 Linear 里报
                // "mat1 and mat2 must have the same dtype, but got Long and Float"。
                x.put("tokens", MultiFormatExportVerify.randn(BATCH, EMB));
                return x;
            }
            public String[] inputOrder() { return new String[]{"tokens"}; }
            public org.bytedeco.pytorch.recommend.MultiTensorAdapter.PartInvoker
                    partInvoker() {
                // RQVAE.forward(Tensor, boolean) 返回 Result（含多个张量），
                // 基类的 forward(Tensor) shim 并没有实现，必须显式给调用器。
                return (inner, parts) -> ((org.bytedeco.pytorch.recommend.models.generative
                        .RQVAE) inner).forward(parts[0], false).quantized;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.RQVAE) m)
                        .forward(x.get("tokens"), false).quantized;
            }
        }));

        l.add(e("generative/VectorQuantizer", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.generative.VectorQuantizer(
                        16, EMB);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("feat", MultiFormatExportVerify.randn(BATCH, EMB));
                return x;
            }
            public String[] inputOrder() { return new String[]{"feat"}; }
            public org.bytedeco.pytorch.recommend.MultiTensorAdapter.PartInvoker
                    partInvoker() {
                // VectorQuantizer.forward(Tensor, boolean) 带一个标量参数，
                // 反射的「参数个数 == 张量个数」匹配不到，必须给自定义调用器。
                return (inner, parts) -> ((org.bytedeco.pytorch.recommend.models.generative
                        .VectorQuantizer) inner).forward(parts[0], false).quantized;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.VectorQuantizer) m)
                        .forward(x.get("feat"), false).quantized;
            }
        }));

        l.add(e("generative/ResidualVectorQuantizer", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.generative.ResidualVectorQuantizer(
                        new int[]{16, 16}, EMB);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("feat", MultiFormatExportVerify.randn(BATCH, EMB));
                return x;
            }
            public String[] inputOrder() { return new String[]{"feat"}; }
            public org.bytedeco.pytorch.recommend.MultiTensorAdapter.PartInvoker
                    partInvoker() {
                // ResidualVectorQuantizer.forward(Tensor, boolean) 同样带标量参数。
                return (inner, parts) -> ((org.bytedeco.pytorch.recommend.models.generative
                        .ResidualVectorQuantizer) inner).forward(parts[0], false).quantized;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.ResidualVectorQuantizer) m)
                        .forward(x.get("feat"), false).quantized;
            }
        }));

        return l;
    }

    // =================================================================
    // multi_task
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> multiTask() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("multi_task/MetaHeac", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.MetaHeac(
                        MultiFormatExportVerify.sparseFeats(4),
                        java.util.List.of("classification", "regression"));
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = MultiFormatExportVerify.featMap(
                        MultiFormatExportVerify.sparseFeats(4));
                // taskIdx 是 MetaHeac.forward(Map, Tensor) 的第二个参数，
                // 必须作为「附加输入」一起进导出图，否则回读时缺参数。
                x.put("taskIdx", MultiFormatExportVerify.zeros(BATCH));
                return x;
            }
            public String[] extraKeys() { return new String[]{"taskIdx"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> out =
                        ((org.bytedeco.pytorch.recommend.models.multi_task.MetaHeac) m)
                                .forward(x, x.get("taskIdx"));
                return out.values().iterator().next();
            }
        }));

        l.add(e("multi_task/SingleTaskModel", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.SingleTaskModel(
                        MultiFormatExportVerify.sparseFeats(4),
                        java.util.List.of("classification"));
            }
            public Map<String, Tensor> inputs(Module m) {
                return MultiFormatExportVerify.featMap(
                        MultiFormatExportVerify.sparseFeats(4));
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.SingleTaskModel) m)
                        .forward(x);
            }
        }));

        return l;
    }

    // =================================================================
    // matching
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> matching() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("matching/FaceBookDSSM", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.FaceBookDSSM(
                        MultiFormatExportVerify.sparseFeats(2, "u_"),
                        MultiFormatExportVerify.sparseFeats(2, "p_"),
                        MultiFormatExportVerify.sparseFeats(2, "n_"));
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(MultiFormatExportVerify.featMap(
                        MultiFormatExportVerify.sparseFeats(2, "u_")));
                x.putAll(MultiFormatExportVerify.featMap(
                        MultiFormatExportVerify.sparseFeats(2, "p_")));
                x.putAll(MultiFormatExportVerify.featMap(
                        MultiFormatExportVerify.sparseFeats(2, "n_")));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.FaceBookDSSM) m)
                        .forwardPair(x)[0];
            }
        }));

        l.add(e("matching/MindCapsuleNetwork", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.MindCapsuleNetwork(
                        EMB, 4, EMB, 3, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("feat", MultiFormatExportVerify.randn(BATCH, EMB));
                return x;
            }
            public String[] inputOrder() { return new String[]{"feat"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.MindCapsuleNetwork) m)
                        .forward(x.get("feat"));
            }
        }));

        return l;
    }

    // =================================================================
    // ranking
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> ranking() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("ranking/TransformerDCN", new MultiFormatExportVerify.Case() {
            public Module build() {
                // 预训练 item embedding / item-tag 关联表。
                int numItems = 64;
                int tagsLen = 4;
                float[] pretrainedEmb = new float[(int) (numItems * 8L)];
                for (int i = 0; i < pretrainedEmb.length; i++) {
                    pretrainedEmb[i] = (i % 17) * 0.01f;
                }
                long[] itemTags = new long[(int) (numItems * (long) tagsLen)];
                for (int i = 0; i < itemTags.length; i++) itemTags[i] = i % 8;
                return new org.bytedeco.pytorch.recommend.models.ranking.TransformerDCN(
                        64L, 8L, 8L, 8L, 4L, 4L, 8L, (long) numItems, tagsLen,
                        pretrainedEmb, itemTags);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("history", MultiFormatExportVerify.randint(BATCH, SEQ_LEN));
                x.put("target", MultiFormatExportVerify.randint(BATCH));
                x.put("mask", MultiFormatExportVerify.randint(BATCH, SEQ_LEN));
                x.put("likes", MultiFormatExportVerify.randintHigh(4, BATCH));
                x.put("views", MultiFormatExportVerify.randintHigh(4, BATCH));
                return x;
            }
            public String[] inputOrder() {
                return new String[]{"history", "target", "mask", "likes", "views"};
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.TransformerDCN) m)
                        .forward(x.get("history"), x.get("target"), x.get("mask"),
                                x.get("likes"), x.get("views"));
            }
        }));

        return l;
    }

    // =================================================================
    // helpers
    // =================================================================

    private static Map.Entry<String, MultiFormatExportVerify.Case> e(
            String key, MultiFormatExportVerify.Case c) {
        return new java.util.AbstractMap.SimpleImmutableEntry<>(key, c);
    }
}
