package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

/**
 * 「扩展目录」：把 {@link MultiFormatExportVerify} 里尚未覆盖的推荐模型
 * 补齐到全量。
 *
 * <p>和 {@code MultiFormatExportVerify.catalog()} 的区别：这里只放
 * 新增的模型用例，两边合并后才是全量清单。</p>
 */
final class ExtendedCatalog {

    private ExtendedCatalog() { }

    // MultiFormatExportVerify 里的常量（通过静态引用访问）
    private static final int BATCH = MultiFormatExportVerify.BATCH;
    private static final int VOCAB = MultiFormatExportVerify.VOCAB;
    private static final int EMB = MultiFormatExportVerify.EMB;
    private static final int SEQ_LEN = MultiFormatExportVerify.SEQ_LEN;
    private static final int NUM_CONCEPTS = MultiFormatExportVerify.NUM_CONCEPTS;
    private static final int NRMS_HIST = MultiFormatExportVerify.NRMS_HIST;
    private static final int NRMS_CAND = MultiFormatExportVerify.NRMS_CAND;
    private static final int NRMS_LEN = MultiFormatExportVerify.NRMS_LEN;
    private static final long[] MLP = MultiFormatExportVerify.MLP;
    private static final String DEVICE = MultiFormatExportVerify.DEVICE;

    static List<Map.Entry<String, MultiFormatExportVerify.Case>> build() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> list = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : ranking()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : matching()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : multiTask()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : knowledgeTracing()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : news()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : bio()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : pharma()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : fintech()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : ecommerce()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : shortVideo()) list.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : generative()) list.add(e);
        return list;
    }

    // =================================================================
    // helpers
    // =================================================================

    private static Map.Entry<String, MultiFormatExportVerify.Case> e(
            String key, MultiFormatExportVerify.Case c) {
        return new java.util.AbstractMap.SimpleImmutableEntry<>(key, c);
    }

    private static List<org.bytedeco.pytorch.recommend.basic.features.Feature> sparse(int n) {
        return MultiFormatExportVerify.sparseFeats(n);
    }

    /** 返回 {@code List<SparseFeature>}（某些模型要求具体的子类型）。 */
    private static List<org.bytedeco.pytorch.recommend.basic.features.SparseFeature> sparseF(int n) {
        List<org.bytedeco.pytorch.recommend.basic.features.SparseFeature> l = new ArrayList<>(n);
        for (org.bytedeco.pytorch.recommend.basic.features.Feature f
                : MultiFormatExportVerify.sparseFeats(n)) {
            l.add((org.bytedeco.pytorch.recommend.basic.features.SparseFeature) f);
        }
        return l;
    }

    private static List<org.bytedeco.pytorch.recommend.basic.features.Feature> sparse(int n, String p) {
        return MultiFormatExportVerify.sparseFeats(n, p);
    }

    private static List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> seq(int n) {
        return MultiFormatExportVerify.seqFeats(n);
    }

    private static List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> seq(int n, String p) {
        return MultiFormatExportVerify.seqFeats(n, p);
    }

    private static Map<String, Tensor> featMap(
            List<? extends org.bytedeco.pytorch.recommend.basic.features.Feature> feats) {
        return MultiFormatExportVerify.featMap(feats);
    }

    private static Map<String, Tensor> seqMap(
            List<? extends org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> feats) {
        return MultiFormatExportVerify.seqMap(feats);
    }

    private static Tensor randint(int... dims) {
        return MultiFormatExportVerify.randint(dims);
    }

    private static Tensor randintHigh(int high, int... dims) {
        return MultiFormatExportVerify.randintHigh(high, dims);
    }

    private static Tensor randn(int rows, int cols) {
        return MultiFormatExportVerify.randn(rows, cols);
    }

    private static Tensor randn3(int d0, int d1, int d2) {
        return MultiFormatExportVerify.randn3(d0, d1, d2);
    }

    private static Tensor adj() {
        return MultiFormatExportVerify.adjMatrix();
    }

    // =================================================================
    // ranking
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> ranking() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("ranking/AFM", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.AFM(
                        sparseF(4), EMB, 8, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.AFM) m).forward(x);
            }
        }));

        l.add(e("ranking/FNN", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.FNN(
                        sparse(4), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.FNN) m).forward(x);
            }
        }));

        l.add(e("ranking/DCNv2", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.DCNv2(
                        sparse(4), EMB, 2, true, 8, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.DCNv2) m).forward(x);
            }
        }));

        l.add(e("ranking/FatDeepFFM", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.FatDeepFFM(
                        sparse(4), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.FatDeepFFM) m).forward(x);
            }
        }));

        l.add(e("ranking/EDCN", new MultiFormatExportVerify.Case() {
            public Module build() {
                Map<String, Object> mlpParams = new LinkedHashMap<>();
                mlpParams.put("mlpDims", new long[]{16, 8});
                mlpParams.put("dropout", 0.0);
                return new org.bytedeco.pytorch.recommend.models.ranking.EDCN(
                        sparse(4), 2, mlpParams, "attention_pooling", false, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.EDCN) m).forward(x);
            }
        }));

        l.add(e("ranking/ETA", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.ETA(
                        sparse(2), seq(1), EMB, 32, 8, 4, MLP, 0.0f, DEVICE);
            }
            /** ETA 需要「目标物品 id」，用 {@code @target} 后缀标记。 */
            private Tensor targetIds;
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                // 目标物品 id：形状 [batch, 1]（每个样本一个 id）。
                targetIds = org.bytedeco.pytorch.global.torch
                        .tensor(new long[]{1L, 2L, 3L, 4L})
                        .reshape(BATCH, 1).toType(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long);
                return x;
            }
            public Map<String, Tensor> extras(Module m) {
                Map<String, Tensor> t = new LinkedHashMap<>();
                t.put("seq0@target", targetIds);
                return t;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> sp = new LinkedHashMap<>();
                Map<String, Tensor> sq = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() >= 2L) sq.put(en.getKey(), en.getValue());
                    else sp.put(en.getKey(), en.getValue());
                }
                Map<String, Tensor> tgt = new LinkedHashMap<>();
                tgt.put("seq0", targetIds);
                return ((org.bytedeco.pytorch.recommend.models.ranking.ETA) m)
                        .forward(sp, sq, tgt);
            }
        }));

        l.add(e("ranking/GraphSAGE", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.GraphSAGE(
                        8, 16, 2, "mean", 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("features", randn(12, 8));
                x.put("adj", adj());
                return x;
            }
            public String[] inputOrder() { return new String[]{"features", "adj"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.GraphSAGE) m)
                        .forward(x.get("features"), x.get("adj"));
            }
        }));

        l.add(e("ranking/LNN", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.LNN(
                        4, EMB, 8, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // LNN 的 forward 需要 (B, num_fields, embed_dim) 三维输入。
                x.put("x", randn3(BATCH, 4, EMB));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.LNN) m).forward(x.get("x"));
            }
        }));

        l.add(e("ranking/SoftDecisionTree", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.SoftDecisionTree(8, 3, 4, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("x", randn(BATCH, 8));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.SoftDecisionTree) m)
                        .forward(x.get("x"));
            }
        }));

        // ---- 第二批补齐：此前完全未覆盖的独立模型 --------------------------

        l.add(e("ranking/LiquidNetWork", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.LiquidNetWork(
                        sparse(2), seq(1), EMB, 16, 3, new long[]{64L, 32L}, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> sp = new LinkedHashMap<>();
                Map<String, Tensor> sq = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() >= 2L) sq.put(en.getKey(), en.getValue());
                    else sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.ranking.LiquidNetWork) m)
                        .forward(sp, sq);
            }
        }));

        l.add(e("ranking/XGBoostModel", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.XGBoostModel(
                        sparse(4), 6, 8, 8, 128L, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.XGBoostModel) m)
                        .forward(x);
            }
        }));

        l.add(e("ranking/DeepFFMFieldFM", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.DeepFFMFieldFM(
                        EMB, 4, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // DeepFFM 的 forward 需要 (batch, num_fields, embed_dim) 三维输入。
                x.put("embeddings", randn3(BATCH, 4, EMB));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.DeepFFMFieldFM) m)
                        .forward(x.get("embeddings"));
            }
        }));

        l.add(e("ranking/SIM", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.SIM(
                        sparse(2), seq(1), seq(1, "cate"), seq(1, "time"),
                        EMB, 8, "hard", 0.8f, new long[]{64L, 32L}, 0.0f, DEVICE);
            }
            /** SIM 需要「目标物品」map（{@code @target} 后缀）。 */
            private Tensor targetIds;
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                x.putAll(seqMap(seq(1, "cate")));
                x.putAll(seqMap(seq(1, "time")));
                targetIds = org.bytedeco.pytorch.global.torch
                        .tensor(new long[]{1L, 2L, 3L, 4L})
                        .reshape(BATCH, 1).toType(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long);
                return x;
            }
            public Map<String, Tensor> extras(Module m) {
                Map<String, Tensor> t = new LinkedHashMap<>();
                t.put("seq0@target", targetIds);
                return t;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> sp = new LinkedHashMap<>();
                Map<String, Tensor> sq = new LinkedHashMap<>();
                Map<String, Tensor> cate = new LinkedHashMap<>();
                Map<String, Tensor> time = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    String k = en.getKey();
                    if (k.startsWith("cate")) cate.put(k, en.getValue());
                    else if (k.startsWith("time")) time.put(k, en.getValue());
                    else if (en.getValue().dim() >= 2L) sq.put(k, en.getValue());
                    else sp.put(k, en.getValue());
                }
                Map<String, Tensor> tgt = new LinkedHashMap<>();
                tgt.put("seq0", targetIds);
                return ((org.bytedeco.pytorch.recommend.models.ranking.SIM) m)
                        .forward(sp, sq, cate, time, tgt);
            }
        }));

        l.add(e("ranking/MEMBA", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.MEMBA(
                        sparse(2), seq(1), EMB, 16, 2, new long[]{64L, 32L}, 0.0f, DEVICE);
            }
            /** MEMBA 需要目标物品 id（{@code @extra} 形态的第二张量）。 */
            private Tensor targetIdx;
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            public Map<String, Tensor> extras(Module m) {
                Map<String, Tensor> t = new LinkedHashMap<>();
                // 目标物品 id：形状 [batch, 1]。用<b>固定值</b>而不是随机值，
                // 这样「导出 → 重新 build → 回填 → 前向」拿到的目标 id 与
                // 基准前向完全一致（否则数值必然对不上）。
                t.put("targetIdx@extra", org.bytedeco.pytorch.global.torch
                        .tensor(new long[]{1L, 2L, 3L, 4L})
                        .reshape(BATCH, 1).toType(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long));
                return t;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> sp = new LinkedHashMap<>();
                Map<String, Tensor> sq = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() >= 2L) sq.put(en.getKey(), en.getValue());
                    else sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.ranking.MEMBA) m)
                        .forward(sp, sq, targetIdx());
            }
            private Tensor targetIdx() {
                return org.bytedeco.pytorch.global.torch
                        .tensor(new long[]{1L, 2L, 3L, 4L})
                        .reshape(BATCH, 1).toType(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long);
            }
        }));

        return l;
    }

    // =================================================================
    // matching
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> matching() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("matching/NCF", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.NCF(
                        sparse(4), 0, 1, EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.NCF) m).forward(x);
            }
        }));

        l.add(e("matching/STAMP", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.STAMP(
                        seq(1), EMB, 8, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("seq0", randint(BATCH, SEQ_LEN));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.STAMP) m)
                        .forward(x.get("seq0"));
            }
        }));

        l.add(e("matching/YoutubeDNN", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.YoutubeDNN(
                        sparse(2), seq(1), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> sp = new LinkedHashMap<>();
                Map<String, Tensor> sq = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() >= 2L) sq.put(en.getKey(), en.getValue());
                    else sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.matching.YoutubeDNN) m)
                        .forward(sp, sq);
            }
        }));

        l.add(e("matching/SINE", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.SINE(
                        sparse(2), seq(1).get(0), EMB, 4, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            /** 序列索引来自特征字典的 seq0（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"seq0"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 与 FeatureMapAdapter 的分派保持一致：
                // features 只放稀疏特征（dim == 1），序列索引单独作为第二个参数。
                Map<String, Tensor> sp = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() < 2L) sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.matching.SINE) m)
                        .forward(sp, x.get("seq0"));
            }
        }));

        l.add(e("matching/MIND", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.MIND(
                        sparse(2), seq(1).get(0), EMB, 4, 8, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            /** 序列索引来自特征字典的 seq0（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"seq0"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 与 FeatureMapAdapter 的分派保持一致：
                // features 只放稀疏特征（dim == 1），序列索引单独作为第二个参数。
                Map<String, Tensor> sp = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() < 2L) sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.matching.MIND) m)
                        .forward(sp, x.get("seq0"));
            }
        }));

        l.add(e("matching/ComirecDR", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.ComirecDR(
                        sparse(2), seq(1).get(0), EMB, 4, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            /** 序列索引来自特征字典的 seq0（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"seq0"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 与 FeatureMapAdapter 的分派保持一致：
                // features 只放稀疏特征（dim == 1），序列索引单独作为第二个参数。
                Map<String, Tensor> sp = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() < 2L) sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.matching.ComirecDR) m)
                        .forward(sp, x.get("seq0"));
            }
        }));

        l.add(e("matching/ComirecSA", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.ComirecSA(
                        sparse(2), seq(1).get(0), EMB, 4, 2, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(2)));
                x.putAll(seqMap(seq(1)));
                return x;
            }
            /** 序列索引来自特征字典的 seq0（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"seq0"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 与 FeatureMapAdapter 的分派保持一致：
                // features 只放稀疏特征（dim == 1），序列索引单独作为第二个参数。
                Map<String, Tensor> sp = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (en.getValue().dim() < 2L) sp.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.matching.ComirecSA) m)
                        .forward(sp, x.get("seq0"));
            }
        }));

        l.add(e("matching/MAMBA", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.MAMBA(
                        VOCAB, EMB, 8, 1, 16, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("seqTokens", randint(BATCH, SEQ_LEN));
                x.put("positions", randintHigh(SEQ_LEN, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"seqTokens", "positions"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.MAMBA) m)
                        .forward(x.get("seqTokens"), x.get("positions"));
            }
        }));

        // ---- 第二批补齐：此前完全未覆盖的独立模型 --------------------------

        l.add(e("matching/DSSMSENET", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.DSSMSENET(
                        sparse(3, "u"), sparse(3, "i"),
                        new LinkedHashMap<String, Object>(), new LinkedHashMap<String, Object>(),
                        1.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(3, "u")));
                x.putAll(featMap(sparse(3, "i")));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 双塔模型：forward(Map) 内部按 u* / i* 前缀拆分。
                return ((org.bytedeco.pytorch.recommend.models.matching.DSSMSENET) m)
                        .forward(x);
            }
        }));

        l.add(e("matching/YoutubeSBC", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.YoutubeSBC(
                        sparse(3, "u"), sparse(3, "i"), null,
                        new LinkedHashMap<String, Object>(), new LinkedHashMap<String, Object>(),
                        BATCH, 3, 1.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(3, "u")));
                x.putAll(featMap(sparse(3, "i")));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.YoutubeSBC) m)
                        .forward(x);
            }
        }));

        return l;
    }

    // =================================================================
    // multi_task
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> multiTask() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("multi_task/SharedBottom", new MultiFormatExportVerify.Case() {
            public Module build() {
                Map<String, Object> bottom = new LinkedHashMap<>();
                bottom.put("hiddenDims", new long[]{16, 8});
                List<Map<String, Object>> towers = new ArrayList<>();
                for (int i = 0; i < 2; i++) {
                    Map<String, Object> t = new LinkedHashMap<>();
                    t.put("hiddenDims", new long[]{8});
                    towers.add(t);
                }
                return new org.bytedeco.pytorch.recommend.models.multi_task.SharedBottom(
                        sparse(4), List.of("classification", "regression"), bottom, towers, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.SharedBottom) m).forward(x);
            }
        }));

        l.add(e("multi_task/OMoE", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.OMoE(
                        sparse(4), List.of("classification", "regression"), EMB, 2,
                        new long[]{16}, new long[]{8}, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.OMoE) m).forward(x);
            }
        }));

        return l;
    }

    // =================================================================
    // knowledge_tracing
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> knowledgeTracing() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        // --- 单张量输入（概念 + 作答）---
        String[] simple = {"ATDKT", "CSKT", "DKTForget", "DKTPlus", "GKT", "IEKT",
                "MTKT", "PromptKT", "RKT", "RobustKT", "SAKTUnified", "SKVMN",
                "SimpleKT", "SparseKT", "StableKT", "UKT"};
        for (String name : simple) {
            l.add(e("knowledge_tracing/" + name, ktSimple(name)));
        }

        l.add(e("knowledge_tracing/DKVMN", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKVMN(
                        NUM_CONCEPTS, NUM_CONCEPTS, 8, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKVMN) m)
                        .forward(x.get("c"), x.get("r"));
            }
        }));

        l.add(e("knowledge_tracing/DeepIRT", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.DeepIRT(
                        NUM_CONCEPTS, NUM_CONCEPTS, 8, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.DeepIRT) m)
                        .forward(x.get("c"), x.get("r"));
            }
        }));

        l.add(e("knowledge_tracing/QDKT", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.QDKT(
                        NUM_CONCEPTS, NUM_CONCEPTS, EMB, 1, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("q", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"q", "c", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.QDKT) m)
                        .forward(x.get("q"), x.get("c"), x.get("r"));
            }
        }));

        l.add(e("knowledge_tracing/DIMKT", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.DIMKT(
                        NUM_CONCEPTS, EMB, 2, 1, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("c1", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("c2", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("c3", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c1", "c2", "c3", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.DIMKT) m)
                        .forward(x.get("c1"), x.get("c2"), x.get("c3"), x.get("r"));
            }
        }));

        l.add(e("knowledge_tracing/ATKT", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.ATKT(
                        NUM_CONCEPTS);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("skill", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("ans", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"skill", "ans"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.ATKT) m)
                        .forward(x.get("skill"), x.get("ans"));
            }
        }));

        l.add(e("knowledge_tracing/SAINT", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAINT(
                        NUM_CONCEPTS, 8);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("ex", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("cat", randintHigh(8, BATCH, SEQ_LEN));
                x.put("res", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"ex", "cat", "res"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAINT) m)
                        .forward(x.get("ex"), x.get("cat"), x.get("res"));
            }
        }));

        l.add(e("knowledge_tracing/SAINTPlusPlus", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAINTPlusPlus(
                        NUM_CONCEPTS, 8);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("ex", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("cat", randintHigh(8, BATCH, SEQ_LEN));
                x.put("res", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"ex", "cat", "res"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAINTPlusPlus) m)
                        .forward(x.get("ex"), x.get("cat"), x.get("res"));
            }
        }));

        l.add(e("knowledge_tracing/LPKT", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.LPKT(
                        NUM_CONCEPTS, NUM_CONCEPTS, 2, EMB, 4, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("ex", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("act", randintHigh(2, BATCH, SEQ_LEN));
                x.put("ks", randn(BATCH, EMB));
                return x;
            }
            public String[] inputOrder() { return new String[]{"ex", "act", "ks"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.LPKT) m)
                        .forward(x.get("ex"), x.get("act"), x.get("ks"));
            }
        }));

        // ---- 第二批补齐：此前完全未覆盖的独立模型 --------------------------

        l.add(e("knowledge_tracing/ATKTFix", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.ATKTFix(
                        NUM_CONCEPTS, EMB, EMB, EMB, 8, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("skillIds", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("answerIds", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"skillIds", "answerIds"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.ATKTFix) m)
                        .forward(x.get("skillIds"), x.get("answerIds"));
            }
        }));

        return l;
    }

    /** 构造「概念 id + 作答」两输入的知识追踪模型用例。 */
    private static MultiFormatExportVerify.Case ktSimple(String name) {
        return new MultiFormatExportVerify.Case() {
            public Module build() {
                switch (name) {
                    case "ATDKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.ATDKT(
                                NUM_CONCEPTS, EMB, 1, 2, 0.0f, DEVICE);
                    case "CSKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.CSKT(
                                NUM_CONCEPTS, EMB, 2, 1, 0.1f, 0.9f, 0.0f, DEVICE);
                    case "DKTForget":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKTForget(
                                NUM_CONCEPTS, EMB, 1, 0.0f, DEVICE);
                    case "DKTPlus":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKTPlus(
                                NUM_CONCEPTS, EMB, 1, 0.0f, 0.1f, 0.1f, 0.1f, DEVICE);
                    case "GKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.GKT(
                                NUM_CONCEPTS, EMB, 16, 0.0f, "static", DEVICE);
                    case "IEKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.IEKT(
                                NUM_CONCEPTS, EMB, 3, 3, 1, 0.0f, 0.9f, DEVICE);
                    case "MTKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.MTKT(
                                NUM_CONCEPTS, EMB, 2, 1, 0.0f, DEVICE);
                    case "PromptKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.PromptKT(
                                NUM_CONCEPTS, EMB, 2, 1, 0.0f, DEVICE);
                    case "RKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.RKT(
                                NUM_CONCEPTS, EMB, 2, 1, 0.0f, DEVICE);
                    case "RobustKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.RobustKT(
                                NUM_CONCEPTS, EMB, 2, 1, 3, 0.0f, DEVICE);
                    case "SAKTUnified":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAKTUnified(
                                NUM_CONCEPTS, EMB, 2, 1, 0.0f, DEVICE);
                    case "SKVMN":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SKVMN(
                                NUM_CONCEPTS, EMB, 16, 0.0f, DEVICE);
                    case "SimpleKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SimpleKT(
                                NUM_CONCEPTS, EMB, 2, 1, 16, 0.0f, DEVICE);
                    case "SparseKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SparseKT(
                                NUM_CONCEPTS, EMB, 2, 1, 16, 0.0f, 0.1f, DEVICE);
                    case "StableKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.StableKT(
                                NUM_CONCEPTS, EMB, 2, 1, 0.1f, 0.9f, 0.0f, DEVICE);
                    case "UKT":
                        return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.UKT(
                                NUM_CONCEPTS, EMB, 2, 1, 0.0f, DEVICE);
                    default:
                        throw new IllegalArgumentException("未知的 KT 模型: " + name);
                }
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ktForward(name, m, x);
            }
        };
    }

    /** 按名字分发到具体的 KT 模型 forward。 */
    private static Tensor ktForward(String name, Module m, Map<String, Tensor> x) {
        Tensor c = x.get("c");
        Tensor r = x.get("r");
        switch (name) {
            case "ATDKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.ATDKT) m).forward(c, r);
            case "CSKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.CSKT) m).forward(c, r);
            case "DKTForget":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKTForget) m).forward(c, r);
            case "DKTPlus":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKTPlus) m).forward(c, r);
            case "GKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.GKT) m).forward(c, r);
            case "IEKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.IEKT) m).forward(c, r);
            case "MTKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.MTKT) m).forward(c, r);
            case "PromptKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.PromptKT) m).forward(c, r);
            case "RKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.RKT) m).forward(c, r);
            case "RobustKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.RobustKT) m).forward(c, r);
            case "SAKTUnified":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAKTUnified) m).forward(c, r);
            case "SKVMN":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SKVMN) m).forward(c, r);
            case "SimpleKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SimpleKT) m).forward(c, r);
            case "SparseKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SparseKT) m).forward(c, r);
            case "StableKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.StableKT) m).forward(c, r);
            case "UKT":
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.UKT) m).forward(c, r);
            default:
                throw new IllegalArgumentException("未知的 KT 模型: " + name);
        }
    }

    // =================================================================
    // news
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> news() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("news/DKN", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.news.DKN(
                        VOCAB, 64, EMB, EMB, new int[]{2, 3}, 8, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("histWord", randint(BATCH, NRMS_HIST, NRMS_LEN));
                x.put("histEntity", randint(BATCH, NRMS_HIST, NRMS_LEN));
                x.put("candWord", randint(BATCH, NRMS_CAND, NRMS_LEN));
                x.put("candEntity", randint(BATCH, NRMS_CAND, NRMS_LEN));
                return x;
            }
            public String[] inputOrder() {
                return new String[]{"histWord", "histEntity", "candWord", "candEntity"};
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.news.DKN) m)
                        .forward(x.get("histWord"), x.get("histEntity"),
                                 x.get("candWord"), x.get("candEntity"));
            }
        }));

        l.add(e("news/NAML", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.news.NAML(
                        VOCAB, 16, 8);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("histTitle", randint(BATCH, NRMS_HIST, NRMS_LEN));
                x.put("candTitle", randint(BATCH, NRMS_CAND, NRMS_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"histTitle", "candTitle"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.news.NAML) m)
                        .forward(x.get("histTitle"), x.get("candTitle"));
            }
        }));

        l.add(e("news/LSTUR", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.news.LSTUR(
                        VOCAB, 32);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("userIds", randintHigh(32, BATCH));
                x.put("histTokenIds", randint(BATCH, NRMS_HIST, NRMS_LEN));
                x.put("candTokenIds", randint(BATCH, NRMS_CAND, NRMS_LEN));
                return x;
            }
            public String[] inputOrder() {
                return new String[]{"userIds", "histTokenIds", "candTokenIds"};
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.news.LSTUR) m)
                        .forward(x.get("userIds"), x.get("histTokenIds"), x.get("candTokenIds"));
            }
        }));

        l.add(e("news/NPA", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.news.NPA(
                        VOCAB, 32);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("userIds", randintHigh(32, BATCH));
                x.put("histTokenIds", randint(BATCH, NRMS_HIST, NRMS_LEN));
                x.put("candTokenIds", randint(BATCH, NRMS_CAND, NRMS_LEN));
                return x;
            }
            public String[] inputOrder() {
                return new String[]{"userIds", "histTokenIds", "candTokenIds"};
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.news.NPA) m)
                        .forward(x.get("userIds"), x.get("histTokenIds"), x.get("candTokenIds"));
            }
        }));

        return l;
    }

    // =================================================================
    // bio
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> bio() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("bio/DnaSeqCnn", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.bio.DnaSeqCnn(
                        VOCAB, EMB, 8, new int[]{3}, 2, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("ntIds", randint(BATCH, SEQ_LEN));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.bio.DnaSeqCnn) m)
                        .forward(x.get("ntIds"));
            }
        }));

        l.add(e("bio/GeneExpressionMLP", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.bio.GeneExpressionMLP(
                        64, 2, new long[]{32, 16}, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("expression", randn(BATCH, 64));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.bio.GeneExpressionMLP) m)
                        .forward(x.get("expression"));
            }
        }));

        l.add(e("bio/ProteinSeqEncoder", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.bio.ProteinSeqEncoder(
                        VOCAB, SEQ_LEN, EMB, 2, 1, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("residueIds", randint(BATCH, SEQ_LEN));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.bio.ProteinSeqEncoder) m)
                        .forward(x.get("residueIds"));
            }
        }));

        l.add(e("bio/TwinTowerPPI", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.bio.TwinTowerPPI(
                        VOCAB, SEQ_LEN, EMB, 2, 1, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("seqA", randint(BATCH, SEQ_LEN));
                x.put("seqB", randint(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"seqA", "seqB"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.bio.TwinTowerPPI) m)
                        .forward(x.get("seqA"), x.get("seqB"));
            }
        }));

        return l;
    }

    // =================================================================
    // pharma
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> pharma() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("pharma/DeepDTA", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.pharma.DeepDTA(
                        VOCAB, VOCAB, EMB, 8, new int[]{3}, 32, new long[]{16}, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("drugTokens", randint(BATCH, SEQ_LEN));
                x.put("proteinTokens", randint(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"drugTokens", "proteinTokens"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.pharma.DeepDTA) m)
                        .forward(x.get("drugTokens"), x.get("proteinTokens"));
            }
        }));

        l.add(e("pharma/DrugBAN", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.pharma.DrugBAN(
                        VOCAB, VOCAB, EMB, 16, 3, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("drugTokens", randint(BATCH, SEQ_LEN));
                x.put("proteinTokens", randint(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"drugTokens", "proteinTokens"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.pharma.DrugBAN) m)
                        .forward(x.get("drugTokens"), x.get("proteinTokens"));
            }
        }));

        l.add(e("pharma/MolTrans", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.pharma.MolTrans(
                        VOCAB, VOCAB, SEQ_LEN, SEQ_LEN, EMB, 2, 1, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("drugTokens", randint(BATCH, SEQ_LEN));
                x.put("proteinTokens", randint(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"drugTokens", "proteinTokens"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.pharma.MolTrans) m)
                        .forward(x.get("drugTokens"), x.get("proteinTokens"));
            }
        }));

        l.add(e("pharma/GraphDrugEncoder", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.pharma.GraphDrugEncoder(
                        8, 16, 8, 2, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("atomFeatures", randn(12, 8));
                x.put("adj", adj());
                return x;
            }
            public String[] inputOrder() { return new String[]{"atomFeatures", "adj"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.pharma.GraphDrugEncoder) m)
                        .forward(x.get("atomFeatures"), x.get("adj"));
            }
        }));

        return l;
    }

    // =================================================================
    // fintech
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> fintech() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("fintech/FTTransformer", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.fintech.FTTransformer(
                        new int[]{16, 32}, 4, EMB, 2, 1, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("categoricalIds", randintHigh(16, BATCH, 2));
                x.put("continuous", randn(BATCH, 4));
                return x;
            }
            public String[] inputOrder() { return new String[]{"categoricalIds", "continuous"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.fintech.FTTransformer) m)
                        .forward(x.get("categoricalIds"), x.get("continuous"));
            }
        }));

        l.add(e("fintech/TabTransformer", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.fintech.TabTransformer(
                        new int[]{16, 32}, 4, EMB, 2, 1, new long[]{16}, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("categoricalIds", randintHigh(16, BATCH, 2));
                x.put("continuous", randn(BATCH, 4));
                return x;
            }
            public String[] inputOrder() { return new String[]{"categoricalIds", "continuous"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.fintech.TabTransformer) m)
                        .forward(x.get("categoricalIds"), x.get("continuous"));
            }
        }));

        l.add(e("fintech/SequenceRiskModel", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.fintech.SequenceRiskModel(
                        VOCAB, EMB, 2, 1, true, true, new long[]{16}, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("eventIds", randint(BATCH, SEQ_LEN));
                x.put("amounts", randn(BATCH, SEQ_LEN));
                x.put("timeDeltas", randn(BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() {
                return new String[]{"eventIds", "amounts", "timeDeltas"};
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.fintech.SequenceRiskModel) m)
                        .forward(x.get("eventIds"), x.get("amounts"), x.get("timeDeltas"));
            }
        }));

        return l;
    }

    // =================================================================
    // ecommerce
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> ecommerce() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("ecommerce/MultiDomainCTR", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ecommerce.MultiDomainCTR(
                        sparse(4), 3, new long[]{16, 8}, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(4)));
                x.put("domainIds", randintHigh(3, BATCH));
                return x;
            }
            /** 额外张量来自特征字典的 domainIds（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"domainIds"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ecommerce.MultiDomainCTR) m)
                        .forward(x, x.get("domainIds"));
            }
        }));

        l.add(e("ecommerce/WLR", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.shortvideo.WLR(
                        sparse(4), new long[]{16, 8}, 4, false, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.shortvideo.WLR) m).forward(x);
            }
        }));

        // ---- 第二批补齐：此前完全未覆盖的独立模型 --------------------------

        l.add(e("ecommerce/DBMTL", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ecommerce.DBMTL(
                        sparse(4), new long[]{16L, 8L}, new long[]{8L, 4L},
                        0, false, false, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ecommerce.DBMTL) m).forward(x);
            }
        }));

        l.add(e("ecommerce/ESCM2", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ecommerce.ESCM2(
                        sparse(4), new long[]{16L, 8L}, 0, false, false, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ecommerce.ESCM2) m).forward(x);
            }
        }));

        l.add(e("ecommerce/SearchConversion", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ecommerce.SearchConversion(
                        VOCAB, sparse(3), 16, new long[]{16L, 8L}, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // 查询词 id：形状 [batch, query_len]。
                x.put("queryTokenIds", randint(BATCH, 4));
                x.putAll(featMap(sparse(3)));
                return x;
            }
            /** 查询词 id 作为 forward(Tensor, Map) 的第一个参数。 */
            public String[] extraKeys() { return new String[]{"queryTokenIds"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                Map<String, Tensor> item = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> en : x.entrySet()) {
                    if (!"queryTokenIds".equals(en.getKey())) item.put(en.getKey(), en.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.ecommerce.SearchConversion) m)
                        .forward(x.get("queryTokenIds"), item);
            }
        }));

        l.add(e("shortvideo/WLR", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.shortvideo.WLR(
                        sparse(4), new long[]{16, 8}, 4, false, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparse(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.shortvideo.WLR) m).forward(x);
            }
        }));

        return l;
    }

    // =================================================================
    // shortvideo
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> shortVideo() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("shortvideo/D2Q", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.shortvideo.D2Q(
                        sparse(4), 4, new long[]{16, 8}, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(4)));
                x.put("durationBucket", randintHigh(4, BATCH));
                return x;
            }
            /** 额外张量来自特征字典的 durationBucket（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"durationBucket"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.shortvideo.D2Q) m)
                        .forward(x, x.get("durationBucket"));
            }
        }));

        l.add(e("shortvideo/PEPNet", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.shortvideo.PEPNet(
                        sparse(4), 3, 2, EMB, new long[]{16}, new long[]{8}, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparse(4)));
                x.put("scenarioIds", randintHigh(3, BATCH));
                return x;
            }
            /** 额外张量来自特征字典的 scenarioIds（保证导出前 / 回读后是同一份数值）。 */
            public String[] extraKeys() { return new String[]{"scenarioIds"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.shortvideo.PEPNet) m)
                        .forward(x, x.get("scenarioIds"));
            }
        }));

        return l;
    }

    // =================================================================
    // generative
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> generative() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("generative/LLM4Rec", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.generative.LLM4Rec(
                        VOCAB, EMB, 2, 1, 16, MLP, 0.0f, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("seqTokens", randint(BATCH, SEQ_LEN));
                x.put("positions", randintHigh(SEQ_LEN, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"seqTokens", "positions"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.LLM4Rec) m)
                        .forward(x.get("seqTokens"), x.get("positions"));
            }
        }));

        l.add(e("generative/TIGER", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.generative.TIGER(
                        randn(VOCAB, EMB), EMB, 16, 1, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("sequence", randint(BATCH, SEQ_LEN));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.generative.TIGER) m)
                        .forward(x.get("sequence"));
            }
        }));

        return l;
    }
}
