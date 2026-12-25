package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Supplier;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.MultiTensorAdapter;

/**
 * 「第三批目录」：把 {@code recommend/models} 下<b>剩余未覆盖</b>的类
 * 全部补进验证清单。
 *
 * <p>覆盖范围：</p>
 * <ul>
 *   <li>此前完全没进过 catalog 的独立模型（OneRec / HLLM / HSTU 等）；</li>
 *   <li>被宿主模型引用的内部子层（GraphAttentionLayer / MAMBABlock /
 *       DynamicRouter / AttentionLayer 等）—— 这些类本身也是可独立前向的
 *       Module，单独验证能覆盖「权重导出 / 回填 / 前向」这条链路，
 *       而不只是依赖宿主模型间接覆盖。</li>
 * </ul>
 *
 * <p>每个子层都按「张量入口」建模（{@code forward(Tensor...)}），
 * 这样导出器能直接处理，不需要字典适配。</p>
 */
final class LayerCatalog {

    private LayerCatalog() { }

    private static final int BATCH = MultiFormatExportVerify.BATCH;
    private static final int VOCAB = MultiFormatExportVerify.VOCAB;
    private static final int EMB = MultiFormatExportVerify.EMB;
    private static final int NUM_CONCEPTS = MultiFormatExportVerify.NUM_CONCEPTS;
    private static final String DEVICE = MultiFormatExportVerify.DEVICE;

    static List<Map.Entry<String, MultiFormatExportVerify.Case>> build() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : ranking()) l.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : matching()) l.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : multiTask()) l.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : knowledgeTracing()) l.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : generative()) l.add(e);
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : others()) l.add(e);
        return l;
    }

    // =================================================================
    // helpers
    // =================================================================

    private static Map.Entry<String, MultiFormatExportVerify.Case> e(
            String key, MultiFormatExportVerify.Case c) {
        return new java.util.AbstractMap.SimpleImmutableEntry<>(key, c);
    }

    private static Tensor randn(int rows, int cols) {
        return MultiFormatExportVerify.randn(rows, cols);
    }

    private static Tensor randn3(int d0, int d1, int d2) {
        return MultiFormatExportVerify.randn3(d0, d1, d2);
    }

    private static Tensor randn4(int d0, int d1, int d2, int d3) {
        return MultiFormatExportVerify.randnShape(new long[]{d0, d1, d2, d3});
    }

    private static Tensor randint(int... dims) {
        return MultiFormatExportVerify.randint(dims);
    }

    private static Tensor randintHigh(int high, int... dims) {
        return MultiFormatExportVerify.randintHigh(high, dims);
    }

    private static Tensor adj() {
        return MultiFormatExportVerify.adjMatrix();
    }

    /**
     * 构造「单张量入口」的用例：模型 forward 只有<b>一个</b>张量参数。
     *
     * <p>{@code inputOrder()} 返回 {@code null}，表示模型已经是纯张量入口，
     * <b>不需要</b> MultiTensorAdapter 包装 —— 包装成 1 参数反而会因为
     * 「找不到 1 参数 forward」而失败。</p>
     */
    private static MultiFormatExportVerify.Case tensorCase(
            Supplier<Module> build,
            Function<Module, Map<String, Tensor>> input,
            BiFunction<Module, Map<String, Tensor>, Tensor> invoke) {
        return new MultiFormatExportVerify.Case() {
            public Module build() { return build.get(); }
            public Map<String, Tensor> inputs(Module m) { return input.apply(m); }
            public String[] inputOrder() { return null; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return invoke.apply(m, x);
            }
        };
    }

    /**
     * 构造「多张量入口」的用例：模型 forward 有<b>多个</b>张量参数。
     *
     * <p>这时必须用 MultiTensorAdapter 把多个张量拼成单张量入口，
     * {@code inputOrder()} 返回按 forward 参数顺序排列的键名。</p>
     */
    private static MultiFormatExportVerify.Case multiTensorCase(
            Supplier<Module> build,
            Function<Module, Map<String, Tensor>> input,
            BiFunction<Module, Map<String, Tensor>, Tensor> invoke) {
        return multiTensorCaseWith(build, input, invoke, null);
    }

    /**
     * 构造「多张量入口 + 自定义调用器」的用例。
     *
     * @param invoker 自定义调用器：把切分好的张量按模型自己的语义喂进去。
     *                用于 {@code forwardPair} / {@code run} / 含标量参数等
     *                无法用「参数个数匹配 forward」覆盖的形态。
     */
    private static MultiFormatExportVerify.Case multiTensorCaseWith(
            Supplier<Module> build,
            Function<Module, Map<String, Tensor>> input,
            BiFunction<Module, Map<String, Tensor>, Tensor> invoke,
            MultiTensorAdapter.PartInvoker invoker) {
        return new MultiFormatExportVerify.Case() {
            /** 缓存的示例输入，供 inputOrder() 复用。 */
            private Map<String, Tensor> cached;
            public Module build() { return build.get(); }
            public Map<String, Tensor> inputs(Module m) {
                cached = input.apply(m);
                return cached;
            }
            public String[] inputOrder() {
                Map<String, Tensor> src = cached != null ? cached : input.apply(build.get());
                return src.keySet().toArray(new String[0]);
            }
            public MultiTensorAdapter.PartInvoker
                    partInvoker() { return invoker; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return invoke.apply(m, x);
            }
        };
    }

    // =================================================================
    // ranking —— 内部子层
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> ranking() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("ranking/GraphAttentionLayer", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.GraphAttentionLayer(
                        8, 16, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("input", randn(12, 8));
                    x.put("adj", adj());
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.GraphAttentionLayer) m)
                        .forward(x.get("input"), x.get("adj")))));

        l.add(e("ranking/GraphConvolution", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.GraphConvolution(
                        8, 16, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("input", randn(12, 8));
                    x.put("adj", adj());
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.GraphConvolution) m)
                        .forward(x.get("input"), x.get("adj")))));

        l.add(e("ranking/SAGEAggregator", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.SAGEAggregator(
                        8, 16, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("input", randn(12, 8));
                    x.put("adj", adj());
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.SAGEAggregator) m)
                        .forward(x.get("input"), x.get("adj")))));

        l.add(e("ranking/BSTEncoderLayer", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.BSTEncoderLayer(
                        EMB, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    // keyPaddingMask: (batch, seq_len)，1 = 需要屏蔽。
                    x.put("keyPaddingMask", torch.zeros(BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.BSTEncoderLayer) m)
                        .forward(x.get("x"), x.get("keyPaddingMask")))));

        l.add(e("ranking/BilinearInteraction", multiTensorCaseWith(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.BilinearInteraction(
                        EMB, 4, "field_all", DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("f1", randn3(BATCH, 4, EMB));
                    x.put("f2", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> {
                    // BilinearInteraction 暴露的是 forwardPair(f1, f2) -> List<Tensor>，
                    // 取第一对的结果作为输出。
                    java.util.List<Tensor> out =
                            ((org.bytedeco.pytorch.recommend.models.ranking.BilinearInteraction) m)
                                    .forwardPair(x.get("f1"), x.get("f2"));
                    return out.get(0);
                },
                // forwardPair 返回 List<Tensor>（不是单张量），反射分发找不到，
                // 必须用自定义调用器，并固定取第 0 对作为输出（保证可导出）。
                bilinearInvoker())));

        l.add(e("ranking/DINActivationUnit", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.DINActivationUnit(
                        EMB, 8, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    // 激活单元输入是 (batch, seq_len, 4 * embed_dim)。
                    x.put("history", randn3(BATCH, 4, EMB));
                    x.put("target", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.DINActivationUnit) m)
                        .forward(x.get("history"), x.get("target")))));

        l.add(e("ranking/BridgeModule", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.BridgeModule(
                        EMB, "concatenation", DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn(BATCH, EMB));
                    x.put("h", randn(BATCH, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.BridgeModule) m)
                        .forward(x.get("x"), x.get("h")))));

        l.add(e("ranking/LiquidCell", multiTensorCaseWith(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.LiquidCell(
                        EMB, 16, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("hidden", randn(BATCH, 16));
                    x.put("input", randn(BATCH, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.LiquidCell) m)
                        .forward(x.get("hidden"), x.get("input"), 0.5f),
                // LiquidCell.forward(hidden, input, float time) 混入了标量参数，
                // 反射按「参数个数匹配 Tensor 类型的 forward」找不到，
                // 因此用自定义调用器把标量补上。
                liquidCellInvoker())));

        l.add(e("ranking/RankingAUGRUCell", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.RankingAUGRUCell(
                        EMB),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn(BATCH, EMB));
                    x.put("h1", randn(BATCH, EMB));
                    // 注意力分数 a：(batch, 1)
                    x.put("a", randn(BATCH, 1));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.RankingAUGRUCell) m)
                        .forward(x.get("x"), x.get("h1"), x.get("a")))));

        l.add(e("ranking/RankingAUGRU", multiTensorCaseWith(
                () -> new org.bytedeco.pytorch.recommend.models.ranking.RankingAUGRU(
                        EMB, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    // AUGRU 暴露的是 run(history, target, mask) -> Tensor[]。
                    x.put("history", randn3(BATCH, 4, EMB));
                    x.put("target", randn3(BATCH, 4, EMB));
                    x.put("mask", torch.ones(BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.ranking.RankingAUGRU) m)
                        .run(x.get("history"), x.get("target"), x.get("mask"))[1],
                // run(...) 返回 Tensor[]（不是单张量），反射分发找不到，
                // 固定取最后一个（lastHidden）作为输出。
                rankingAugruInvoker())));

        return l;
    }

    // =================================================================
    // matching —— 内部子层
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> matching() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("matching/DynamicRouter", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.matching.DynamicRouter(
                        EMB, 4, 3),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.matching.DynamicRouter) m)
                        .forward(x.get("x")))));

        l.add(e("matching/InterestExtractor", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.matching.InterestExtractor(
                        EMB, 4, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("seqEmb", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.matching.InterestExtractor) m)
                        .forward(x.get("seqEmb")))));

        l.add(e("matching/MAMBABlock", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.matching.MAMBABlock(
                        EMB, 8, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.matching.MAMBABlock) m)
                        .forward(x.get("x")))));

        l.add(e("matching/MindCapsuleNetwork", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.matching.MindCapsuleNetwork(
                        EMB, 4, 8, 3, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.matching.MindCapsuleNetwork) m)
                        .forward(x.get("x")))));

        l.add(e("matching/PointWiseFeedForward", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.matching.PointWiseFeedForward(
                        EMB, 32, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.matching.PointWiseFeedForward) m)
                        .forward(x.get("x")))));

        return l;
    }

    // =================================================================
    // multi_task —— 内部子层
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> multiTask() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("multi_task/AttentionLayer", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.multi_task.AttentionLayer(
                        EMB, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.multi_task.AttentionLayer) m)
                        .forward(x.get("x")))));

        l.add(e("multi_task/MetaEmbedding", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.multi_task.MetaEmbedding(
                        VOCAB, EMB, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randint(BATCH));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.multi_task.MetaEmbedding) m)
                        .forward(x.get("x")))));

        l.add(e("multi_task/MetaLinear", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.multi_task.MetaLinear(
                        EMB, 16, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn(BATCH, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.multi_task.MetaLinear) m)
                        .forward(x.get("x")))));

        l.add(e("multi_task/SingleTaskModel", new MultiFormatExportVerify.Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.SingleTaskModel(
                        MultiFormatExportVerify.sparseFeats(4),
                        List.of("ctr", "cvr"), EMB, new long[]{16L}, new long[]{8L},
                        0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                return MultiFormatExportVerify.featMap(MultiFormatExportVerify.sparseFeats(4));
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.SingleTaskModel) m)
                        .forward(x);
            }
        }));

        return l;
    }

    // =================================================================
    // knowledge_tracing —— 内部子层
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> knowledgeTracing() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("knowledge_tracing/SelfAttentionLayer", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .SelfAttentionLayer(EMB, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .SelfAttentionLayer) m).forward(x.get("x")))));

        l.add(e("knowledge_tracing/StableTransformerBlock", multiTensorCaseWith(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .StableTransformerBlock(EMB, 2, 1.0f, 1.0f, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    x.put("y", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .StableTransformerBlock) m)
                        .forwardPair(x.get("x"), x.get("y")).get0(),
                // forwardPair 返回 std::tuple<Tensor, Tensor>，反射分发找不到，
                // 固定取第 0 个分量作为输出。
                stableTransformerInvoker())));

        l.add(e("knowledge_tracing/RelationAttentionLayer", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .RelationAttentionLayer(EMB, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("q", randn3(BATCH, 4, EMB));
                    x.put("k", randn3(BATCH, 4, EMB));
                    x.put("v", randn3(BATCH, 4, EMB));
                    // relations: (batch, seq_len, seq_len)
                    x.put("relations", randn3(BATCH, 4, 4));
                    // l1 / l2: 层级关系嵌入 (batch, seq_len, embed_dim)
                    x.put("l1", randn3(BATCH, 4, EMB));
                    x.put("l2", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .RelationAttentionLayer) m).forward(
                        x.get("q"), x.get("k"), x.get("v"),
                        x.get("relations"), x.get("l1"), x.get("l2")))));

        return l;
    }

    // =================================================================
    // generative —— 独立模型
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> generative() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("generative/HLLM", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative.HLLM(
                        itemEmbeddings(EMB), VOCAB, EMB, 2, 1, 32, 0.0f, true, true, 64,
                        "sqrt", 0.07f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("seqTokens", randint(BATCH, 4));
                    x.put("timeDiffs", randint(BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative.HLLM) m)
                        .forward(x.get("seqTokens"), x.get("timeDiffs")))));

        l.add(e("generative/HSTU", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative.HSTU(
                        VOCAB, EMB, 2, 1, 8, 8, 32, 0.0f, true, 64, "sqrt", 1.0f,
                        "minutes", true, "none", 1.0f, true, false, 1e-6f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("tokens", randint(BATCH, 4));
                    x.put("timeDiffs", randint(BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative.HSTU) m)
                        .forward(x.get("tokens"), x.get("timeDiffs")))));

        l.add(e("generative/OneRec", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative.OneRec(
                        3, 16, EMB, 2, 1, 32, 0.0, true, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    // OneRec 的词表是 numLevels 个 level 各自的 codebook，
                    // token id 必须落在 [0, numLevels * codebookSize)。
                    x.put("tokens", randintHigh(3 * 16, BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative.OneRec) m)
                        .forward(x.get("tokens")))));

        l.add(e("generative/OneRecV2", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative.OneRecV2(
                        3, 16, EMB, 2, 1, 1, 32, 0.0, true, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("tokens", randintHigh(3 * 16, BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative.OneRecV2) m)
                        .forward(x.get("tokens")))));

        l.add(e("generative/OpenOneRec", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative.OpenOneRec(
                        3, 16, EMB, 2, 1, 32, 0.0, true, true, true, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("tokens", randintHigh(3 * 16, BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative.OpenOneRec) m)
                        .forward(x.get("tokens")))));

        l.add(e("generative/LLM4RecEncoderLayer", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative
                        .LLM4RecEncoderLayer(EMB, 2, 32L, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative
                        .LLM4RecEncoderLayer) m).forward(x.get("x")))));

        l.add(e("generative/HLLMTransformerBlock", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.generative
                        .HLLMTransformerBlock(EMB, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    // relPosBias: (batch, num_heads, seq_len, seq_len)
                    x.put("relPosBias", randn4(BATCH, 2, 4, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.generative
                        .HLLMTransformerBlock) m)
                        .forward(x.get("x"), x.get("relPosBias")))));

        return l;
    }

    // =================================================================
    // 其余家族 —— 内部子层
    // =================================================================

    private static List<Map.Entry<String, MultiFormatExportVerify.Case>> others() {
        List<Map.Entry<String, MultiFormatExportVerify.Case>> l = new ArrayList<>();

        l.add(e("knowledge_tracing/layers/MultiHeadAttention", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .MultiHeadAttention(EMB, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("q", randn3(BATCH, 4, EMB));
                    x.put("k", randn3(BATCH, 4, EMB));
                    x.put("v", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .MultiHeadAttention) m).forward(
                        x.get("q"), x.get("k"), x.get("v")))));

        l.add(e("knowledge_tracing/layers/TransformerLayer", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .TransformerLayer(EMB, 2, 32, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .TransformerLayer) m).forward(x.get("x")))));

        l.add(e("knowledge_tracing/layers/SAINTEncoderBlock", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .SAINTEncoderBlock(EMB, 2, 32, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("inEx", randn3(BATCH, 4, EMB));
                    x.put("inCat", randn3(BATCH, 4, EMB));
                    x.put("inPos", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .SAINTEncoderBlock) m).forward(
                        x.get("inEx"), x.get("inCat"), x.get("inPos")))));

        l.add(e("knowledge_tracing/layers/SAINTDecoderBlock", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .SAINTDecoderBlock(EMB, 2, 32, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("inRes", randn3(BATCH, 4, EMB));
                    x.put("inPos", randn3(BATCH, 4, EMB));
                    x.put("enOut", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .SAINTDecoderBlock) m).forward(
                        x.get("inRes"), x.get("inPos"), x.get("enOut")))));

        l.add(e("knowledge_tracing/layers/ConeAttention", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .ConeAttention(EMB, 2, 1.0f, 1.0f, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("q", randn3(BATCH, 4, EMB));
                    x.put("k", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .ConeAttention) m).forward(x.get("q"), x.get("k")))));

        l.add(e("knowledge_tracing/layers/DistanceBiasMultiHeadAttention", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .DistanceBiasMultiHeadAttention(EMB, 2, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .DistanceBiasMultiHeadAttention) m).forward(x.get("x")))));

        l.add(e("knowledge_tracing/layers/EraseAddGate", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .EraseAddGate(EMB, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    x.put("eraseVector", randn3(BATCH, 4, EMB));
                    x.put("addVector", randn3(BATCH, 4, EMB));
                    x.put("attention", torch.ones(BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .EraseAddGate) m).forward(x.get("x"), x.get("eraseVector"),
                        x.get("addVector"), x.get("attention")))));

        l.add(e("knowledge_tracing/layers/InteractionEmbedding", multiTensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .InteractionEmbedding(NUM_CONCEPTS, EMB, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("conceptIds", randintHigh(NUM_CONCEPTS, BATCH, 4));
                    x.put("responses", randintHigh(2, BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .InteractionEmbedding) m).forward(
                        x.get("conceptIds"), x.get("responses")))));

        l.add(e("knowledge_tracing/layers/CosinePositionalEmbedding", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .CosinePositionalEmbedding(EMB, 32, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers
                        .CosinePositionalEmbedding) m).forward(x.get("x")))));

        // 注意：LearnablePositionalEmbedding.forward(long seqLen) 的参数是
        // **标量**而不是张量，它的输出完全由 seqLen 决定（没有真正的张量输入），
        // 无法作为「张量入口」模型导出。这里刻意不收录 —— 它由宿主模型
        // （SAINT / StableKT 等）间接覆盖权重导出与前向。

        l.add(e("news/layers/NewsEncoder", multiTensorCaseWith(
                () -> new org.bytedeco.pytorch.recommend.models.news.layers
                        .NewsEncoder(VOCAB, EMB, 2, 16, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("tokenIds", randintHigh(VOCAB, BATCH, 4));
                    x.put("mask", torch.ones(BATCH, 4));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.news.layers
                        .NewsEncoder) m).forward(x.get("tokenIds"), x.get("mask")),
                // NewsEncoder 同时有 forward(tokenIds) 与 forward(tokenIds, mask)
                // 两个重载，反射按「参数个数」匹配会挑中前者（语义不同：
                // 前者自己构造 pad mask，后者用传入的 mask）。
                // 显式指定用 mask 那一路，保证 eager 与回读完全一致。
                (inner, parts) -> ((org.bytedeco.pytorch.recommend.models.news.layers
                        .NewsEncoder) inner).forward(parts[0], parts[1]))));

        l.add(e("news/layers/UserEncoder", tensorCase(
                () -> new org.bytedeco.pytorch.recommend.models.news.layers
                        .UserEncoder(EMB, 2, 16, 0.0f, DEVICE),
                m -> {
                    Map<String, Tensor> x = new LinkedHashMap<>();
                    x.put("x", randn3(BATCH, 4, EMB));
                    return x;
                },
                (m, x) -> ((org.bytedeco.pytorch.recommend.models.news.layers
                        .UserEncoder) m).forward(x.get("x")))));

        return l;
    }

    /** 生成随机 item embedding 表（HLLM / HSTU 这类需要外部物品嵌入的模型）。 */
    private static Tensor itemEmbeddings(int dim) {
        return MultiFormatExportVerify.randnShape(new long[]{VOCAB, dim});
    }

    // =================================================================
    // 自定义调用器工厂
    //
    // 这些模型的前向无法用「按参数个数匹配 forward(Tensor...)」覆盖，
    // 所以由用例显式指定调用器。
    // =================================================================

    /**
     * LiquidCell：{@code forward(hidden, input, float time)} 混入了标量参数，
     * 反射分发找不到，因此由调用器把标量补上。
     */
    private static MultiTensorAdapter.PartInvoker
            liquidCellInvoker() {
        return (inner, parts) ->
                ((org.bytedeco.pytorch.recommend.models.ranking.LiquidCell) inner)
                        .forward(parts[0], parts[1], 0.5f);
    }

    /**
     * RankingAUGRU：{@code run(history, target, mask)} 返回 {@code Tensor[]}，
     * 固定取最后一个（lastHidden）作为输出。
     */
    private static MultiTensorAdapter.PartInvoker
            rankingAugruInvoker() {
        return (inner, parts) ->
                ((org.bytedeco.pytorch.recommend.models.ranking.RankingAUGRU) inner)
                        .run(parts[0], parts[1], parts[2])[1];
    }

    /**
     * BilinearInteraction：{@code forwardPair(f1, f2)} 返回 {@code List<Tensor>}，
     * 固定取第 0 对作为输出（保证可导出成单张量）。
     */
    private static MultiTensorAdapter.PartInvoker
            bilinearInvoker() {
        return (inner, parts) ->
                ((org.bytedeco.pytorch.recommend.models.ranking.BilinearInteraction) inner)
                        .forwardPair(parts[0], parts[1]).get(0);
    }

    /**
     * StableTransformerBlock：{@code forwardPair(x, y)} 返回
     * {@code std::tuple<Tensor, Tensor>}，固定取第 0 个分量。
     */
    private static MultiTensorAdapter.PartInvoker
            stableTransformerInvoker() {
        return (inner, parts) ->
                ((org.bytedeco.pytorch.recommend.models.knowledge_tracing
                        .StableTransformerBlock) inner)
                        .forwardPair(parts[0], parts[1]).get0();
    }

    /**
     * NewsEncoder：同时有 {@code forward(tokenIds)} 与
     * {@code forward(tokenIds, mask)} 两个重载，反射按「参数个数」匹配会挑中
     * 前者（语义不同：前者自己构造 pad mask）。显式指定用 mask 那一路。
     */
    private static MultiTensorAdapter.PartInvoker
            newsEncoderInvoker() {
        return (inner, parts) ->
                ((org.bytedeco.pytorch.recommend.models.news.layers.NewsEncoder) inner)
                        .forward(parts[0], parts[1]);
    }

}
