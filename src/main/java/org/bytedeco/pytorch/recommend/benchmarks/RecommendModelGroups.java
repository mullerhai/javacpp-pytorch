package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * 「推荐模型分组清单」——<b>纯数据类，不依赖 libtorch</b>。
 *
 * <p><b>为什么单独拆一个类</b></p>
 *
 * <p>macOS 的 Metal 设备同一时刻只允许一个进程持有。
 * libtorch 一旦被加载（哪怕只是引用某个会触发静态初始化的类），
 * 就会初始化 MPS 后端并占住 Metal 设备，
 * 导致后续 fork 的子进程拿不到 MPS、静默回退到 CPU。</p>
 *
 * <p>所以「编排进程」必须只依赖这个纯数据类，
 * 绝不触碰 {@code MultiFormatExportVerify} / {@code DeviceSupport}
 * 这些会加载 libtorch 的类。</p>
 */
public final class RecommendModelGroups {

    private RecommendModelGroups() { }

    /** 第一组：ONNX 单格式已验证通过的模型。 */
    public static final List<String> PASSED = Collections.unmodifiableList(Arrays.asList(
        // ---- ranking: 稀疏特征 CTR ----
        "ranking/AFM", "ranking/AFN", "ranking/AutoInt", "ranking/BST",
        "ranking/BilinearInteraction", "ranking/BridgeModule", "ranking/DCN",
        "ranking/DCNv2", "ranking/DIEN", "ranking/DIN", "ranking/DeepFFM",
        "ranking/DeepFFMFieldFM", "ranking/DeepFM", "ranking/EDCN",
        "ranking/FNFM", "ranking/FNN", "ranking/FatDeepFFM", "ranking/FiBiNet",
        "ranking/FraudGNN", "ranking/HoFM", "ranking/NFM", "ranking/PNN",
        "ranking/RankingLR", "ranking/SoftDecisionTree", "ranking/WideDeep",
        "ranking/XDeepFM", "ranking/XGBoostModel",
        // ---- ranking: 图 ----
        "ranking/GAT", "ranking/GCN", "ranking/GraphAttentionLayer",
        "ranking/GraphConvolution", "ranking/GraphSAGE", "ranking/SAGEAggregator",
        // ---- ranking: 序列 / 状态空间 ----
        "ranking/SIM", "ranking/LiquidCell", "ranking/LiquidNetWork",
        "ranking/MEMBA", "ranking/RankingAUGRU", "ranking/RankingAUGRUCell",
        // ---- multi_task ----
        "multi_task/AITM", "multi_task/AttentionLayer", "multi_task/ESMM",
        "multi_task/MMOE", "multi_task/MetaEmbedding", "multi_task/MetaHeac",
        "multi_task/MetaLinear", "multi_task/OMoE", "multi_task/PLE",
        "multi_task/SharedBottom", "multi_task/SingleTaskModel",
        // ---- matching ----
        "matching/ComirecDR", "matching/ComirecSA", "matching/DSSM",
        "matching/DSSMSENET", "matching/DynamicRouter", "matching/FaceBookDSSM",
        "matching/GRU4Rec", "matching/InterestExtractor", "matching/MAMBA",
        "matching/MAMBABlock", "matching/MIND", "matching/MindCapsuleNetwork",
        "matching/NARM", "matching/NCF", "matching/PointWiseFeedForward",
        "matching/SASRec", "matching/SINE", "matching/STAMP", "matching/YoutubeDNN",
        "matching/YoutubeSBC",
        // ---- knowledge_tracing ----
        "knowledge_tracing/AKT", "knowledge_tracing/ATDKT", "knowledge_tracing/ATKT",
        "knowledge_tracing/ATKTFix", "knowledge_tracing/CSKT",
        "knowledge_tracing/DIMKT", "knowledge_tracing/DKT", "knowledge_tracing/DKTForget",
        "knowledge_tracing/DKTPlus", "knowledge_tracing/DKVMN",
        "knowledge_tracing/DeepIRT", "knowledge_tracing/GKT", "knowledge_tracing/IEKT",
        "knowledge_tracing/LPKT", "knowledge_tracing/MTKT", "knowledge_tracing/PromptKT",
        "knowledge_tracing/QDKT", "knowledge_tracing/RKT", "knowledge_tracing/RelationAttentionLayer",
        "knowledge_tracing/RobustKT", "knowledge_tracing/SAINT",
        "knowledge_tracing/SAINTPlusPlus", "knowledge_tracing/SAKT",
        "knowledge_tracing/SAKTUnified", "knowledge_tracing/SKVMN",
        "knowledge_tracing/SelfAttentionLayer", "knowledge_tracing/SimpleKT",
        "knowledge_tracing/SparseKT", "knowledge_tracing/StableKT",
        "knowledge_tracing/UKT",
        // ---- knowledge_tracing/layers ----
        "knowledge_tracing/layers/ConeAttention",
        "knowledge_tracing/layers/DistanceBiasMultiHeadAttention",
        "knowledge_tracing/layers/EraseAddGate",
        "knowledge_tracing/layers/InteractionEmbedding",
        "knowledge_tracing/layers/MultiHeadAttention",
        "knowledge_tracing/layers/SAINTDecoderBlock",
        "knowledge_tracing/layers/SAINTEncoderBlock",
        "knowledge_tracing/layers/TransformerLayer",
        // ---- live ----
        "live/LiveMultiTask",
        // ---- news ----
        "news/NAML", "news/NPA", "news/NRMS",
        "news/layers/NewsEncoder", "news/layers/UserEncoder",
        // ---- bio ----
        "bio/GeneExpressionMLP", "bio/ProteinSeqEncoder", "bio/TwinTowerPPI",
        // ---- pharma ----
        "pharma/DrugBAN", "pharma/GraphDrugEncoder", "pharma/MolTrans",
        // ---- fintech ----
        "fintech/FTTransformer", "fintech/SequenceRiskModel", "fintech/TabTransformer",
        // ---- ecommerce ----
        "ecommerce/DBMTL", "ecommerce/ESCM2", "ecommerce/MultiDomainCTR",
        "ecommerce/SearchConversion", "ecommerce/WLR",
        // ---- shortvideo ----
        "shortvideo/D2Q", "shortvideo/PEPNet", "shortvideo/WLR",
        // ---- generative ----
        "generative/RQVAE", "generative/ResidualVectorQuantizer", "generative/TIGER",
        "generative/VectorQuantizer"
    ));

    /** 第二组：形状 / 图结构问题。 */
    public static final List<String> SHAPE_ISSUE = Collections.unmodifiableList(Arrays.asList(
        "ranking/LNN",
        "ranking/BSTEncoderLayer",
        "ranking/DINActivationUnit",
        "ranking/TransformerDCN",
        "generative/LLM4RecEncoderLayer",
        "knowledge_tracing/layers/CosinePositionalEmbedding"
    ));

    /** 第三组：native 崩溃。 */
    public static final List<String> CRASH = Collections.unmodifiableList(Arrays.asList(
        "news/DKN",
        "bio/DnaSeqCnn",
        "pharma/DeepDTA"
    ));

    /** 第三组：数值偏差。 */
    public static final List<String> NUMERIC_ISSUE = Collections.unmodifiableList(Arrays.asList(
        "generative/HLLMTransformerBlock",
        "knowledge_tracing/StableTransformerBlock",
        "news/LSTUR",
        "ranking/ETA"
    ));

    /** 全部模型（去重后按出现顺序）。 */
    public static final List<String> ALL = Collections.unmodifiableList(
            concat(PASSED, SHAPE_ISSUE, CRASH, NUMERIC_ISSUE));

    private static List<String> concat(List<String>... lists) {
        java.util.LinkedHashSet<String> set = new java.util.LinkedHashSet<>();
        for (List<String> l : lists) set.addAll(l);
        return new java.util.ArrayList<>(set);
    }
}
