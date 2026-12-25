package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * 「第一组：已通过模型」的<b>六种格式全流程 + Python 交叉验证</b>验证器。
 *
 * <p>本文件只跑 {@link #PASSED_MODELS} 里列出的模型（ONNX 单格式已全部通过的那一批），
 * 对每个模型依次验证六种格式：</p>
 *
 * <table border="1">
 *   <caption>六种格式</caption>
 *   <tr><th>格式</th><th>导出</th><th>回读</th><th>推理</th><th>Python 侧交叉验证</th></tr>
 *   <tr><td>ONNX</td><td>ONNXExporter</td><td>ONNX Runtime（javacpp onnxruntime）</td><td>是</td><td>onnxruntime (Python)</td></tr>
 *   <tr><td>AOT</td><td>AOTInductor</td><td>AOTInductorModel</td><td>是</td><td>torch.export / AOTI</td></tr>
 *   <tr><td>SAFETENSORS</td><td>SafeTensorsExporter</td><td>SafeTensorsLoader</td><td>是</td><td>safetensors.torch</td></tr>
 *   <tr><td>GGUF</td><td>GGUFExporter</td><td>GGUFLoader</td><td>是</td><td>gguf 读取器</td></tr>
 *   <tr><td>PT_TORCHSCRIPT</td><td>TorchScript</td><td>JitModule</td><td>是</td><td>torch.jit.load</td></tr>
 *   <tr><td>PT_PICKLE</td><td>state_dict + pickle</td><td>pickle 读取</td><td>是</td><td>torch.load(weights_only=True)</td></tr>
 * </table>
 *
 * <p><b>为什么单独拆一个文件</b>：这一组模型量最大（六格式 × N 模型），
 * 又是「基线」——它的成功率是后面两组修复的基准。拆开之后：</p>
 * <ul>
 *   <li>本文件只管「已经能跑的」，输出应当是全绿，作为回归基线；</li>
 *   <li>另外两个文件（{@link RecommendShapeIssueVerify} /
 *       {@link RecommendCrashNumericVerify}）只管「还没修好的」，红绿一目了然；</li>
 *   <li>三者可以分别并发跑，互不干扰。</li>
 * </ul>
 *
 * <p><b>ONNX 算子来源说明（重要）</b>：本项目所有 ONNX 节点都由
 * {@code onnx_aten_converter.h} 直接产出，节点名/属性名全部对照
 * {@code onnx_schema_generated.h}（由 Python {@code onnx.defs} 官方注册表
 * 自动生成，opsets 17/18/19，共 198 个官方算子）。<b>没有任何自定义 ONNX 算子</b>，
 * 也不做导出后 protobuf 层面的二次改写。</p>
 *
 * <p>用法：</p>
 * <pre>
 *   # 只跑 Java 侧的六格式导出 / 导入 / 推理
 *   mvn exec:java -Dexec.mainClass=...RecommendPassedSixFormatVerify
 *
 *   # 跑完再做 Python 交叉验证
 *   python scripts/verify_formats_python.py --model-dir /tmp/mf_passed
 * </pre>
 */
public final class RecommendPassedSixFormatVerify {

    private RecommendPassedSixFormatVerify() { }

    /**
     * ONNX 已经通过、用来跑六格式全流程的模型清单（131 个）。
     *
     * <p>这个清单是「分组」的依据：第一组 = 这里列的；
     * 第二组 = {@link RecommendShapeIssueVerify#SHAPE_ISSUE_MODELS}；
     * 第三组 = {@link RecommendCrashNumericVerify#CRASH_MODELS} +
     * {@link RecommendCrashNumericVerify#NUMERIC_ISSUE_MODELS}。</p>
     *
     * <p>列出来的都是「ONNX 单格式已验证通过」的模型，跑六格式时
     * 大概率一次全绿；个别格式（GGUF / AOT）对模型结构有额外要求，
     * 失败时会在明细里标出来。</p>
     */
    public static final List<String> PASSED_MODELS = Arrays.asList(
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
    );

    /** 需要跑的全部格式（顺序即执行顺序）。 */
    public static final List<MultiFormatExportVerify.Format> FORMATS =
            Arrays.asList(MultiFormatExportVerify.Format.values());

    public static void main(String[] args) throws Exception {
        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_passed"));
        List<MultiFormatExportVerify.Format> formats = new ArrayList<>(FORMATS);
        List<String> only = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--out-dir".equals(a) && i + 1 < args.length) {
                outDir = Paths.get(args[++i]);
            } else if ("--formats".equals(a) && i + 1 < args.length) {
                formats = MultiFormatExportVerify.parseFormatsPublic(args[++i]);
            } else if (!a.startsWith("--")) {
                only.add(a);
            }
        }

        Files.createDirectories(outDir);

        System.out.println("=".repeat(78));
        System.out.println(" 第一组：已通过模型 × 六种格式全流程");
        System.out.println("=".repeat(78));
        System.out.printf("  输出目录 = %s%n", outDir.toAbsolutePath());
        System.out.printf("  格式     = %s%n", formats);
        System.out.printf("  模型数   = %d%n", PASSED_MODELS.size());
        System.out.println();
        System.out.println("  下一步：python scripts/verify_formats_python.py --model-dir "
                + outDir.toAbsolutePath());
        System.out.println();

        // 只跑第一组的用例：从全量 catalog 里按名字挑出来。
        List<Map.Entry<String, MultiFormatExportVerify.Case>> cases = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.catalog()) {
            if (!PASSED_MODELS.contains(e.getKey())) continue;
            if (!only.isEmpty() && !only.contains(e.getKey())) continue;
            cases.add(e);
        }

        // 清单与目录对不上时给出提示（避免「以为跑了其实没跑」）。
        if (only.isEmpty() && cases.size() != PASSED_MODELS.size()) {
            System.out.printf("  [提示] 清单里有 %d 个模型，但 catalog 只匹配到 %d 个；"
                            + "缺失的模型名：%s%n",
                    PASSED_MODELS.size(), cases.size(),
                    diff(PASSED_MODELS, keys(cases)));
        }

        int rc = MultiFormatExportVerify.runSelected(
                cases, formats, outDir, "第一组/已通过模型");
        System.out.println();
        System.out.println("  Python 交叉验证命令：");
        System.out.printf("    python scripts/verify_formats_python.py --model-dir %s%n",
                outDir.toAbsolutePath());
        System.exit(rc);
    }

    private static List<String> keys(
            List<Map.Entry<String, MultiFormatExportVerify.Case>> cases) {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : cases) out.add(e.getKey());
        return out;
    }

    private static String diff(List<String> want, List<String> have) {
        List<String> missing = new ArrayList<>();
        for (String w : want) if (!have.contains(w)) missing.add(w);
        return missing.toString();
    }
}
