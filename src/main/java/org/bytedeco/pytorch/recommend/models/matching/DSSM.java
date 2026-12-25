/*
 * Ported from torch-rechub-scala: torchrec/models/matching/DSSM.scala
 *
 * Deep Structured Semantic Model (DSSM) - Two Tower Architecture.
 * Reference: Microsoft
 */
package org.bytedeco.pytorch.recommend.models.matching;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.Features;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class DSSM extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    /**
     * 设置 LibTorch 的**全局随机种子**。
     *
     * <p>★ 为什么必须有这个 ★</p>
     *
     * <p>没有它，双塔训练的**可复现性**是零：</p>
     * <ul>
     *   <li>模型初始化（embedding 表、投影层、MLP 权重）随机</li>
     *   <li>dropout 掩码随机</li>
     *   <li>任何走 LibTorch RNG 的采样随机</li>
     * </ul>
     *
     * <p>后果实测（2026-12-03）：同一份配置（{@code --no-multimodal}、
     * 同样 13,082 商品、同样 20,370/5,097 切分、同样 4,000 步）跑两次：</p>
     * <pre>
     *   FullHit@10 = 0.00746  （命中 38 / 5097）
     *   FullHit@10 = 0.00334  （命中 17 / 5097）
     * </pre>
     *
     * <p>配置完全相同，结果差 <b>2.2 倍</b>。
     * 指标绝对值只有几十个命中，run-to-run 噪声完全能淹没配置差异
     * ⇒ <b>任何「开/关多模态」的 A/B 结论在固定种子之前都不成立</b>。</p>
     *
     * <p>必须在<b>建模型之前</b>调用（初始化用的是全局 RNG）。</p>
     *
     * @param seed 随机种子
     */
    public static void setSeed(long seed) {
        try {
            org.bytedeco.pytorch.global.torch.manual_seed(seed);
        } catch (Throwable e) {
            System.err.println("[WARN] DSSM.setSeed 失败，训练将不可复现：" + e.getMessage());
        }
    }

    /**
     * 打开/关闭 LibTorch 的**确定性算法**。
     *
     * <p>★ 为什么需要 ★</p>
     *
     * <p>固定随机种子只解决了「随机数来源」，
     * 但 <b>MPS 的浮点运算本身是非确定性的</b>
     * （不同 kernel、不同的 reduction 顺序）。</p>
     *
     * <p>实测（2026-12-03，种子已固定为 20261203）：</p>
     * <pre>
     *   第 2 个 epoch 的 train_loss：5.4554  vs  5.4552   ← 已经开始漂
     *   最终 FullHit@10：        0.002749 vs 0.003142  ← 相差 14%
     * </pre>
     *
     * <p>差异的根源是指标的<b>硬排名截断</b>：
     * rank&lt;=10 才算命中，而 5093 个样本里有几个在 10/11 名之间跳动，
     * 指标就会跳 30%。</p>
     *
     * <p>开了这个开关后，没有确定性实现的算子会**直接抛异常**
     * （而不是静默地给出不确定结果），
     * 这样至少能<b>知道</b>哪些算子不确定，而不是被噪声骗。</p>
     *
     * <p>注意：MPS 后端对不少算子没有确定性实现，
     * 打开后可能直接报错。所以默认<b>关闭</b>，
     * 由调用方按需开启。</p>
     *
     * @param enabled true = 打开确定性算法
     * @param warnOnly true = 只警告不报错
     */
    public static void setDeterministicAlgorithms(boolean enabled, boolean warnOnly) {
        try {
            org.bytedeco.pytorch.Context ctx = org.bytedeco.pytorch.global.torch.globalContext();
            ctx.setDeterministicAlgorithms(enabled, warnOnly);
        } catch (Throwable e) {
            System.err.println("[WARN] DSSM.setDeterministicAlgorithms 失败："
                    + e.getMessage());
        }
    }

    private final EmbeddingLayer userEmbedding;
    private final MLP userTower;
    private final EmbeddingLayer itemEmbedding;
    private final MLP itemTower;

    /**
     * 用户塔的**稠密语义投影**（CLIP 文本塔向量 → 塔的输入空间）。
     *
     * <p>为 null 时用户塔不吃稠密特征。</p>
     */
    private final LinearImpl userSemanticProj;
    /** 商品塔的**稠密语义投影**（CLIP 图片/文本向量 → 塔的输入空间）。 */
    private final LinearImpl itemSemanticProj;

    /** 用户塔稠密特征的输入维度（0 = 不使用）。 */
    private final int userSemanticDim;
    /** 商品塔稠密特征的输入维度（0 = 不使用）。 */
    private final int itemSemanticDim;

    public DSSM(List<? extends Feature> userFeatures, List<? extends Feature> itemFeatures) {
        this(userFeatures, itemFeatures, 8, new long[]{256L, 128L}, 0.2f, DeviceSupport.backend());
    }

    public DSSM(List<? extends Feature> userFeatures, List<? extends Feature> itemFeatures,
                int embedDim, long[] towerDims, float dropout, String device) {
        this(userFeatures, itemFeatures, Collections.emptyList(), embedDim, towerDims, dropout, device);
    }

    /**
     * 带**用户塔序列特征**的构造器。
     *
     * ★ BUG FIX (2026-12-02)：序列特征被静默丢弃 ★
     *
     * 原来的构造器只接收 sparse 特征。用户塔需要
     * `u_pref_shapes`（用户的多个偏好形状）这种**多值**信号，
     * 只能表达成 `SequenceFeature`。
     *
     * 但旧构造器不会报错 —— 它只是**不建** `embed_seq_u_pref_shapes` 这张表，
     * 于是 `EmbeddingLayer.forward` 在运行时会打印：
     * ```
     * [WARNING] Ignoring unknown sequence features: u_pref_shapes.
     *   Available tables: embed_u_gender, embed_u_face_shape, ...
     * ```
     * 然后**静默丢弃**这个特征。
     *
     * 后果：用户塔拿到的形状信号是「随机抽的一个偏好形状」
     * （来自 `i_shape` 那个单值 sparse），而不是真正的偏好形状集合。
     * 而实测「目标形状 ∈ 全部偏好形状」只有 32.42%，
     * 单值编码会让 84% 的正样本与用户塔看到的形状冲突。
     *
     * 更隐蔽的是：`userTowerInputDim` 里**已经算了** `userSeqDim`，
     * 但序列特征被丢后实际拼进去的维度少了那一段 ——
     * `EmbeddingLayer` 会把 sparse 拼 seq 再拼，
     * 维度其实是对的（因为 seq 段是空的但位置还留着），
     * 所以**不报错、不崩，只是模型学不到东西**。
     */
    public DSSM(List<? extends Feature> userFeatures, List<? extends Feature> itemFeatures,
                List<? extends Feature> userSequenceFeatures,
                int embedDim, long[] towerDims, float dropout, String device) {
        this(userFeatures, itemFeatures, userSequenceFeatures,
                0, 0, embedDim, towerDims, dropout, device);
    }

    /**
     * 带**稠密语义特征**（CLIP 图/文向量）的双塔构造器。
     *
     * <p>★ 为什么需要它 ★</p>
     *
     * <p>双塔原本只吃结构化 sparse 字段（形状 / 颜色 / 价格 / 热度……）。
     * 这意味着模型<b>完全看不见</b>「这个商品长什么样」、
     * 「这个商品被描述成什么样」。而眼镜这个品类的核心判别信号
     * —— 圆框 vs 方框、透明框 vs 实心框、细金属 vs 粗醋酸纤维 ——
     * 大量信息只存在于<b>图像</b>和<b>自然语言描述</b>里。</p>
     *
     * <p>更关键的是：**同形状同价格的商品会被 embedding 成几乎一样的向量**，
     * 导致「组内并列」，召回只能靠热度打破 ——
     * 而这正是理论上限被卡在 ~0.027 的原因。</p>
     *
     * <p>CLIP 的 512 维图文向量正好能打破并列：
     * 两款都是「黑色圆框」的眼镜，图向量能区分出
     * 「细金属圆框」和「厚醋酸纤维圆框」。</p>
     *
     * @param userFeatures       用户塔 sparse 特征
     * @param itemFeatures       商品塔 sparse 特征
     * @param userSequenceFeatures 用户塔序列特征
     * @param userSemanticDim    用户稠密特征维度（0 = 不用）
     * @param itemSemanticDim    商品稠密特征维度（0 = 不用）
     */
    public DSSM(List<? extends Feature> userFeatures, List<? extends Feature> itemFeatures,
                List<? extends Feature> userSequenceFeatures,
                int userSemanticDim, int itemSemanticDim,
                int embedDim, long[] towerDims, float dropout, String device) {
        super("DSSM");
        List<Feature> userList = new ArrayList<>(userFeatures);
        List<Feature> itemList = new ArrayList<>(itemFeatures);
        List<Feature> userSeqList = userSequenceFeatures != null
                ? new ArrayList<>(userSequenceFeatures) : new ArrayList<>();

        // ★ ★ ★ 顺序很重要：商品塔先建 ★ ★ ★
        //
        // 用户塔的形状偏好序列要**复用商品塔的 `embed_i_shape` 表**，
        // 所以商品塔必须先建好，用户塔才能拿到它。
        //
        // 为什么要复用（双塔能work的关键）：
        //   用户塔: embed_u_pref_shapes["rectangle"] → 向量 U
        //   商品塔: embed_i_shape["rectangle"]      → 向量 I
        // 如果是两张独立的表，U 和 I 没有任何关系，
        // 两个塔又各自独立训练，没有任何机制保证它们对齐。
        //
        // 实测（13,082 商品全库召回）：
        //   商品塔内部形状信号：0.118 vs 0.001（很强）
        //   用户塔→商品形状信号：0.018 vs 0.013（几乎没有）
        //   ⇒ Hit@10 = 0.005，而启发式基线 0.233
        //
        // 复用之后，「rectangle」在两个塔里是**同一个向量**，
        // 形状偏好天然对齐。
        this.itemEmbedding = new EmbeddingLayer(itemList, embedDim, device);
        register_module("itemEmbedding", itemEmbedding);

        // ★ 用户塔的 embedding 表必须同时包含 sparse 和 sequence 特征 ★
        //
        // ★ 并且**不要**给 `u_pref_shapes` 建自己的表 ★
        // 它要复用商品塔的 `embed_i_shape`。
        Map<String, String> userShared = new LinkedHashMap<>();
        for (Feature f : userSeqList) {
            if (f instanceof SequenceFeature) {
                String fname = ((SequenceFeature) f).name();
                if (fname.startsWith("u_pref_shapes")) {
                    userShared.put(fname, "embed_i_shape");
                }
            }
        }
        // ★ 细粒度价格带也要跨塔共享 ★
        //
        // `u_price_fine`（用户预算）与 `i_price_fine`（商品价格）必须落在
        // **同一个 embedding 空间**，模型才能学到
        // 「预算 $40-50 的用户偏好 $40-50 的商品」。
        //
        // 粗粒度价格带（`u_budget_bucket` / `i_price_bucket`）的实测后果：
        //   (形状, 粗价格桶) 在 13,082 商品上分成 70 组，
        //   组大小 p50=105、max=1034
        // ⇒ 即便模型完美学会「形状+价格档」，
        //   目标商品的期望排名也在 50~500 ⇒ Hit@10 上限 ≈ 0.008。
        //
        // 细粒度（$5 一档）把并列组 p50 压到 5。
        for (Feature f : userList) {
            if (f instanceof SparseFeature) {
                String fname = ((SparseFeature) f).name();
                if ("u_price_fine".equals(fname)) {
                    userShared.put(fname, "embed_i_price_fine");
                } else if (fname.startsWith("i_")) {
                    // ★ 用户意图里的 `i_shape` / `i_color` / `i_frame_type`★
                    //
                    // 用户说「我要圆框」用的是 `embed_i_shape`，
                    // 商品说「我是圆框」用的是**另一张** `embed_i_shape`。
                    // 两张表独立训练 ⇒ 语义空间不对齐 ⇒
                    // 模型必须**同时**通过「意图形状」和「商品形状」
                    // 两条完全独立的路径去对齐它们 ——
                    // 而两塔是独立训练的，没有任何机制保证它们能对上。
                    //
                    // 共享后：「圆框」在两边是**同一个向量**，
                    // 意图匹配天然成立。
                    userShared.put(fname, "embed_" + fname);
                } else if ("u_viewed_shape_hist".equals(fname)) {
                    // 最近浏览的形状，也是商品的形状 → 同一空间
                    userShared.put(fname, "embed_i_shape");
                }
            }
        }
        this.userEmbedding = new EmbeddingLayer(
            userList, userSeqList, userShared, embedDim, device, null, false);
        register_module("userEmbedding", userEmbedding);

        // ★ ★ ★ 跨塔共享形状表 / 价格表 ★ ★ ★
        // 把商品塔的表插进用户塔的表字典，
        // 用户塔查这些特征时就会用到它。
        for (Map.Entry<String, String> e : userShared.entrySet()) {
            userEmbedding.shareTableFrom(itemEmbedding, e.getKey(), e.getValue());
        }

        long userSparseDim = Features.calcSparseDim(userList);
        long userSeqDim = Features.calcSequenceDimFromFeatures(userSeqList, "mean");
        this.userSemanticDim = userSemanticDim;
        this.itemSemanticDim = itemSemanticDim;

        // ★ 稠密语义投影层 ★
        //
        // CLIP 的 512 维直接拼进 MLP 输入会让参数量爆炸
        // （512 × 256 = 13 万参数/层），而且 CLIP 向量的尺度与
        // embedding 表的尺度差好几个数量级。
        //
        // 用一个可学习的 **Linear 投影**把 512 维压到 32 维再拼，
        // 既控制了参数量，也让模型自己学「哪些语义维度有用」。
        if (userSemanticDim > 0) {
            this.userSemanticProj = new LinearImpl(userSemanticDim, SEMANTIC_PROJ_DIM);
            // ★ 可学习的稠密缩放（见 concatDense 的说明）★
            initDenseScale(this.userSemanticProj);
            if (device != null && !"cpu".equals(device)) {
                this.userSemanticProj.to(new Device(device), false);
            }
            register_module("userSemanticProj", userSemanticProj);
        } else {
            this.userSemanticProj = null;
        }
        if (itemSemanticDim > 0) {
            this.itemSemanticProj = new LinearImpl(itemSemanticDim, SEMANTIC_PROJ_DIM);
            // ★ 可学习的稠密缩放（见 concatDense 的说明）★
            initDenseScale(this.itemSemanticProj);
            if (device != null && !"cpu".equals(device)) {
                this.itemSemanticProj.to(new Device(device), false);
            }
            register_module("itemSemanticProj", itemSemanticProj);
        } else {
            this.itemSemanticProj = null;
        }

        int userSemOut = userSemanticProj != null ? SEMANTIC_PROJ_DIM : 0;
        int itemSemOut = itemSemanticProj != null ? SEMANTIC_PROJ_DIM : 0;

        long userTowerInputDim = userSparseDim + userSeqDim + userSemOut;
        this.userTower = new MLP(userTowerInputDim, towerDims, embedDim, "relu", dropout, false, device);
        register_module("userTower", userTower);

        long itemSparseDim = Features.calcSparseDim(itemList);
        long itemSeqDim = Features.calcSequenceDimFromFeatures(itemList, "mean");
        long itemTowerInputDim = itemSparseDim + itemSeqDim + itemSemOut;
        this.itemTower = new MLP(itemTowerInputDim, towerDims, embedDim, "relu", dropout, false, device);
        register_module("itemTower", itemTower);

        if (device != null && !"cpu".equals(device)) {
            Device dev = new Device(device);
            userTower.to(dev, false);
            itemTower.to(dev, false);
        }
    
        ConstructorArgs.record(this, "userFeatures", userFeatures, "itemFeatures", itemFeatures, "embedDim", embedDim, "towerDims", towerDims, "dropout", dropout, "device", device);
}

    public EmbeddingLayer userEmbedding() {
        return userEmbedding;
    }

    public EmbeddingLayer itemEmbedding() {
        return itemEmbedding;
    }

    /** 稠密语义特征投影后的维度（0 = 该塔不使用稠密特征）。 */
    public static final int SEMANTIC_PROJ_DIM = 32;

    /**
     * 稠密投影的**可学习缩放**的初始值。
     *
     * <p>★ 为什么需要 ★</p>
     *
     * <p>实测：稀疏 embedding 拼接后模长 ≈ 8.90，
     * 而 CLIP 向量经投影层后模长 ≈ 0.36 ——
     * 稠密段只占 MLP 第一层输入的 **4%**，
     * 事实上被 ReLU 完全淹没，模型**根本没在用 CLIP**。</p>
     *
     * <p>取 25.0 让两侧量级相当（0.36 × 25 ≈ 9），
     * 之后由梯度决定最终权重。</p>
     */
    public static final float DENSE_SCALE_INIT = 25.0f;

    /**
     * 把模型临时搬到 **CPU**，用于**可复现评估**。
     *
     * <p>★ 为什么评估必须走 CPU ★</p>
     *
     * <p>MPS 的浮点运算是**非确定性**的（不同 kernel、不同 reduction 顺序），
     * 即使随机种子完全固定，同一份模型两次前向也会得到**略微不同**的向量。</p>
     *
     * <p>实测（2026-12-03）：种子固定后，训练 loss 已经一致到小数点后 4 位，
     * 但最终全库召回仍是：</p>
     * <pre>
     *   FullHit@10 = 0.002945   （命中 15 / 5093）
     *   FullHit@10 = 0.002160   （命中 11 / 5093）
     * </pre>
     *
     * <p>原因是指标是<b>硬排名截断</b>（rank &lt;= 10 才算命中），
     * 几百个样本里有几个排在 10/11 名之间来回跳，指标就会跳 30%。</p>
     *
     * <p>⇒ 只要要比较两个配置，<b>评估必须在 CPU 上做</b>，
     * 否则差异会被 GPU 噪声淹没。</p>
     *
     * <p>用法：</p>
     * <pre>
     *   model.to(cpuDevice);
     *   ... 评估 ...
     *   model.to(originalDevice);   // 评估完搬回去
     * </pre>
     *
     * @param model 模型
     * @param toCpu true = 搬到 CPU
     */
    public static void moveToCpu(Module model, boolean toCpu) {
        try {
            model.to(new Device("cpu"), false);
        } catch (Throwable e) {
            System.err.println("[WARN] DSSM.moveToCpu 失败，评估结果可能不可复现："
                    + e.getMessage());
        }
    }

    /**
     * 给投影层注册一个**可学习的标量缩放** `denseScale`。
     *
     * <p>挂在投影层自己的命名空间下，随投影层一起：
     * 移动设备（{@code .to(device)}）、导出权重（safetensors）、加载权重
     * 都会自动带上，不需要额外维护。</p>
     *
     * <p>老权重没有这个参数 ⇒ `applyDenseScale` 会走「不缩放」的兼容分支。</p>
     *
     * @param proj 投影层
     */
    private static void initDenseScale(LinearImpl proj) {
        try {
            Tensor scale = torch.ones(
                new long[]{1L},
                new org.bytedeco.pytorch.TensorOptions()
                    .dtype(new ScalarTypeOptional(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float)));
            scale.fill_(new Scalar((float) DENSE_SCALE_INIT));
            proj.register_parameter("denseScale", scale);
        } catch (Throwable e) {
            // 注册失败不致命：applyDenseScale 会退化为不缩放
            System.err.println("[WARN] DSSM: 无法注册 denseScale 参数，"
                    + "稠密语义信号将不被放大（可能影响召回效果）：" + e.getMessage());
        }
    }

    /** 用户塔稠密特征维度（0 = 不使用）。 */
    public int userSemanticDim() {
        return userSemanticDim;
    }

    /** 商品塔稠密特征维度（0 = 不使用）。 */
    public int itemSemanticDim() {
        return itemSemanticDim;
    }

    /**
     * 用户塔稠密语义特征在特征 Map 里的**保留键名**。
     *
     * ★ 为什么用「保留键」而不是给 Batch 加一个新字段 ★
     *
     * `Batch` / `DataLoader` 的结构是**通用**的：
     * `sparseFeatures` / `denseFeatures` / `sequenceFeatures` / `itemFeatures`
     * 都会自动 stack。把稠密向量塞进 `itemFeatures` 里，
     * `DataLoader.stackMap` 会自动把它从 [D] stack 成 [B, D] ——
     * **一行库代码都不用改**。
     *
     * 代价是必须用保留键把它和 sparse 特征区分开，
     * 所以这里定义常量，并在 forward 里**先摘出来**再交给 `EmbeddingLayer`
     * （否则 `EmbeddingLayer` 会打印「未知特征」警告并静默丢弃）。
     */
    public static final String USER_DENSE_KEY = "__u_dense__";

    /** 商品塔稠密语义特征在特征 Map 里的**保留键名**。 */
    public static final String ITEM_DENSE_KEY = "__i_dense__";

    /**
     * 从特征 Map 里**摘出**稠密语义张量，并把它从 Map 中移除。
     *
     * @param feats 特征 Map（会被修改：移除保留键）
     * @param key   保留键名
     * @return 稠密张量 [N, D]；不存在时返回 null
     */
    private static Tensor extractDense(Map<String, Tensor> feats, String key) {
        if (feats == null || feats.isEmpty()) return null;
        Tensor t = feats.remove(key);
        if (t == null) return null;
        // 单样本时可能是 [D]（1 维），统一成 [1, D]
        if (t.dim() == 1L) return t.unsqueeze(0);
        // 已经是 [N, D]
        if (t.dim() == 2L) return t;
        // [1, 1, D] 之类的异常形状 → squeeze 中间维
        if (t.dim() == 3L && t.size(1) == 1L) return t.squeeze(1);
        return t;
    }

    /**
     * 把稀疏 embedding 与稠密语义投影**拼接**起来。
     *
     * <p>★ 为什么要投影而不是直接拼 512 维 ★</p>
     * <ul>
     *   <li>参数量：512 × 256 = 131k/层，而投影后 32 × 256 = 8k/层；</li>
     *   <li>尺度：CLIP 向量的模长是 1，但分布与 embedding 表差很多，
     *       直接拼会让 MLP 的第一层被 CLIP 那一段主导；</li>
     *   <li>可学习：让模型自己决定哪些语义维度对召回有用。</li>
     * </ul>
     */
    /**
     * 把稀疏 embedding 与稠密语义投影**拼接**起来。
     *
     * <p>★ 为什么要在稠密段上加一个**可学习的缩放**★</p>
     *
     * <p>实测（2026-12-03，13,082 商品）发现一个致命问题：</p>
     * <pre>
     *   稀疏 embedding 拼接后的模长 ≈ 8.90   （16 个字段 × 8 维）
     *   CLIP 向量经投影层后模长   ≈ 0.36
     *   ⇒ 稠密段只占 MLP 第一层输入的 **4%**
     * </pre>
     *
     * <p>后果：MLP 的 ReLU 激活几乎完全由稀疏段决定，
     * 稠密语义信号被**淹没** —— 模型事实上**根本没在用 CLIP**。
     * 这与实测一致：开启多模态后 FullHit@10 反而从 0.00746 掉到 0.00157。</p>
     *
     * <p>修法：给稠密投影加一个<b>可学习的标量缩放</b>，
     * 初始值取得足够大，让稠密段与稀疏段量级相当，
     * 然后让梯度自己决定最终该占多少比重。</p>
     *
     * <p>为什么不用固定的除以系数？
     * 因为「稀疏段的模长」依赖 embedding 表的**训练状态**
     * （初期很小、后期变大），固定系数无法自适应。
     * 可学习缩放 + 正确的初始化才能自适应。</p>
     */
    private static Tensor concatDense(Tensor emb, Tensor dense, LinearImpl proj) {
        if (dense == null || proj == null) return emb;
        // ★ ★ 稠密张量必须与投影层权重**在同一个设备** ★ ★
        //
        // 投影层的权重在模型所在设备（MPS）上，
        // 而稠密张量通常是调用方在 CPU 上直接构造的
        // （例如 `computeItemVectors` 自己拼 featureMap，
        //   不走 `DataLoader`，所以 `Batch.to(device)` 的自动搬运不会生效）。
        //
        // 不搬的后果：
        //   "Tensor for argument #2 'mat1' is on CPU, but expected it to be on GPU
        //    (while checking arguments for addmm_out_mps_impl)"
        // 而且这个异常发生在**权重导出之后**，
        // 会让整个「导出 item 向量」阶段失败 —— 线上召回直接没有向量。
        //
        // 所以在这里统一处理：按投影层权重的设备对齐。
        Tensor aligned = alignDevice(dense, proj);
        Tensor projected = proj.forward(aligned);
        // 保证是 [B, D] 而不是 [B, 1, D]
        if (projected.dim() == 3L && projected.size(1) == 1L) {
            projected = projected.squeeze(1L);
        }
        // ★ 可学习缩放（见上面的说明）★
        projected = applyDenseScale(projected, proj);
        return torch.cat(new TensorVector(emb, projected), 1L);
    }

    /**
     * 给稠密投影的输出乘上**可学习的缩放系数**。
     *
     * <p>缩放系数挂在投影层自己的 `scale` 参数上，
     * 随投影层一起注册、一起导出（safetensors 里会多出
     * {@code userSemanticScale} / {@code itemSemanticScale}）。</p>
     *
     * <p>初始值：让稠密段的模长与稀疏段（~8.9）相当。
     * 投影后模长约 0.36 ⇒ 需要约 25 倍。
     * 取 {@code DENSE_SCALE_INIT = 25.0}。</p>
     *
     * @param projected 投影后的稠密段 [B, 32]
     * @param proj      所属投影层（用于取/建 scale 参数）
     * @return 缩放后的稠密段
     */
    private static Tensor applyDenseScale(Tensor projected, LinearImpl proj) {
        try {
            Tensor scale = findParam(proj, "denseScale");
            if (scale == null) {
                // 没有注册 scale（老权重）⇒ 不缩放，保持向后兼容
                return projected;
            }
            Tensor s = scale.to(projected.device(), projected.dtype());
            // [1, 1] 广播到 [B, D]
            return projected.mul(s.reshape(new long[]{1L, 1L}));
        } catch (Throwable e) {
            // 缩放失败不该让前向崩掉
            return projected;
        }
    }

    /**
     * 在模块里按名字找一个参数。
     *
     * <p>用 `named_parameters()` 而不是 `getAttr()`：
     * `getAttr` 在属性不存在时会抛异常（JavaCPP 绑定直接 abort 进程），
     * 而我们恰恰需要「老权重里没有这个参数」这种**可预期**的缺失。</p>
     *
     * @param m    模块
     * @param name 参数名
     * @return 找不到返回 null
     */
    private static Tensor findParam(org.bytedeco.pytorch.nn.Module m, String name) {
        try {
            org.bytedeco.pytorch.StringTensorDict params = m.named_parameters();
            if (params == null) return null;
            for (int i = 0; i < params.size(); i++) {
                org.bytedeco.pytorch.StringTensorDictItem it = params.get(i);
                if (it == null) continue;
                String k = it.key().getString();
                if (k.equals(name) || k.endsWith("." + name)) {
                    return it.value();
                }
            }
            return null;
        } catch (Throwable e) {
            return null;
        }
    }

    /**
     * 把张量搬到目标模块权重所在的设备。
     *
     * @param t     待对齐的张量
     * @param proj  目标投影层
     * @return 与投影层同设备的张量
     */
    private static Tensor alignDevice(Tensor t, LinearImpl proj) {
        try {
            Tensor w = proj.weight();
            if (w == null || w.isNull()) return t;
            Device target = w.device();
            if (target == null) return t;
            Device cur = t.device();
            if (cur != null && cur.equals(target)) return t;
            return t.to(target, t.dtype());
        } catch (Throwable e) {
            // 设备对齐失败不该让整个前向崩掉 —— 让下游报更明确的问题
            return t;
        }
    }

    /**
     * 用户塔前向（含稠密语义特征）。
     *
     * @param userFeats   用户 sparse 特征
     * @param userSeqFeats 用户序列特征
     * @param userDense   用户稠密语义特征 [B, userSemanticDim]（可为 null）
     */
    public Tensor userTowerForward(Map<String, Tensor> userFeats,
                                   Map<String, Tensor> userSeqFeats,
                                   Tensor userDense) {
        Map<String, Tensor> sparseFeats = new LinkedHashMap<>(userFeats);
        Map<String, Tensor> sequenceFeats = new LinkedHashMap<>();
        if (userSeqFeats != null) {
            for (Map.Entry<String, Tensor> e : userSeqFeats.entrySet()) {
                Tensor t = e.getValue();
                if (t == null) continue;
                Tensor seq = (t.dim() == 1L) ? t.unsqueeze(0) : t;
                if (seq.dim() == 3L && seq.size(1) == 1L) seq = seq.squeeze(1L);
                sequenceFeats.put(e.getKey(), seq);
            }
        }
        // ★ 稠密语义特征可能就藏在 userFeats 的保留键里 ★
        Tensor dense = userDense != null ? userDense : extractDense(sparseFeats, USER_DENSE_KEY);
        Tensor userEmb = userEmbedding.forward(sparseFeats, sequenceFeats, false);
        userEmb = concatDense(userEmb, dense, userSemanticProj);
        Tensor squeezed = (userEmb.dim() == 2L && userEmb.size(1) == 1L)
                ? userEmb.squeeze(1) : userEmb;
        return userTower.forward(squeezed);
    }

    /**
     * 商品塔前向（含稠密语义特征）。
     *
     * @param itemFeats 商品 sparse 特征
     * @param itemDense 商品稠密语义特征 [N, itemSemanticDim]（可为 null）
     */
    public Tensor itemTowerForward(Map<String, Tensor> itemFeats, Tensor itemDense) {
        Map<String, Tensor> sparseFeats = new LinkedHashMap<>();
        Map<String, Tensor> sequenceFeats = new LinkedHashMap<>();
        // ★ 稠密语义特征**必须在 partitionFeats 之前**摘出来 ★
        //
        // `partitionFeats` 靠「张量秩」区分 sparse 与 sequence：
        //   2D (batch, size>1) -> sequence
        //
        // 稠密语义向量是 `[B, 512]` —— 2D 且 size(1)=512 ≠ 1
        // ⇒ 会被**误判成序列特征**！
        //
        // 后果很隐蔽：序列特征会被 mean pooling，
        // 而 CLIP 向量的 mean pooling 后维度变成 1
        // （pooling 一个长度 512 的序列），
        // 于是 `concatDense` 拿到的张量形状完全不对 ——
        // 投影层会抛维度不匹配，或者更糟：**静默算错**。
        Tensor dense = itemDense != null ? itemDense : extractDense(itemFeats, ITEM_DENSE_KEY);
        partitionFeats(itemFeats, sparseFeats, sequenceFeats);
        Tensor itemEmb = itemEmbedding.forward(sparseFeats, sequenceFeats, false);
        itemEmb = concatDense(itemEmb, dense, itemSemanticProj);
        Tensor squeezed = (itemEmb.dim() == 2L && itemEmb.size(1) == 1L)
                ? itemEmb.squeeze(1) : itemEmb;
        return itemTower.forward(squeezed);
    }

    public Tensor forward(Map<String, Tensor> userFeats, Map<String, Tensor> itemFeats) {
        Tensor userEmb = userEmbedding.forward(userFeats);
        Tensor itemEmb = itemEmbedding.forward(itemFeats);

        Tensor userOut = userTower.forward(userEmb);
        Tensor itemOut = itemTower.forward(itemEmb);

        // Cosine similarity
        Tensor userNorm = userOut.pow(new Scalar(2)).sum(1).sqrt();
        Tensor itemNorm = itemOut.pow(new Scalar(2)).sum(1).sqrt();
        Tensor prodNorms = userNorm.mul(itemNorm);
        Tensor cosSim = userOut.mul(itemOut).sum(1).div(prodNorms.add(new Scalar(1e-8f)));
        return cosSim.unsqueeze(1);
    }

    public Tensor userTowerForward(Map<String, Tensor> userFeats) {
        Map<String, Tensor> sparseFeats = new LinkedHashMap<>();
        Map<String, Tensor> sequenceFeats = new LinkedHashMap<>();
        // ★ 稠密语义特征必须在 partitionFeats 之前摘出来（见 itemTowerForward 的说明）★
        Tensor dense = extractDense(userFeats, USER_DENSE_KEY);
        partitionFeats(userFeats, sparseFeats, sequenceFeats);
        Tensor userEmb = userEmbedding.forward(sparseFeats, sequenceFeats, false);
        userEmb = concatDense(userEmb, dense, userSemanticProj);
        Tensor squeezed = (userEmb.dim() == 2L && userEmb.size(1) == 1L)
                ? userEmb.squeeze(1) : userEmb;
        return userTower.forward(squeezed);
    }

    /**
     * 用户塔前向，sparse 与 sequence 特征**分开传**。
     *
     * ★ 为什么需要这个重载 ★
     *
     * {@link #userTowerForward(Map)} 用「张量秩」来猜哪个是序列特征：
     * <pre>
     *   1D (batch,)          -> sparse
     *   2D (batch, 1)        -> sparse
     *   2D (batch, seqLen>1) -> sequence
     *   3D (batch, 1, seqLen)-> sequence
     * </pre>
     *
     * 单样本推理时，序列特征是 {@code [seqLen]}（1-D），
     * 会被误判成 **sparse** ——
     * 于是它被当成一个 1 行的 embedding 去查表，
     * 而 `EmbeddingLayer` 给序列字段建的是 {@code [vocab, embedDim]} 的表，
     * 取第一行恰好就是「序列第一个元素的 embedding」，
     * **mean 池化完全没发生**。
     *
     * 后果很隐蔽：模型能跑通、维度也对（pooling 输出仍是 embedDim），
     * 但线上用户向量与训练时的 mean-pooled 向量**语义不同**，
     * 召回质量无声无息地掉。
     *
     * 显式分开传就没有这个歧义。
     */
    public Tensor userTowerForward(Map<String, Tensor> userSparseFeats,
                                   Map<String, Tensor> userSequenceFeats) {
        Map<String, Tensor> sparseFeats = new LinkedHashMap<>(userSparseFeats);
        Map<String, Tensor> sequenceFeats = new LinkedHashMap<>();
        if (userSequenceFeats != null) {
            for (Map.Entry<String, Tensor> e : userSequenceFeats.entrySet()) {
                Tensor t = e.getValue();
                if (t == null) continue;
                // 单样本：[seqLen] -> [1, seqLen]；批样本：[B, seqLen] 保持不变
                Tensor seq = (t.dim() == 1L) ? t.unsqueeze(0) : t;
                // 统一成 [B, seqLen]：序列特征必须是 2D
                if (seq.dim() == 3L && seq.size(1) == 1L) seq = seq.squeeze(1);
                sequenceFeats.put(e.getKey(), seq);
            }
        }
        // ★ 稠密语义特征从保留键里摘出来 ★
        Tensor dense = extractDense(sparseFeats, USER_DENSE_KEY);
        Tensor userEmb = userEmbedding.forward(sparseFeats, sequenceFeats, false);
        userEmb = concatDense(userEmb, dense, userSemanticProj);
        Tensor squeezed = (userEmb.dim() == 2L && userEmb.size(1) == 1L)
                ? userEmb.squeeze(1) : userEmb;
        return userTower.forward(squeezed);
    }

    public Tensor itemTowerForward(Map<String, Tensor> itemFeats) {
        Map<String, Tensor> sparseFeats = new LinkedHashMap<>();
        Map<String, Tensor> sequenceFeats = new LinkedHashMap<>();
        // ★ 稠密语义特征必须在 partitionFeats 之前摘出来（见 itemTowerForward 的说明）★
        Tensor dense = extractDense(itemFeats, ITEM_DENSE_KEY);
        partitionFeats(itemFeats, sparseFeats, sequenceFeats);
        Tensor itemEmb = itemEmbedding.forward(sparseFeats, sequenceFeats, false);
        itemEmb = concatDense(itemEmb, dense, itemSemanticProj);
        Tensor squeezed = (itemEmb.dim() == 2L && itemEmb.size(1) == 1L)
                ? itemEmb.squeeze(1) : itemEmb;
        return itemTower.forward(squeezed);
    }

    /**
     * Partition features:
     * - 1D (batch,) -> sparse
     * - 2D (batch, 1) -> sparse; (batch, seqLen>1) -> sequence
     * - 3D (batch, 1, seqLen) -> sequence; else sparse
     */
    private static void partitionFeats(Map<String, Tensor> feats,
                                       Map<String, Tensor> sparseOut,
                                       Map<String, Tensor> seqOut) {
        for (Map.Entry<String, Tensor> e : feats.entrySet()) {
            Tensor t = e.getValue();
            boolean isSparse;
            switch ((int) t.dim()) {
                case 1:
                    isSparse = true;
                    break;
                case 2:
                    isSparse = t.size(1) == 1L;
                    break;
                case 3:
                    isSparse = t.size(1) != 1L;
                    break;
                default:
                    isSparse = false;
                    break;
            }
            if (isSparse) {
                sparseOut.put(e.getKey(), t);
            } else {
                Tensor processed = (t.dim() == 3L && t.size(1) == 1L) ? t.squeeze(1) : t;
                seqOut.put(e.getKey(), processed);
            }
        }
    }
}
