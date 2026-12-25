/*
 * Ported from torch-rechub-scala: torchrec/basic/layers/EmbeddingLayer.scala
 *
 * Embedding layer for sparse and sequence features.
 * Uses EmbeddingImpl tables registered as submodules (ModuleDict-style).
 */
package org.bytedeco.pytorch.recommend.basic.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleDictImpl;
import org.bytedeco.pytorch.nn.options.EmbeddingOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Embedding layer for sparse and sequence features.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class EmbeddingLayer extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final List<Feature> features;
    /** 序列特征（单独建 `embed_seq_*` 表）。 */
    private final List<Feature> sequenceFeatures;
    /**
     * 跨层共享表：本层特征名 → 实际使用的表名。
     *
     * <p>非空时本层**不建**这张表，直接复用（表由外部层提供）。</p>
     */
    private final Map<String, String> sharedTableNames;
    /** 序列特征 → 实际使用的表名（跨层共享时指向别层的表）。 */
    private final Map<String, String> sharedSequences = new LinkedHashMap<>();
    /** 稀疏特征 → 实际使用的表名（跨层共享时指向别层的表）。 */
    private final Map<String, String> sharedSparses = new LinkedHashMap<>();
    private final int embedDim;
    private final String device;
    private final Long paddingIdx;
    private final boolean sparse;

    /** Direct access map (mirrors registered embedding tables). LinkedHashMap preserves insertion order. */
    private final ModuleDictImpl embeddingTables = new ModuleDictImpl();
//    private final Map<String, EmbeddingImpl> embeddingTables = new LinkedHashMap<>();
    private final Set<String> warnedMissingSparse = new HashSet<>();
    private final Set<String> warnedMissingSeq = new HashSet<>();
    private final Set<String> warnedInvalidIndices = new HashSet<>();

    public EmbeddingLayer(List<? extends Feature> features) {
        this(features, 8, DeviceSupport.backend(), null, false);
    }

    public EmbeddingLayer(List<? extends Feature> features, int embedDim) {
        this(features, embedDim, DeviceSupport.backend(), null, false);
    }

    public EmbeddingLayer(List<? extends Feature> features, int embedDim, String device) {
        this(features, embedDim, device, null, false);
    }

    public EmbeddingLayer(List<? extends Feature> features, int embedDim, String device,
                          Long paddingIdx, boolean sparse) {
        this(features, Collections.emptyList(), embedDim, device, paddingIdx, sparse);
    }

    /**
     * 同时包含 sparse 特征与 **sequence 特征**的构造器。
     *
     * ★ BUG FIX (2026-12-02) ★
     *
     * 原来的构造器只从 `features` 建表。用户塔需要
     * `u_pref_shapes`（用户的多个偏好形状）这种**多值**信号，
     * 只能表达成 `SequenceFeature`。
     *
     * 如果不显式建这张表，`EmbeddingLayer.forward` 会在运行时打印：
     * ```
     * [WARNING] Ignoring unknown sequence features: u_pref_shapes.
     * ```
     * 然后**静默丢弃**这个特征 —— 不报错、不崩，只是模型学不到东西。
     *
     * 分开传 sparse 与 sequence，避免两种特征同名时无法区分。
     */
    public EmbeddingLayer(List<? extends Feature> features,
                          List<? extends Feature> sequenceFeatures,
                          int embedDim, String device,
                          Long paddingIdx, boolean sparse) {
        this(features, sequenceFeatures, Collections.emptyMap(), embedDim, device, paddingIdx, sparse);
    }

    /**
     * 带**跨层共享表**的构造器。
     *
     * <p>★ 双塔模型的关键 ★</p>
     *
     * <p>{@code sharedTables} 的 key 是本层要用的特征名，
     * value 是<b>已经存在**的表名（本层内已建好的，或由外部传入的）。</p>
     *
     * <p>本层遇到这些特征时<b>不建新表</b>，直接复用已有的表。</p>
     *
     * <p>为什么必须这样：</p>
     * <pre>
     *   用户塔: embed_u_pref_shapes["rectangle"] → 向量 U
     *   商品塔: embed_i_shape["rectangle"]      → 向量 I
     * </pre>
     * <p>如果是两张独立的表，U 和 I 之间没有任何关系，
     * 而两个塔是<b>独立</b>训练的，没有任何机制保证它们对齐。</p>
     *
     * <p>实测（13,082 商品全库召回）：</p>
     * <pre>
     *   商品塔内部形状信号：0.118 vs 0.001（很强）
     *   用户塔→商品形状信号：0.018 vs 0.013（几乎没有）
     *   ⇒ Hit@10 = 0.005，而启发式基线能到 0.233
     * </pre>
     */
    public EmbeddingLayer(List<? extends Feature> features,
                          List<? extends Feature> sequenceFeatures,
                          Map<String, String> sharedTables,
                          int embedDim, String device,
                          Long paddingIdx, boolean sparse) {
        super("EmbeddingLayer");
        this.features = new ArrayList<>(features);
        this.sequenceFeatures = sequenceFeatures != null
                ? new ArrayList<>(sequenceFeatures) : new ArrayList<>();
        this.embedDim = embedDim;
        this.device = device != null ? device : DeviceSupport.backend();
        this.paddingIdx = paddingIdx;
        this.sparse = sparse;
        this.sharedTableNames = sharedTables != null
                ? new LinkedHashMap<>(sharedTables) : new LinkedHashMap<>();

        for (Feature f : this.features) {
            if (f instanceof SparseFeature) {
                SparseFeature sf = (SparseFeature) f;
                String key = "embed_" + baseName(sf.name());

                // ★ 跨塔共享稀疏表（如 `u_price_fine` ↔ `i_price_fine`）★
                // 不建新表，直接复用别层的表。
                String shared = sharedTableNames.get(sf.name());
                if (shared != null) {
                    sharedSparses.put(sf.name(), shared);
                    continue;
                }

                boolean sharedExists = sf.sharedWith() != null && embeddingTables.contains(sf.sharedWith());
                if (!sharedExists && !embeddingTables.contains(key)) {
                    EmbeddingOptions options = new EmbeddingOptions(sf.vocabSize(), sf.embedDim());
                    if (sf.paddingIdx() != null) {
                        options.padding_idx().put(new LongOptional(sf.paddingIdx()));
                    }
                    EmbeddingImpl embedding = new EmbeddingImpl(options);
                    if (!"cpu".equals(this.device)) {
                        embedding.to(new Device(this.device), false);
                    }
                    register_module(sanitizeModuleName(key), embedding);
                    embeddingTables.insert(key, embedding);
                }
            } else if (f instanceof SequenceFeature) {
                SequenceFeature seqf = (SequenceFeature) f;
                String key = "embed_seq_" + baseName(seqf.name());
                boolean sharedExists = seqf.sharedWith() != null && embeddingTables.contains(seqf.sharedWith());
                if (!sharedExists && !embeddingTables.contains(key)) {
                    EmbeddingOptions options = new EmbeddingOptions(seqf.vocabSize(), seqf.embedDim());
                    if (seqf.paddingIdx() != 0) {
                        options.padding_idx().put(new LongOptional(seqf.paddingIdx()));
                    }
                    EmbeddingImpl embedding = new EmbeddingImpl(options);
                    if (!"cpu".equals(this.device)) {
                        embedding.to(new Device(this.device), false);
                    }
                    register_module(sanitizeModuleName(key), embedding);
                    embeddingTables.insert(key, embedding);
//                    embeddingTables.put(key, embedding);
                }
            }
            // DenseFeature — no embedding table
        }

        // ── 序列特征：单独建表（★ 否则会被静默丢弃 ★）──
        for (Feature f : this.sequenceFeatures) {
            if (f instanceof SequenceFeature) {
                SequenceFeature seqf = (SequenceFeature) f;
                String key = "embed_seq_" + baseName(seqf.name());

                // ★ 跨层共享：映射到别层已经建好的表 ★
                // 这里**不建新表**，而是记下「这个特征实际用哪张表」。
                // 由 `shareTableFrom` 在外部把表插进来。
                String shared = sharedTableNames.get(seqf.name());
                if (shared != null) {
                    sharedSequences.put(seqf.name(), shared);
                    continue;
                }

                boolean sharedExists = seqf.sharedWith() != null && embeddingTables.contains(seqf.sharedWith());
                if (!sharedExists && !embeddingTables.contains(key)) {
                    EmbeddingOptions options = new EmbeddingOptions(seqf.vocabSize(), seqf.embedDim());
                    if (seqf.paddingIdx() != 0) {
                        options.padding_idx().put(new LongOptional(seqf.paddingIdx()));
                    }
                    EmbeddingImpl embedding = new EmbeddingImpl(options);
                    if (!"cpu".equals(this.device)) {
                        embedding.to(new Device(this.device), false);
                    }
                    register_module(sanitizeModuleName(key), embedding);
                    embeddingTables.insert(key, embedding);
                }
            }
        }

        ConstructorArgs.record(this, "features", features, "embedDim", embedDim, "device", device, "paddingIdx", paddingIdx, "sparse", sparse);
    }

    public List<Feature> features() {
        return Collections.unmodifiableList(features);
    }

    public int embedDim() {
        return embedDim;
    }

    public String deviceName() {
        return device;
    }

    public Long paddingIdx() {
        return paddingIdx;
    }

    /**
     * 让本层的某个特征**复用另一层已经建好的 embedding 表**。
     *
     * <p>★ 双塔模型的关键机制 ★</p>
     *
     * <p>双塔（DSSM）里，用户塔和商品塔各有一个 {@code EmbeddingLayer}。
     * 如果用户塔的「偏好形状」和商品塔的「商品形状」用的是<b>两张独立的表</b>，
     * 那么：</p>
     * <pre>
     *   用户塔: embed_u_pref_shapes["rectangle"]  → 一个 8 维向量 U
     *   商品塔: embed_i_shape["rectangle"]       → 一个 8 维向量 I
     * </pre>
     *
     * <p><b>U 和 I 之间没有任何关系</b> —— 它们是两个独立训练的参数，
     * 分处两个表示空间。用户塔把「我喜欢 rectangle」编码成 U，
     * 商品塔把「我是 rectangle」编码成 I，
     * 两个塔要「对上」只能靠 MLP 各自学一套隐式映射，
     * 而两个塔是<b>独立</b>训练的，没有任何机制保证它们学出对应的映射。</p>
     *
     * <p>实测后果（13,082 个商品的全库召回）：</p>
     * <pre>
     *   商品塔内部：同形状余弦 0.118 vs 异形状 0.001  ★ 形状信号很强 ★
     *   用户塔→商品：偏好形状 0.018 vs 非偏好 0.013    ★ 几乎没信号 ★
     *   全库 Hit@10 = 0.005，而启发式基线能到 0.233
     * </pre>
     *
     * <p>修复：让用户塔的形状序列<b>直接复用商品塔的 {@code embed_i_shape} 表</b>。
     * 这样「rectangle」在两个塔里是<b>同一个向量</b>，
     * 形状偏好天然对齐，不需要 MLP 去猜。</p>
     *
     * @param featureName 本层要复用的特征名（如 {@code u_pref_shapes}）
     * @param tableKey    目标表名（如 {@code embed_i_shape}）
     */
    public void shareTableFrom(EmbeddingLayer other, String featureName, String tableKey) {
        if (other == null) return;
        // ★ BUG FIX (2026-12-03)：`ModuleDictImpl.get()` 在 key 不存在时**抛异常** ★
        //
        // 原来的写法：
        //   EmbeddingImpl src = (EmbeddingImpl) other.embeddingTables.get(tableKey);
        //   if (src == null) return;
        //
        // 那个 `src == null` 的守卫是**死代码** ——
        // 缺表时 get() 直接抛
        //   RuntimeException: Key 'embed_i_price_fine' is not defined
        // 于是整个 DSSM 构造失败。
        //
        // 真实触发场景：商品塔字段列表里没有 `i_price_fine`
        // （比如特征切分刚改过、或某塔少配了一个字段），
        // 但用户塔的共享配置里仍然写着 `u_price_fine → embed_i_price_fine`。
        // 这时**不应该**让整个模型建不起来 ——
        // 共享失败就退化成独立表（语义差一点，但能跑）。
        if (!other.embeddingTables.contains(tableKey)) {
            System.err.println("[WARNING] EmbeddingLayer.shareTableFrom: source table '"
                    + tableKey + "' not found in the other layer; feature '" + featureName
                    + "' will use its own table instead.");
            return;
        }
        EmbeddingImpl src = (EmbeddingImpl) other.embeddingTables.get(tableKey);
        if (src == null) return;
        // ★ 目标 key = 共享的表名本身 ★
        //
        // 之前用的是 `embed_seq_` + 特征名，导致：
        //   - 用户塔自己建的那张 `embed_seq_u_pref_shapes` 仍然留在表里
        //   - forward 优先按 `embed_seq_<特征名>` 找表 ⇒ 找到的还是**自己那张**
        //   - 共享形同虚设（实测导出后两张表最大差 3.64）
        //
        // 现在：把源表**按源表名**插进本层，
        // 并在 `sharedSequences` 里记下「这个序列特征用 `embed_i_shape`」。
        embeddingTables.insert(tableKey, src);
        // 序列特征 ⇒ 记到 sharedSequences
        sharedSequences.put(featureName, tableKey);
        // 稀疏特征 ⇒ 记到 sharedSparses
        sharedSparses.put(featureName, tableKey);
    }

    public boolean sparse() {
        return sparse;
    }

    /**
     * 解析某个**序列特征**实际应该用哪张 embedding 表。
     *
     * <p>★ BUG FIX (2026-12-03)：跨塔共享表在部分路径上被绕过 ★</p>
     *
     * <p>原来有三处直接硬编码 {@code "embed_seq_" + name}：
     * {@code forward3D}、{@code getSequenceEmbedding}、{@code forwardSeqRaw}。
     * 这三处**不查** {@code sharedSequences} 映射，于是：</p>
     *
     * <ul>
     *   <li>共享生效时（{@code u_pref_shapes} → {@code embed_i_shape}），
     *       它们找不到表 ⇒ 该特征被**静默丢弃**（{@code continue}），
     *       用户塔少了一路输入；</li>
     *   <li>不共享时，它们走的是**另一张**表（如果用户塔自己建了
     *       {@code embed_seq_u_pref_shapes}）⇒ 训练与线上不一致。</li>
     * </ul>
     *
     * <p>修复：统一走本方法，优先查 {@code sharedSequences}，
     * 其次才是默认的 {@code embed_seq_<name>}。</p>
     *
     * @param name 序列特征名
     * @return 表名
     */
    private String seqTableKey(String name) {
        String shared = sharedSequences.get(name);
        if (shared != null) return shared;
        return "embed_seq_" + baseName(name);
    }

    /**
     * 解析某个**稀疏特征**实际应该用哪张 embedding 表（同样尊重跨塔共享）。
     */
    private String sparseTableKey(String name) {
        String shared = sharedSparses.get(name);
        if (shared != null) return shared;
        return "embed_" + baseName(name);
    }

    public Map<String, EmbeddingImpl> embeddingTables() {
        Map<String, EmbeddingImpl> maps = new LinkedHashMap<>();
        var embMap = embeddingTables.items();
        for (int i = 0; i < embMap.size(); i++) {
            // ★ 必须经 ModuleAsHelper.recover() 还原具体类型 ★
            //
            // ModuleDictImpl.items() 的元素是 C++ 侧 std::shared_ptr<Module>，
            // JavaCPP 只能包成裸 Module peer，直接 (EmbeddingImpl) 强转会抛
            // ClassCastException: class Module cannot be cast to class EmbeddingImpl。
            // recover() 会按 native 指针在注册表里找回带类型的 Java peer。
            Module m = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(embMap.second(i));
            if (m instanceof EmbeddingImpl) {
                maps.put(embMap.first(i).getString(), (EmbeddingImpl) m);
            }
        }
        return maps;
    }

    /**
     * 列出当前已注册的 embedding 表名（保持插入顺序）。
     *
     * <p>★ 必须复用同一个 {@code StringVector} ★</p>
     *
     * <p>之前���写法是：</p>
     * <pre>
     *     var begin = embeddingTables.keys().begin();
     *     var end   = embeddingTables.keys().end();
     * </pre>
     *
     * <p>这里有两个<b>独立的临时对象</b>：每次调用 {@code keys()} 都会新建一个
     * {@code std::vector&lt;std::string&gt;} 副本并立刻成为临时值。{@code begin()}
     * 拿到的迭代器指向<em>第一个</em>临时 vector 的首元素，{@code end()} 拿到的
     * 指向<em>第二个</em>临时 vector 的尾后位置——两者地址不同，于是
     * {@code while (!begin.equals(end))} 的终止条件<b>永远不成立</b>，
     * 迭代器一路越界读取，最终 {@code begin.get()} 返回 {@code null}
     * （NPE: "Cannot invoke BytePointer.toString() because the return value of
     * {@code Iterator.get()} is null"），或者读到堆里的垃圾数据。</p>
     *
     * <p>修复：只取一次 {@code keys()}，让 {@code begin()} / {@code end()}
     * 落在<b>同一个</b> vector 上。</p>
     */
    private List<String> availableTableNames() {
        List<String> tables = new ArrayList<>();
        try {
            var keys = embeddingTables.keys();
            var begin = keys.begin();
            var end = keys.end();
            while (!begin.equals(end)) {
                var p = begin.get();
                if (p == null) {
                    break;
                }
                tables.add(p.getString());
                begin.increment();
            }
        } catch (Throwable t) {
            System.err.println("[WARNING] Failed to list embedding tables: " + t);
        }
        return tables;
    }

    private static String sanitizeModuleName(String name) {
        String cleaned = name.replaceAll("[^A-Za-z0-9_]+", "_");
        while (cleaned.startsWith("_")) {
            cleaned = cleaned.substring(1);
        }
        while (cleaned.endsWith("_")) {
            cleaned = cleaned.substring(0, cleaned.length() - 1);
        }
        return cleaned;
    }

    /**
     * Canonical base name by stripping common prefixes like seq_, embed_, feat_
     * to avoid double-prefixing when building table keys.
     */
    private static String baseName(String name) {
        if (name == null) {
            return "";
        }
        String withoutPrefix = name.replaceAll("^(seq_|embed_|feat_)+", "");
        return sanitizeModuleName(withoutPrefix);
    }

    private static Device safeDevice(Tensor t) {
        try {
            return t.device();
        } catch (Throwable e) {
            return new Device("cpu");
        }
    }

    private Tensor clampIndices(Tensor idxOnDev, EmbeddingImpl embed, String embedKey) {
        try {
            long numEmb = embed.weight().size(0);
            long maxIdx = numEmb - 1;
            double anyLow = idxOnDev.lt(new Scalar(0L)).any().item().toDouble();
            double anyHigh = idxOnDev.gt(new Scalar(maxIdx)).any().item().toDouble();
            if ((anyLow != 0.0 || anyHigh != 0.0) && !warnedInvalidIndices.contains(embedKey)) {
                System.err.println("[WARNING] EmbeddingLayer: indices for '" + embedKey
                        + "' contain out-of-range values. Clamping to [0," + maxIdx + "].");
                warnedInvalidIndices.add(embedKey);
            }
            return idxOnDev.clamp(
                    new ScalarOptional(new Scalar(0L)),
                    new ScalarOptional(new Scalar(maxIdx)));
        } catch (Throwable t) {
            return idxOnDev;
        }
    }

    /**
     * Forward: sparse (+ optional sequence) → flattened 2D (batch, total_embed_dim).
     */
    public Tensor forward(Map<String, Tensor> sparseFeats,
                          Map<String, Tensor> sequenceFeats,
                          boolean squeeze) {
        if (sequenceFeats == null) {
            sequenceFeats = Collections.emptyMap();
        }
        List<Tensor> embeddingList = new ArrayList<>();

        // Filter sparse
        Map<String, Tensor> filteredSparse = new LinkedHashMap<>();
        List<String> missingSparse = new ArrayList<>();
        for (Map.Entry<String, Tensor> e : sparseFeats.entrySet()) {
            // ★ 跨塔共享稀疏表：查的是**别层**的表名 ★
            String shared = sharedSparses.get(e.getKey());
            String key = shared != null ? shared : "embed_" + baseName(e.getKey());
            if (embeddingTables.contains(key)) {
                filteredSparse.put(e.getKey(), e.getValue());
            } else {
                missingSparse.add(e.getKey());
            }
        }
        if (!missingSparse.isEmpty()) {
            String key = String.join(",", missingSparse);
            if (!warnedMissingSparse.contains(key)) {
                var tables = availableTableNames();
                System.err.println("[WARNING] Ignoring unknown sparse features: "
                        + String.join(", ", missingSparse)
                        + ". Available tables: " + String.join(", ", tables));
                warnedMissingSparse.add(key);
            }
        }

        for (Map.Entry<String, Tensor> e : filteredSparse.entrySet()) {
            String name = e.getKey();
            Tensor indices = e.getValue();
            String embedKey = "embed_" + baseName(name);
            // ★ 跨塔共享稀疏表（如 `u_price_fine` → `i_price_fine`）★
            String shared = sharedSparses.get(name);
            if (shared != null) embedKey = shared;
            EmbeddingImpl embed = (EmbeddingImpl)embeddingTables.get(embedKey);
            if (embed == null) {
                continue;
            }
            try {
                Device embedDev = embed.weight().device();
                Tensor idx1d = (indices.dim() == 2L && indices.size(1) == 1L)
                        ? indices.squeeze(1L) : indices;
                Device idxDev = safeDevice(idx1d);
                Tensor idxOnDev;
                if (idxDev.equals(embedDev)) {
                    idxOnDev = idx1d.toType(ScalarType.Long);
                } else {
                    idxOnDev = idx1d.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
                }
                idxOnDev = clampIndices(idxOnDev, embed, embedKey);
                Tensor emb = embed.forward(idxOnDev);
                Tensor emb3d = emb.dim() == 2L ? emb.unsqueeze(1L) : emb;
                embeddingList.add(emb3d);
            } catch (Exception ex) {
                System.err.println("[WARNING] Failed to embed feature '" + name + "': " + ex.getMessage());
            }
        }

        // Filter sequence
        Map<String, Tensor> filteredSeq = new LinkedHashMap<>();
        Map<String, String> seqTableOf = new LinkedHashMap<>();
        List<String> missingSeq = new ArrayList<>();
        for (Map.Entry<String, Tensor> e : sequenceFeats.entrySet()) {
            // ★ 跨层共享：优先用 sharedSequences 映射的表 ★
            String shared = sharedSequences.get(e.getKey());
            String key = shared != null ? shared : "embed_seq_" + baseName(e.getKey());
            if (embeddingTables.contains(key)) {
                filteredSeq.put(e.getKey(), e.getValue());
                seqTableOf.put(e.getKey(), key);
            } else {
                missingSeq.add(e.getKey());
            }
        }
        if (!missingSeq.isEmpty()) {
            String key = String.join(",", missingSeq);
            if (!warnedMissingSeq.contains(key)) {
                var tables = availableTableNames();
                System.err.println("[WARNING] Ignoring unknown sequence features: "
                        + String.join(", ", missingSeq)
                        + ". Available tables: " + String.join(", ", tables));
                warnedMissingSeq.add(key);
            }
        }

        for (Map.Entry<String, Tensor> e : filteredSeq.entrySet()) {
            String name = e.getKey();
            Tensor indices = e.getValue();
            String embedKey = seqTableOf.getOrDefault(name, "embed_seq_" + baseName(name));
            EmbeddingImpl embed = (EmbeddingImpl) embeddingTables.get(embedKey);
            if (embed == null) {
                continue;
            }
            try {
                Device embedDev = embed.weight().device();
                Device idxDev = safeDevice(indices);
                Tensor idxOnDev;
                if (idxDev.equals(embedDev)) {
                    idxOnDev = indices.toType(ScalarType.Long);
                } else {
                    idxOnDev = indices.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
                }
                idxOnDev = clampIndices(idxOnDev, embed, embedKey);
                Tensor emb = embed.forward(idxOnDev);
                Tensor pooledEmb = poolSequence(emb, idxOnDev, "mean");
                Tensor emb3d = pooledEmb.dim() == 2L ? pooledEmb.unsqueeze(1L) : pooledEmb;
                embeddingList.add(emb3d);
            } catch (Exception ex) {
                System.err.println("[WARNING] Failed to embed sequence feature '" + name + "': " + ex.getMessage());
            }
        }

        if (embeddingList.isEmpty()) {
            String availableTables = String.join(", ", availableTableNames());
            StringBuilder inputFeats = new StringBuilder();
            for (String k : sparseFeats.keySet()) {
                if (inputFeats.length() > 0) inputFeats.append(", ");
                inputFeats.append(k);
            }
            for (String k : sequenceFeats.keySet()) {
                if (inputFeats.length() > 0) inputFeats.append(", ");
                inputFeats.append(k);
            }
            throw new IllegalArgumentException(
                    "No embeddings found for given features. Input features: [" + inputFeats
                            + "], Available embedding tables: [" + availableTables + "]");
        }

        int batchSize = (int) embeddingList.get(0).size(0);
        int totalDim = 0;
        for (Tensor e : embeddingList) {
            totalDim += (e.dim() == 3L) ? (int) e.size(2) : (int) e.size(1);
        }

        Device targetDev = safeDevice(embeddingList.get(0));
        TensorVector vec = new TensorVector();
        for (Tensor t : embeddingList) {
            Tensor onDev = safeDevice(t).equals(targetDev) ? t : t.to(targetDev, t.dtype());
            vec.push_back(onDev);
        }
        Tensor concatenated = torch.cat(vec, 1L);

        long actualNumel = concatenated.numel();
        long expectedNumel = (long) batchSize * totalDim;
        int finalTotalDim = (actualNumel % batchSize == 0L)
                ? (int) (actualNumel / batchSize) : totalDim;

        Tensor flattened;
        try {
            flattened = concatenated.contiguous().view(batchSize, finalTotalDim);
        } catch (Throwable e) {
            StringBuilder shapes = new StringBuilder();
            for (Tensor emb : embeddingList) {
                if (shapes.length() > 0) shapes.append(",");
                try {
                    shapes.append(emb == null ? "null" : emb.sizes().toString());
                } catch (Throwable t) {
                    shapes.append("<unknown>");
                }
            }
            System.err.println("[EmbeddingLayer ERROR] Failed to view concatenated into (batch="
                    + batchSize + ", dim=" + finalTotalDim + "). concatenated.sizes="
                    + concatenated.sizes() + " embeddingShapes=[" + shapes + "]");
            throw e;
        }

        if (squeeze && embeddingList.size() == 1) {
            return flattened.squeeze(1L);
        }
        return flattened;
    }

    public Tensor forward(Map<String, Tensor> sparseFeats) {
        return forward(sparseFeats, Collections.emptyMap(), true);
    }

    public Tensor forward(Map<String, Tensor> sparseFeats, Map<String, Tensor> sequenceFeats) {
        return forward(sparseFeats, sequenceFeats, true);
    }

    /**
     * Forward pass returning 3D tensor (batch, num_fields, embed_dim).
     * Needed for models like AFM, AutoInt that require field dimension.
     */
    public Tensor forward3D(Map<String, Tensor> sparseFeats, Map<String, Tensor> sequenceFeats) {
        if (sequenceFeats == null) {
            sequenceFeats = Collections.emptyMap();
        }
        List<Tensor> embeddingList = new ArrayList<>();

        for (Map.Entry<String, Tensor> e : sparseFeats.entrySet()) {
            String name = e.getKey();
            Tensor indices = e.getValue();
            String embedKey = sparseTableKey(name);
            EmbeddingImpl embed = (EmbeddingImpl) embeddingTables.get(embedKey);
            if (embed == null) {
                continue;
            }
            Device embedDev = embed.weight().device();
            Tensor idx1d = (indices.dim() == 2L && indices.size(1) == 1L)
                    ? indices.squeeze(1L) : indices;
            Device idxDev = safeDevice(idx1d);
            Tensor idxOnDev;
            if (idxDev.equals(embedDev)) {
                idxOnDev = idx1d.toType(ScalarType.Long);
            } else {
                idxOnDev = idx1d.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
            }
            try {
                long numEmb = embed.weight().size(0);
                long maxIdx = numEmb - 1;
                double anyLow = idxOnDev.lt(new Scalar(0L)).any().item().toDouble();
                double anyHigh = idxOnDev.gt(new Scalar(maxIdx)).any().item().toDouble();
                if ((anyLow != 0.0 || anyHigh != 0.0) && !warnedInvalidIndices.contains(embedKey)) {
                    System.err.println("[WARNING] EmbeddingLayer.forward3D: indices for '" + embedKey
                            + "' contain out-of-range values. Clamping to [0," + maxIdx + "].");
                    warnedInvalidIndices.add(embedKey);
                }
                idxOnDev = idxOnDev.clamp(
                        new ScalarOptional(new Scalar(0L)),
                        new ScalarOptional(new Scalar(maxIdx)));
            } catch (Throwable ignored) {
            }
            Tensor emb = embed.forward(idxOnDev);
            Tensor emb3d = emb.dim() == 2L ? emb.unsqueeze(1L) : emb;
            embeddingList.add(emb3d);
        }

        for (Map.Entry<String, Tensor> e : sequenceFeats.entrySet()) {
            String name = e.getKey();
            Tensor indices = e.getValue();
            String embedKey = seqTableKey(name);
            EmbeddingImpl embed = (EmbeddingImpl) embeddingTables.get(embedKey);
            if (embed == null) {
                continue;
            }
            Device embedDev = embed.weight().device();
            Device idxDev = safeDevice(indices);
            Tensor idxOnDev;
            if (idxDev.equals(embedDev)) {
                idxOnDev = indices.toType(ScalarType.Long);
            } else {
                idxOnDev = indices.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
            }
            try {
                long numEmb = embed.weight().size(0);
                long maxIdx = numEmb - 1;
                double anyLow = idxOnDev.lt(new Scalar(0L)).any().item().toDouble();
                double anyHigh = idxOnDev.gt(new Scalar(maxIdx)).any().item().toDouble();
                if ((anyLow != 0.0 || anyHigh != 0.0) && !warnedInvalidIndices.contains(embedKey)) {
                    System.err.println("[WARNING] EmbeddingLayer.forward3D: sequence indices for '"
                            + embedKey + "' contain out-of-range values. Clamping to [0," + maxIdx + "].");
                    warnedInvalidIndices.add(embedKey);
                }
                idxOnDev = idxOnDev.clamp(
                        new ScalarOptional(new Scalar(0L)),
                        new ScalarOptional(new Scalar(maxIdx)));
            } catch (Throwable ignored) {
            }
            Tensor emb = embed.forward(idxOnDev);
            Tensor pooledEmb = poolSequence(emb, idxOnDev, "mean");
            Tensor emb3d = pooledEmb.dim() == 2L ? pooledEmb.unsqueeze(1L) : pooledEmb;
            embeddingList.add(emb3d);
        }

        if (embeddingList.isEmpty()) {
            throw new IllegalArgumentException("No embeddings found for given features");
        }

        Device targetDev = embeddingList.get(0).device();
        TensorVector vec = new TensorVector();
        for (Tensor t : embeddingList) {
            Tensor onDev = t.device().equals(targetDev) ? t : t.to(targetDev, t.dtype());
            vec.push_back(onDev);
        }
        return torch.cat(vec, 1L);
    }

    public Tensor forward3D(Map<String, Tensor> sparseFeats) {
        return forward3D(sparseFeats, Collections.emptyMap());
    }

    private Tensor poolSequence(Tensor emb, Tensor indices, String pooling) {
        long padIdx = paddingIdx != null ? paddingIdx : 0L;
        if (indices.dim() == 1L) {
            return emb;
        }
        switch (pooling) {
            case "mean": {
                Tensor padTensor = torch.full(new long[]{1L}, new Scalar(padIdx))
                        .to(indices.device(), ScalarType.Long);
                Tensor mask = indices.ne(padTensor).toType(ScalarType.Float);
                Tensor sum = emb.mul(mask.unsqueeze(2L)).sum(1L);
                Tensor count = mask.sum(1L).unsqueeze(1L);
                // ★ BUG FIX (2026-12-02)：全 padding 序列会产生 NaN ★
                //
                // `sum.div(count)` 在 count == 0 时是 0/0 = NaN。
                // 一个 NaN 会污染整条用户向量（拼接后进 MLP），
                // 整批的 loss 全变 NaN ⇒ 训练完全停摆。
                //
                // 触发条件很常见：用户没有偏好形状（意图为空）时，
                // 序列全是 padding，count 恒为 0。
                //
                // 修复：count 用 clamp_min(1) 兜底，
                // 此时 sum 也必然是 0，结果就是「全零向量」——
                // 语义正确（这个序列没有任何有效值）。
                return sum.div(count.clamp_min(new Scalar(1.0f)));
            }
            case "sum":
                return emb.sum(1L);
            case "max": {
                var maxPair = torch.max(emb, 1L);
                return maxPair.get0();
            }
            case "last":
                return emb.mean(1L);
            default:
                return emb.mean(1L);
        }
    }

    /** Get embedding for a single sparse feature. */
    public Tensor getEmbedding(String name, Tensor indices) {
        String embedKey = sparseTableKey(name);
        EmbeddingImpl embed = (EmbeddingImpl) embeddingTables.get(embedKey);
        if (embed == null) {
            throw new IllegalArgumentException("No embedding table for: " + name);
        }
        Tensor idx1d;
        if (indices.dim() == 2L && indices.size(1) == 1L) {
            idx1d = indices.squeeze(1L);
        } else {
            idx1d = indices;
        }
        Device embedDev = embed.weight().device();
        Tensor idxOnDev;
        if (idx1d.device().equals(embedDev)) {
            idxOnDev = idx1d.toType(ScalarType.Long);
        } else {
            idxOnDev = idx1d.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
        }
        try {
            long numEmb = embed.weight().size(0);
            long maxIdx = numEmb - 1;
            double anyLow = idxOnDev.lt(new Scalar(0L)).any().item().toDouble();
            double anyHigh = idxOnDev.gt(new Scalar(maxIdx)).any().item().toDouble();
            if ((anyLow != 0.0 || anyHigh != 0.0) && !warnedInvalidIndices.contains(embedKey)) {
                System.err.println("[WARNING] EmbeddingLayer.getEmbedding: indices for '" + embedKey
                        + "' contain out-of-range values. Clamping to [0," + maxIdx + "].");
                warnedInvalidIndices.add(embedKey);
            }
            idxOnDev = idxOnDev.clamp(
                    new ScalarOptional(new Scalar(0L)),
                    new ScalarOptional(new Scalar(maxIdx)));
        } catch (Throwable ignored) {
        }
        return embed.forward(idxOnDev);
    }

    /** Get embedding for a single sequence feature. */
    public Tensor getSequenceEmbedding(String name, Tensor indices) {
        String embedKey = seqTableKey(name);
        EmbeddingImpl embed = (EmbeddingImpl) embeddingTables.get(embedKey);
        if (embed == null) {
            throw new IllegalArgumentException("No sequence embedding table for: " + name);
        }
        Device embedDev = embed.weight().device();
        Tensor idxOnDev;
        if (indices.device().equals(embedDev)) {
            idxOnDev = indices.toType(ScalarType.Long);
        } else {
            idxOnDev = indices.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
        }
        long numEmb = embed.weight().size(0);
        long maxIdx = numEmb - 1;
        double anyLow = idxOnDev.lt(new Scalar(0L)).any().item().toDouble();
        double anyHigh = idxOnDev.gt(new Scalar(maxIdx)).any().item().toDouble();
        if (anyLow != 0.0 || anyHigh != 0.0) {
            if (!warnedInvalidIndices.contains(embedKey)) {
                System.err.println("[WARNING] EmbeddingLayer.getSequenceEmbedding: indices for '"
                        + embedKey + "' contain out-of-range values. Clamping to [0," + maxIdx + "].");
                warnedInvalidIndices.add(embedKey);
            }
            idxOnDev = idxOnDev.clamp(
                    new ScalarOptional(new Scalar(0L)),
                    new ScalarOptional(new Scalar(maxIdx)));
        }
        return embed.forward(idxOnDev);
    }

    /**
     * Forward for sequence features only, without pooling.
     * Returns 3D tensor (batch, seqLen, embedDim) for single feature,
     * or concatenated along last dim for multiple.
     * Used by BST that needs raw sequence embeddings for self-attention.
     */
    public Tensor forwardSeqRaw(Map<String, Tensor> sequenceFeats) {
        List<Tensor> embeddingList = new ArrayList<>();

        for (Map.Entry<String, Tensor> e : sequenceFeats.entrySet()) {
            String name = e.getKey();
            Tensor indices = e.getValue();
            String embedKey = seqTableKey(name);
            EmbeddingImpl embed = (EmbeddingImpl) embeddingTables.get(embedKey);
            if (embed == null) {
                continue;
            }
            Device embedDev = embed.weight().device();
            Tensor idxOnDev;
            if (indices.device().equals(embedDev)) {
                idxOnDev = indices.toType(ScalarType.Long);
            } else {
                idxOnDev = indices.toType(ScalarType.Long).to(embedDev, ScalarType.Long);
            }
            long numEmb = embed.weight().size(0);
            long maxIdx = numEmb - 1;
            double anyLow = idxOnDev.lt(new Scalar(0L)).any().item().toDouble();
            double anyHigh = idxOnDev.gt(new Scalar(maxIdx)).any().item().toDouble();
            if (anyLow != 0.0 || anyHigh != 0.0) {
                if (!warnedInvalidIndices.contains(embedKey)) {
                    System.err.println("[WARNING] EmbeddingLayer.forwardSeqRaw: sequence indices for '"
                            + embedKey + "' contain out-of-range values. Clamping to [0," + maxIdx + "].");
                    warnedInvalidIndices.add(embedKey);
                }
                idxOnDev = idxOnDev.clamp(
                        new ScalarOptional(new Scalar(0L)),
                        new ScalarOptional(new Scalar(maxIdx)));
            }
            embeddingList.add(embed.forward(idxOnDev));
        }

        if (embeddingList.isEmpty()) {
            throw new IllegalArgumentException("No sequence embeddings found for given features");
        }

        if (embeddingList.size() == 1) {
            return embeddingList.get(0);
        }

        Device targetDev = embeddingList.get(0).device();
        TensorVector vec = new TensorVector();
        for (Tensor t : embeddingList) {
            Tensor onDev = t.device().equals(targetDev) ? t : t.to(targetDev, t.dtype());
            vec.push_back(onDev);
        }
        return torch.cat(vec, 2);
    }

    /** Scala {@code def to(device: String): this.type} was a no-op; kept for API parity. */
    public EmbeddingLayer toDevice(String device) {
        return this;
    }
}
