/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/DIEN.scala
 *
 * Deep Interest Evolution Network (DIEN, AAAI'2019).
 * Reference: https://arxiv.org/pdf/1809.03672
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.T_TensorTensor_T;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.GRUImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.options.GRUOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.Features;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class DIEN extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final List<SequenceFeature> sequenceFeatures;
    private final long historyDim;
    private final EmbeddingLayer embedding;

    // ★★★ 模型结构：只用 ModuleListImpl，不保留任何 Java layer 数组 ★★★
    //
    // 【为什么不需要 layer 数组】
    // 曾经的写法是同时持有 `GRUImpl[] interestExtractors` /
    // `RankingAUGRU[] interestEvolvers`，原因是「ModuleListImpl.get(i) 返回的是
    // 裸基类 Module peer，forwardT_TensorTensor_T 落不到 Java 子类覆写」。
    // 但那个 workaround 是**误诊** —— 真正的根因在框架层：
    //
    //   preset 注册的是 Info("torch::nn::ModuleListImpl::operator[]")，
    //   而 JavaCPP Parser 查找的 key 是 "...::operator []"（**中间有空格**，
    //   来自 Parser.operator() 把 '[' ']' 原样拼回）。
    //   InfoMap.get() 是精确 key 查找，normalize 不会去掉这个空格
    //   -> key 永不命中 -> get() 的 javaText 包装被静默丢弃
    //   -> get(i) 只能返回裸 Module peer。
    //
    // 框架层修好之后（见 presets/torch.java 里 operator [] 的 Info key，
    // 以及 ModuleAsHelper.recover 的注册表命中逻辑）：
    //   get(i) 直接返回**带 Java 具体类型**的 peer
    //     -> forwardT_TensorTensor_T 的 Java 虚分派自然命中
    //        RegulationModule / RankingAUGRU 的覆写
    //     -> 模型层只剩 ModuleListImpl 一层，与 PyTorch 的
    //        nn.ModuleList 语义完全一致。
    //
    // 【保持模型结构的收益】
    //   * named_modules() / named_parameters() 层级正确（不会多出一层
    //     Java 数组带来的重复注册）；
    //   * state_dict 的 key 路径与 Python 版一致（interest_extractor_0.…）；
    //   * .to(device) 递归搬运参数只走 ModuleList 一条路径。
    private final ModuleListImpl interestExtractorLayers = new ModuleListImpl();
    private final ModuleListImpl interestEvolvingLayers = new ModuleListImpl();
    private final MLP mlp;

    public DIEN(List<? extends Feature> features, List<SequenceFeature> sequenceFeatures) {
        this(features, sequenceFeatures, 8, new long[]{256L, 128L}, 0.2f, DeviceSupport.backend());
    }

    public DIEN(List<? extends Feature> features, List<SequenceFeature> sequenceFeatures,
                int embedDim, long[] mlpDims, float dropout, String device) {
        super("DIEN");
        if (features == null || features.isEmpty()) {
            throw new IllegalArgumentException("DIEN: features cannot be empty");
        }
        if (sequenceFeatures == null || sequenceFeatures.isEmpty()) {
            throw new IllegalArgumentException("DIEN: sequenceFeatures cannot be empty");
        }
        this.sequenceFeatures = new ArrayList<>(sequenceFeatures);

        long sparseDim = Features.calcSparseDim(new ArrayList<>(features));
        long histDim = 0L;
        for (SequenceFeature sf : this.sequenceFeatures) {
            histDim += sf.embedDim();
        }
        this.historyDim = histDim;
        long totalDim = sparseDim + historyDim;

        List<Feature> allFeats = new ArrayList<>();
        allFeats.addAll(features);
        allFeats.addAll(this.sequenceFeatures);
        this.embedding = new EmbeddingLayer(allFeats, embedDim, device);
        register_module("embedding", embedding);

        int nSeq = this.sequenceFeatures.size();

        for (int i = 0; i < nSeq; i++) {
            SequenceFeature fea = this.sequenceFeatures.get(i);
            GRUOptions opts = new GRUOptions(fea.embedDim(), fea.embedDim());
            opts.batch_first().put(true);
            GRUImpl gru = new GRUImpl(opts);
            register_module("interest_extractor_" + i, gru);
            interestExtractorLayers.insert(i, gru);
        }

        for (int i = 0; i < nSeq; i++) {
            RankingAUGRU augru = new RankingAUGRU(this.sequenceFeatures.get(i).embedDim(), device);
            register_module("interest_evolving_" + i, augru);
            interestEvolvingLayers.insert(i, augru);
        }

        // Top MLP — activation fixed to "dice" as in the paper.
        this.mlp = new MLP(totalDim, mlpDims, 1L, "dice", dropout, false, device);
        register_module("mlp", mlp);

        // ★ 统一把整棵子树搬到目标设备 ★
        // GRU（兴趣抽取器）与 AUGRU（兴趣演化器）的权重默认在 CPU 上，
        // 与 MPS 激活做 mm 会报
        // "Tensor for argument #1 'mat1' is on CPU, but expected it to be on GPU"。
        if (device != null && !"cpu".equals(device)) {
            this.to(new Device(device), false);
        }

        ConstructorArgs.record(this, "features", features, "sequenceFeatures", sequenceFeatures, "embedDim", embedDim, "mlpDims", mlpDims, "dropout", dropout, "device", device);
    }

    public Tensor forward(Map<String, Tensor> sparseFeats, Map<String, Tensor> seqFeats) {
        Tensor featEmb = embedding.forward(sparseFeats, Collections.emptyMap(), true);
        Tensor seqEmb = embedding.forwardSeqRaw(seqFeats);

        List<Tensor> interestOut = new ArrayList<>();
        int offset = 0;
        for (int i = 0; i < sequenceFeatures.size(); i++) {
            int dim = sequenceFeatures.get(i).embedDim();
            Tensor seq = seqEmb.narrow(2, offset, dim);
            offset += dim;
            Tensor mask = getMask(seqFeats, sequenceFeatures.get(i));

            // ModuleListImpl.get(i) 已由框架层修好：返回带 Java 具体类型的 peer
            // （GRUImpl / RankingAUGRU），所以 forwardT_* 的虚分派自然命中覆写。
            //
            // GRU returns (output [B,T,H], h_n [num_layers,B,H]).
            // Use get0() = full sequence output for AUGRU evolution (get1 was a Scala/C++ port bug).
            T_TensorTensor_T gruRet = interestExtractorLayers.get(i).forwardT_TensorTensor_T(seq);
            Tensor gruOut = gruRet.get0();
            if (gruOut == null || gruOut.isNull()) {
                throw new IllegalStateException(
                        "DIEN: GRU forward returned a null output for sequence feature #" + i);
            }

            long seqLen = gruOut.size(1);
            Tensor targetEmb = gruOut.select(1, seqLen - 1);
            TensorVector history_target_mask = new TensorVector();
            history_target_mask.push_back(gruOut);
            history_target_mask.push_back(targetEmb);
            history_target_mask.push_back(mask);
            TensorVector augruOut = interestEvolvingLayers.get(i).forward(history_target_mask);
            interestOut.add(augruOut.get(1).unsqueeze(1L)); // lastHidden
        }

        TensorVector iVec = new TensorVector();
        for (Tensor t : interestOut) iVec.push_back(t);
        // 每个 interestOut 是 (B, 1, H)，cat 后是 (B, nSeq, H)
        Tensor historyOut = torch.cat(iVec, 1L);
        // ★ 形状修正 ★
        // 原来写的是 historyOut.view(-1L, historyDim)：
        //   historyDim = Σ embedDim_i，多序列特征时 (B, nSeq, ΣH) 根本reshape 不成 (B, historyDim)。
        // 正确做法：把每个序列特征的最后隐状态拼接成 (B, ΣH)，
        // 即 historyDim = Σ embedDim_i 恰好等于 Σ H_i。
        TensorVector hVec = new TensorVector();
        for (Tensor t : interestOut) {
            // (B, 1, H) -> (B, H)
            hVec.push_back(t.squeeze(1L));
        }
        Tensor historyFlat = hVec.size() == 1 ? hVec.get(0) : torch.cat(hVec, 1L);
        historyFlat = historyFlat.view(new long[]{-1L, historyDim});

        TensorVector mVec = new TensorVector();
        mVec.push_back(historyFlat);
        mVec.push_back(featEmb);
        Tensor mlpIn = torch.cat(mVec, 1L);
        return mlp.forward(mlpIn).squeeze(1L);
    }

    private Tensor getMask(Map<String, Tensor> seqFeats, SequenceFeature sf) {
        Tensor raw = seqFeats.get(sf.name());
        return raw.ne(new Scalar(0L)).toType(ScalarType.Float).squeeze(-1L);
    }
}
