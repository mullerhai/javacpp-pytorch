/*
 * Ported from torch-rechub-scala: torchrec/models/matching/STAMP.scala
 *
 * STAMP — Short-Term Attention/Memory Priority Model (CIKM'2018).
 * Reference: https://dl.acm.org/doi/10.1145/3219819.3219950
 */
package org.bytedeco.pytorch.recommend.models.matching;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.TanhImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.options.EmbeddingOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;

import java.util.List;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class STAMP extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final String seqFeatureName;
    private final int embedDim;
    private final EmbeddingImpl itemEmbedding;
    private final Tensor w0, w1T, w2T, w3T, bA;
    private final SequentialImpl fS;
    private final SequentialImpl fT;

    public STAMP(List<? extends Feature> features) {
        this(features, 8, 0.1f, 0.05f, -1, DeviceSupport.backend());
    }

    public STAMP(List<? extends Feature> features, int embedDim, int attentionDim, String device) {
        this(features, embedDim, 0.1f, 0.05f, attentionDim, device);
    }

    public STAMP(List<? extends Feature> features, int embedDim, float weightStd, float embStd,
                 int attentionDim, String device) {
        super("STAMP");
        // attentionDim kept for API parity
        if (features == null || features.isEmpty()) {
            throw new IllegalArgumentException("STAMP: features cannot be empty");
        }
        if (embedDim <= 0) {
            throw new IllegalArgumentException("STAMP: embedDim must be > 0, got " + embedDim);
        }
        this.embedDim = embedDim;

        Feature head = features.get(0);
        if (!(head instanceof SequenceFeature)) {
            throw new IllegalArgumentException(
                    "STAMP expects a SequenceFeature as the first feature, got: "
                            + head.getClass().getSimpleName());
        }
        SequenceFeature seqFeature = (SequenceFeature) head;
        this.seqFeatureName = seqFeature.name();
        long vocabSize = seqFeature.vocabSize();

        EmbeddingOptions opts = new EmbeddingOptions(vocabSize, embedDim);
        opts.padding_idx().put(new LongOptional(0L));
        this.itemEmbedding = new EmbeddingImpl(opts);
        torch.normal_(itemEmbedding.weight(), 0.0, embStd);
        register_module("item_emb", itemEmbedding);

        TensorOptions fOpts = new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));

        this.w0 = torch.zeros(new long[]{embedDim, 1L}, fOpts);
        torch.normal_(w0, 0.0, weightStd);
        register_parameter("w_0", w0);

        this.w1T = torch.zeros(new long[]{embedDim, embedDim}, fOpts);
        torch.normal_(w1T, 0.0, weightStd);
        register_parameter("w_1_t", w1T);

        this.w2T = torch.zeros(new long[]{embedDim, embedDim}, fOpts);
        torch.normal_(w2T, 0.0, weightStd);
        register_parameter("w_2_t", w2T);

        this.w3T = torch.zeros(new long[]{embedDim, embedDim}, fOpts);
        torch.normal_(w3T, 0.0, weightStd);
        register_parameter("w_3_t", w3T);

        this.bA = torch.zeros(new long[]{embedDim}, fOpts);
        register_parameter("b_a", bA);

        this.fS = new SequentialImpl();
        fS.push_back("tanh_s", new TanhImpl());
        fS.push_back("linear_s", new LinearImpl(embedDim, embedDim));
        register_module("f_s", fS);

        this.fT = new SequentialImpl();
        fT.push_back("tanh_t", new TanhImpl());
        fT.push_back("linear_t", new LinearImpl(embedDim, embedDim));
        register_module("f_t", fT);
    
        ConstructorArgs.record(this, "features", features, "embedDim", embedDim, "weightStd", weightStd, "embStd", embStd, "attentionDim", attentionDim, "device", device);
}

    public String seqFeatureName() {
        return seqFeatureName;
    }

    @Override
    public Tensor forward(Tensor sequence) {
        Tensor input = sequence.toType(ScalarType.Long);

        Tensor valueMask = input.ne(new Scalar(0L)).unsqueeze(-1L);
        Tensor valueMaskF = valueMask.toType(ScalarType.Float);
        Tensor valueCounts = valueMaskF.sum(1L).unsqueeze(-1L);
        Tensor itemEmbBatch = itemEmbedding.forward(input).mul(valueMaskF);

        // x_t: embedding of the last valid token per row
        //
        // 用 index_select 代替 gather：
        // libtorch 的 ONNX 导出器把 aten::gather 拆成两层 Gather 时会把
        // 索引维度算错（实测把 [batch, seq] 的张量 gather 成 1 维 [seq]，
        // 导致下游 MatMul 维度不匹配）。
        // aten::index_select 在 ONNX 里映射成单层 Gather(axis)，语义稳定。
        //
        // squeeze 也用 select 代替：导出器会把 aten::squeeze 的 axes 转换错
        // （实测把 shape 里的维度值当成 axes，报
        //  "Dimension of input 1 must be 1 instead of 8"）。
        Tensor lastIdx = valueCounts.select(1L, 0L)      // [batch, 1]
                .sub(new Scalar(1.0f)).toType(ScalarType.Long);
        Tensor lastIdxFlat = lastIdx.reshape(new long[]{-1L});   // [batch]
        Tensor lastTokens = torch.index_select(input, 1L, lastIdxFlat);  // [batch, 1]
        Tensor xT = itemEmbedding.forward(lastTokens).select(1L, 0L);    // [batch, embedDim]

        // m_s: mean-pooled, masked history
        Tensor mS = itemEmbBatch.sum(new long[]{1L}).div(valueCounts.select(1L, 0L)).unsqueeze(1L);

        // a = normalize(sigmoid(... ) @ w_0) * value_mask
        Tensor preSigmoid = torch.matmul(itemEmbBatch, w1T)
                .add(torch.matmul(xT.unsqueeze(1L), w2T.unsqueeze(0L)))
                .add(torch.matmul(mS, w3T.unsqueeze(0L)))
                .add(bA);
        Tensor preAttn = preSigmoid.sigmoid().matmul(w0).mul(valueMaskF);
        Tensor a = preAttn.div(
                preAttn.sum(new long[]{1L}).clamp_min(new Scalar(1e-9)).unsqueeze(-1L));

        // m_a = (a * item_emb).sum(1) + m_s
        Tensor mA = torch.mul(a, itemEmbBatch).sum(1L).add(mS.select(1L, 0L));

        Tensor hS = fS.forward(mA);
        Tensor hT = fT.forward(xT);
        return hS.mul(hT);
    }
}
