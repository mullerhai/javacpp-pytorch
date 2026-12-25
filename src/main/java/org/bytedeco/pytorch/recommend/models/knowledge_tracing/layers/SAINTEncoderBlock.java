/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/layers/Attention.scala
 *
 * Encoder block for SAINT.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LayerNormOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class SAINTEncoderBlock extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final MultiHeadAttention multiEn;
    private final LinearImpl ffnEn1;
    private final LinearImpl ffnEn2;
    private final LayerNormImpl ln1;
    private final LayerNormImpl ln2;
    private final DropoutImpl dropoutLayer;

    public SAINTEncoderBlock(int embedDim, int numHeads) {
        this(embedDim, numHeads, 256, 0.1f, DeviceSupport.backend());
    }

    public SAINTEncoderBlock(int embedDim, int numHeads, int ffnDim, float dropout, String device) {
        super("SAINTEncoderBlock");
        this.multiEn = new MultiHeadAttention(embedDim, numHeads, dropout, device);
        this.ffnEn1 = new LinearImpl(embedDim, ffnDim);
        this.ffnEn2 = new LinearImpl(ffnDim, embedDim);
        this.ln1 = new LayerNormImpl(new LayerNormOptions(layerNormShape(embedDim)));
        this.ln2 = new LayerNormImpl(new LayerNormOptions(layerNormShape(embedDim)));
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        register_module("multi_en", multiEn);
        register_module("ffn_en1", ffnEn1);
        register_module("ffn_en2", ffnEn2);
        register_module("ln1", ln1);
        register_module("ln2", ln2);
    
        ConstructorArgs.record(this, "embedDim", embedDim, "numHeads", numHeads, "ffnDim", ffnDim, "dropout", dropout, "device", device);
}

    private static LongVector layerNormShape(int d) {
        LongVector v = new LongVector(1);
        v.put(0, d);
        return v;
    }

    /**
     * Encoder block 输入组装。
     *
     * <p><b>注意（修复说明）</b>：调用方 {@link SAINT#forward} 传入的
     * {@code inEx} 已经是 {@code exEmb + catEmb}，
     * {@code inCat} / {@code inPos} 是 cat 与 pos 的<b>原始</b> embedding。
     * 早期版本在此处做 {@code inEx.add(inCat).add(inPos)}，
     * 导致 category embedding 被<b>重复相加两次</b>（权重 2×），
     * 与 SAINT 原论文的 {@code [q + c + p]} 单次相加语义不一致。</p>
     *
     * <p>现在只补上尚未加入的 position embedding，
     * 保证 ex / cat / pos 各贡献一次。</p>
     */
    public Tensor forward(Tensor inEx, Tensor inCat, Tensor inPos) {
        Tensor combined = inEx.add(inPos);
        Tensor attended = multiEn.forward(combined, combined, combined);
        Tensor withResidual1 = combined.add(dropoutLayer.forward(attended));
        Tensor normed1 = ln1.forward(withResidual1);

        Tensor ffnOut = dropoutLayer.forward(ffnEn2.forward(torch.relu(ffnEn1.forward(normed1))));
        return ln2.forward(normed1.add(ffnOut));
    }
}
