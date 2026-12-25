/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/AKT.scala (SimpleKT)
 *
 * SimpleKT: Simplified Knowledge Tracing — cross-attention without difficulty modeling.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.options.EmbeddingOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers.CosinePositionalEmbedding;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers.TransformerLayer;

import java.util.ArrayList;
import java.util.List;
import org.bytedeco.pytorch.recommend.TorchOps;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class SimpleKT extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final long numConcepts;
    private final EmbeddingImpl qEmbed;
    private final EmbeddingImpl qaEmbed;
    private final CosinePositionalEmbedding posEmbed;
    private final ModuleListImpl blocks = new ModuleListImpl();
//    private final List<TransformerLayer> blocks = new ArrayList<>();
    private final MLP outLayer;
    private final DropoutImpl dropoutLayer;

    public SimpleKT(long numConcepts) {
        this(numConcepts, 64, 8, 2, 256, 0.1f, DeviceSupport.backend());
    }

    public SimpleKT(
            long numConcepts,
            int embedDim,
            int numHeads,
            int numBlocks,
            int ffnDim,
            float dropout,
            String device) {
        super("SimpleKT");
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by numHeads");
        }
        this.numConcepts = numConcepts;

        this.qEmbed = new EmbeddingImpl(new EmbeddingOptions(numConcepts + 1, embedDim));
        this.qaEmbed = new EmbeddingImpl(new EmbeddingOptions(numConcepts * 2, embedDim));
        register_module("q_embed", qEmbed);
        register_module("qa_embed", qaEmbed);

        this.posEmbed = new CosinePositionalEmbedding(embedDim, 512, device);
        register_module("pos_embed", posEmbed);

        for (int i = 0; i < numBlocks; i++) {
            TransformerLayer layer = new TransformerLayer(embedDim, numHeads, ffnDim, dropout, device);
            register_module("block_" + i, layer);
            blocks.push_back(layer);
        }

        this.outLayer = new MLP(embedDim * 2L, new long[]{(long) embedDim}, 1L, "relu", dropout,
                false, false, true, device);
        register_module("out_layer", outLayer);

        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            qEmbed.to(dev, false);
            qaEmbed.to(dev, false);
            outLayer.to(dev, false);
        }
    
        ConstructorArgs.record(this, "numConcepts", numConcepts, "embedDim", embedDim, "numHeads", numHeads, "numBlocks", numBlocks, "ffnDim", ffnDim, "dropout", dropout, "device", device);
}

    public Tensor forward(Tensor conceptIds, Tensor responses) {
        Tensor conceptIdsLong = conceptIds.toType(ScalarType.Long);
        Tensor responsesLong = responses.toType(ScalarType.Long);
        long maxInteractionId = numConcepts * 2 - 1;
        Tensor interactionIdsBase = TorchOps.mulInt(responsesLong, numConcepts);
        Tensor interactionIdsRaw = conceptIdsLong.add(interactionIdsBase);
        Tensor interactionIdsClamped = interactionIdsRaw.clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar((long) maxInteractionId)))
                .toType(ScalarType.Long);

        Tensor qaEmb = qaEmbed.forward(interactionIdsClamped);
        Tensor posEnc = posEmbed.forward(qaEmb);
        qaEmb = qaEmb.add(posEnc);

        // Note: Scala clamps qIds with maxScalar = maxInteractionId (same as interaction),
        // not maxQId — mirror source exactly.
        Tensor qIdsClamped = conceptIdsLong.clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar((long) maxInteractionId)))
                .toType(ScalarType.Long);
        Tensor qEmb = qEmbed.forward(qIdsClamped);
        Tensor posEncQ = posEmbed.forward(qEmb);
        Tensor adjQEmb = qEmb.add(posEncQ);

        Tensor x = adjQEmb;
        for (int i = 0; i < blocks.size(); i++) {
            // ★ 必须向下转型为 TransformerLayer ★
            // ModuleListImpl.get(i) 的静态返回类型是 Module，Module 上没有
            // forward(Tensor, int) 重载，Java 于是把 (x, 0) 匹配到变参版
            // forward(Tensor, long...) → 原生 forward_tensor_output_size →
            // "Module::forward_tensor_output_size(input, output_size) is not
            // implemented for TransformerLayer"。
            // 转型后命中 TransformerLayer.forward(Tensor, int)。
            x = ((TransformerLayer) blocks.get(i)).forward(x, 0);
        }

        Tensor concatQa = torch.cat(new TensorVector(x, adjQEmb), 2);
        Tensor logits = outLayer.forward(concatQa);
        return logits.sigmoid().squeeze(2);
    }

    public Tensor predict(Tensor conceptIds, Tensor responses) {
        return forward(conceptIds, responses);
    }
}
