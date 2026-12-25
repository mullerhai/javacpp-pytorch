/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/PNN.scala
 *
 * Product-based Neural Network (PNN). Reference: Song et al., 2016.
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;
import org.bytedeco.pytorch.recommend.basic.layers.InnerProductNetwork;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;
import org.bytedeco.pytorch.recommend.basic.layers.OuterProductNetwork;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class PNN extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final String productType;
    private final int numFields;
    private final int embedDim;
    private final int embedFlatDim;
    private final int productDim;
    private final int mlpInputDim;
    private final EmbeddingLayer embeddingLayer;
    private final OuterProductNetwork outerNet; // null if inner
    private final MLP mlp;

    public PNN(List<? extends Feature> features) {
        this(features, 8, new long[]{256L, 128L, 64L}, "inner", 0.2f, DeviceSupport.backend());
    }

    public PNN(List<? extends Feature> features, int embedDim, long[] mlpDims,
               String productType, float dropout, String device) {
        super("PNN");
        if (features == null || features.isEmpty()) {
            throw new IllegalArgumentException("features cannot be empty");
        }
        if (!"inner".equals(productType) && !"outer".equals(productType)) {
            throw new IllegalArgumentException(
                    "productType must be 'inner' or 'outer', got " + productType);
        }
        this.productType = productType;
        this.embedDim = embedDim;

        int nf = 0;
        for (Feature f : features) {
            if (f instanceof SparseFeature) nf++;
        }
        if (nf < 2) {
            throw new IllegalArgumentException("PNN requires at least 2 sparse features");
        }
        this.numFields = nf;
        int numPairs = (numFields * (numFields - 1)) / 2;
        this.embedFlatDim = numFields * embedDim;
        this.productDim = "inner".equals(productType) ? numPairs : numPairs * embedDim;
        this.mlpInputDim = embedFlatDim + productDim;

        this.embeddingLayer = new EmbeddingLayer(new ArrayList<>(features), embedDim, device);
        register_module("embedding", embeddingLayer);

        if ("outer".equals(productType)) {
            this.outerNet = new OuterProductNetwork(numFields, embedDim, "vec", device);
            register_module("opn", outerNet);
        } else {
            this.outerNet = null;
        }

        this.mlp = new MLP(mlpInputDim, mlpDims, 1L, "relu", dropout, false, device);
        register_module("mlp", mlp);

        if (device != null && !"cpu".equals(device)) {
            mlp.to(new Device(device), false);
        }
    
        ConstructorArgs.record(this, "features", features, "embedDim", embedDim, "mlpDims", mlpDims, "productType", productType, "dropout", dropout, "device", device);
}

    public Tensor forward(Map<String, Tensor> sparseFeats, Map<String, Tensor> denseFeats) {
        Tensor embeddings = embeddingLayer.forward3D(sparseFeats);
        long batch = embeddings.size(0);
        Tensor flatEmbed = embeddingLayer.forward(sparseFeats);

        Tensor productFeatures;
        if ("inner".equals(productType)) {
            productFeatures = new InnerProductNetwork().forward(embeddings);
        } else {
            if (outerNet == null) {
                throw new IllegalStateException("outerNet not initialized");
            }
            productFeatures = outerNet.forward(embeddings);
        }

        //
        // 关键：用 torch.cat 拼装 MLP 输入，**不要**用
        // 「torch.zeros + narrow().copy_()」的写法。
        //
        // 原因：tracer 在导出 ONNX / TorchScript 时会把 torch.zeros 的
        // 结果当作**常量**（因为形状都是静态的），随后的 in-place copy_
        // 修改的是那个常量节点，而不是新建的张量。于是导出的图里
        // 「拼接」这一步丢失，MLP 拿到的是全 0 或部分写入的输入，
        // 数值与 eager 前向对不上（PNN 偏差达 7.5e-2）。
        //
        // torch.cat 是纯函数式操作，tracer 会正确记录成 Concat 节点。
        var targetDev = flatEmbed.device();
        Tensor left = flatEmbed.view(batch, embedFlatDim);

        Tensor prodOnDev;
        try {
            prodOnDev = productFeatures.to(targetDev, productFeatures.dtype());
        } catch (Throwable t) {
            long d0 = productFeatures.size(0);
            long d1 = productFeatures.dim() > 1L ? productFeatures.size(1) : 1L;
            TensorOptions opts = new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));
            Tensor tmp = torch.zeros(new long[]{d0, d1}, opts).to(targetDev, ScalarType.Float);
            tmp.copy_(productFeatures);
            prodOnDev = tmp;
        }
        Tensor right = prodOnDev.view(batch, productDim);

        TensorVector parts = new TensorVector();
        parts.push_back(left);
        parts.push_back(right);
        Tensor mlpInput = torch.cat(parts, 1L);

        return mlp.forward(mlpInput).squeeze(1);
    }

    public Tensor forward(Map<String, Tensor> sparseFeats) {
        return forward(sparseFeats, Collections.emptyMap());
    }
}
