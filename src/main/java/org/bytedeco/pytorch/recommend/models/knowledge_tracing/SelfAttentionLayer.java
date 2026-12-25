/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/ATDKT.scala
 * (SelfAttentionLayer)
 *
 * Self-Attention layer for capturing important historical patterns in AT-DKT.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LayerNormOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.DevConst;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class SelfAttentionLayer extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int embedDim;
    private final int numHeads;
    private final int headDim;
    private final LinearImpl qLinear;
    private final LinearImpl kLinear;
    private final LinearImpl vLinear;
    private final LinearImpl outLinear;
    private final DropoutImpl dropoutLayer;
    private final LayerNormImpl ln;

    public SelfAttentionLayer(int embedDim, int numHeads) {
        this(embedDim, numHeads, 0.1f, DeviceSupport.backend());
    }

    public SelfAttentionLayer(int embedDim, int numHeads, float dropout, String device) {
        super("SelfAttentionLayer");
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by numHeads");
        }
        this.embedDim = embedDim;
        this.numHeads = numHeads;
        this.headDim = embedDim / numHeads;

        this.qLinear = new LinearImpl(embedDim, embedDim);
        this.kLinear = new LinearImpl(embedDim, embedDim);
        this.vLinear = new LinearImpl(embedDim, embedDim);
        this.outLinear = new LinearImpl(embedDim, embedDim);
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        LongVector shape = new LongVector(1);
        shape.put(0, embedDim);
        this.ln = new LayerNormImpl(new LayerNormOptions(shape));

        register_module("q_linear", qLinear);
        register_module("k_linear", kLinear);
        register_module("v_linear", vLinear);
        register_module("out_linear", outLinear);
        register_module("ln", ln);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            // ★ 用 Module.to(dev) 一次性把「自身参数 + 所有子模块」搬到目标设备 ★
            //
            // 逐个子模块 to() 会漏掉 LayerNorm（ln）——
            // LayerNormImpl 的 weight/bias 是它自己的参数，
            // 不搬的话 layer_norm_mps 会报 "Passed CPU tensor to MPS op"。
            to(dev, false);
        }
    
        ConstructorArgs.record(this, "embedDim", embedDim, "numHeads", numHeads, "dropout", dropout, "device", device);
}

    @Override
    public Tensor forward(Tensor x) {
        int batchSize = (int) x.size(0);
        int seqLen = (int) x.size(1);

        Tensor q = qLinear.forward(x).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);
        Tensor k = kLinear.forward(x).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);
        Tensor v = vLinear.forward(x).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);

        Scalar scale = new Scalar((float) Math.sqrt(headDim));
        Tensor scores = torch.matmul(q, k.transpose(2, 3)).div(scale);

        if (seqLen > 1) {
            // ★ 修复：因果掩码必须是 -1e9（负值） ★
            // 早期版本用 +1e9：被掩位置（严格未来）反而拿到**最大**注意力权重，
            // 恰好与因果掩码的意图相反 —— 模型在"偷看未来"。
            // 正确做法：给未来位置加一个足够小的值（-1e9），
            // softmax 后其权重 ≈ 0。
            // ★ 掩码常量必须与 scores 同设备 ★
            // torch.ones 默认在 CPU 上分配，与 MPS 的 scores 相加会报
            //   "Expected all tensors to be on the same device, but found at least two devices"
            Tensor ones = DevConst.ones(scores, seqLen, seqLen);
            Tensor causalMask = torch.triu(ones, 1).unsqueeze(0).unsqueeze(0);
            scores = scores.add(causalMask.mul(new Scalar(-1e9)));
        }

        Tensor attnWeights = scores.softmax(-1);
        Tensor attended = torch.matmul(dropoutLayer.forward(attnWeights), v);
        Tensor reshaped = attended.transpose(1, 2).contiguous().view(batchSize, seqLen, embedDim);
        Tensor out = outLinear.forward(reshaped);
        return ln.forward(x.add(out));
    }
}
