/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/layers/Attention.scala
 *
 * Standard Multi-head self-attention.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.recommend.DeviceSupport;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class MultiHeadAttention extends Module {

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
    private final String device;

    public MultiHeadAttention(int embedDim, int numHeads) {
        this(embedDim, numHeads, 0.1f, DeviceSupport.backend());
    }

    public MultiHeadAttention(int embedDim, int numHeads, float dropout, String device) {
        super("MultiHeadAttention");
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by numHeads");
        }
        this.embedDim = embedDim;
        this.numHeads = numHeads;
        this.headDim = embedDim / numHeads;
        this.device = device;

        this.qLinear = new LinearImpl(embedDim, embedDim);
        this.kLinear = new LinearImpl(embedDim, embedDim);
        this.vLinear = new LinearImpl(embedDim, embedDim);
        this.outLinear = new LinearImpl(embedDim, embedDim);
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        register_module("q_linear", qLinear);
        register_module("k_linear", kLinear);
        register_module("v_linear", vLinear);
        register_module("out_linear", outLinear);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            qLinear.to(dev, false);
            kLinear.to(dev, false);
            vLinear.to(dev, false);
            outLinear.to(dev, false);
        }
    
        ConstructorArgs.record(this, "embedDim", embedDim, "numHeads", numHeads, "dropout", dropout, "device", device);
}

    public Tensor forward(Tensor q, Tensor k, Tensor v, Tensor mask) {
        int batchSize = (int) q.size(0);
        int seqLen = (int) q.size(1);

        Tensor qProj = qLinear.forward(q).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);
        Tensor kProj = kLinear.forward(k).view(batchSize, (int) k.size(1), numHeads, headDim).transpose(1, 2);
        Tensor vProj = vLinear.forward(v).view(batchSize, (int) v.size(1), numHeads, headDim).transpose(1, 2);

        Scalar scale = new Scalar((float) Math.sqrt(headDim));
        Tensor scores = torch.matmul(qProj, kProj.transpose(2, 3)).div(scale);

        if (mask != null && !mask.isNull() && mask.numel() > 0) {
            scores = scores.add(mask);
        }

        Tensor attnWeights = scores.softmax(-1);
        Tensor attended = torch.matmul(dropoutLayer.forward(attnWeights), vProj);
        Tensor reshaped = attended.transpose(1, 2).contiguous().view(batchSize, seqLen, embedDim);
        return outLinear.forward(reshaped);
    }

    public Tensor forward(Tensor q, Tensor k, Tensor v) {
        return forward(q, k, v, null);
    }

    /**
     * 自注意力 + <b>因果掩码</b>（causal mask）。
     *
     * <p><b>为什么必须加因果掩码</b>：序列推荐 / 知识追踪的 decoder 阶段，
     * 位置 t 的预测只允许看到 {@code [0..t]} 的 token。若不掩码，
     * 位置 t 的注意力会直接"看到"位置 t+1 的答案 token，
     * 训练时指标会虚高（未来答案泄漏），上线后推理时因为没有未来 token
     * 而彻底失效（train/serve skew）。</p>
     *
     * <p><b>掩码方向</b>：{@code torch.triu(ones, 1)} 得到上三角（不含对角线）为 1 的矩阵，
     * 即"严格未来"位置。用它乘以 {@code -1e9} 后加到 scores 上，
     * softmax 后这些位置的权重约等于 0。</p>
     *
     * <p><b>符号很关键</b>：必须是 <b>减</b>（-1e9），不是加（+1e9）。
     * 加 +1e9 会让被掩位置获得<b>最大</b>注意力权重，
     * 等于把注意力权重分配给了未来的 token，恰好与因果掩码的意图相反。</p>
     *
     * @param q     query 输入 (B, L, D)
     * @param kv    key/value 输入 (B, L, D)
     * @return 输出 (B, L, D)
     */
    public Tensor forwardCausal(Tensor q, Tensor kv) {
        int seqLen = (int) q.size(1);
        return forward(q, kv, kv, buildCausalMask(seqLen, q));
    }

    /**
     * 构造下三角保留（严格未来位置为 -1e9）的因果掩码 (1, 1, L, L)。
     *
     * @param seqLen 序列长度
     * @param ref    参考张量（用于确定设备；掩码常量必须与 scores 同设备）
     */
    public Tensor buildCausalMask(int seqLen, Tensor ref) {
        if (seqLen <= 1) return null;
        // ★ 常量张量必须与 ref 同设备 ★
        // torch.ones 默认在 CPU 上，与 MPS/CUDA 的 scores 相加会报
        // "Expected all tensors to be on the same device"。
        Tensor ones = torch.ones(new long[]{seqLen, seqLen},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        if (ref != null && !ref.isNull()) {
            try {
                org.bytedeco.pytorch.Device dev = ref.device();
                if (dev != null && !dev.is_cpu()) {
                    ones = ones.to(dev, ScalarType.Float);
                }
            } catch (Throwable ignored) {
                // 拿不到设备信息就用默认（CPU）常量
            }
        } else if (!"cpu".equals(device)) {
            ones = ones.to(new Device(device), ScalarType.Float);
        }
        // triu(ones, 1)：严格上三角为 1（= 未来位置），对角线保留
        Tensor futureMask = torch.triu(ones, 1).unsqueeze(0).unsqueeze(0);
        // ★ 必须乘 -1e9（负值），加到 scores 上把未来位置压到 softmax 概率 ≈ 0 ★
        return futureMask.mul(new Scalar(-1e9));
    }
}
