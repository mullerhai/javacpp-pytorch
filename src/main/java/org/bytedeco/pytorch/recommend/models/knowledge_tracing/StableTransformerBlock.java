/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/StableKT.scala
 * (StableTransformerBlock)
 *
 * StableTransformerBlock with ALiBi bias and penumbral attention.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.T_TensorTensor_T;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LayerNormOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.DevConst;
import org.bytedeco.pytorch.recommend.TensorHelpers;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class StableTransformerBlock extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int embedDim;
    private final int numHeads;
    private final int headDim;
    private final int halfHeads;
    private final float r;
    private final float gamma;
    private final LinearImpl qLinear;
    private final LinearImpl kLinear;
    private final LinearImpl vLinear;
    private final LinearImpl outLinear;
    private final LayerNormImpl ln1;
    private final LayerNormImpl ln2;
    private final LinearImpl ff1;
    private final LinearImpl ff2;
    private final DropoutImpl dropoutLayer;
    private final Tensor slopes;

    public StableTransformerBlock(int embedDim, int numHeads) {
        this(embedDim, numHeads, 1.0f, 1.0f, 0.1f, DeviceSupport.backend());
    }

    public StableTransformerBlock(
            int embedDim,
            int numHeads,
            float r,
            float gamma,
            float dropout,
            String device) {
        super("StableTransformerBlock");
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by numHeads");
        }
        this.embedDim = embedDim;
        this.numHeads = numHeads;
        this.headDim = embedDim / numHeads;
        this.halfHeads = numHeads / 2;
        this.r = r;
        this.gamma = gamma;

        this.qLinear = new LinearImpl(embedDim, embedDim);
        this.kLinear = new LinearImpl(embedDim, embedDim);
        this.vLinear = new LinearImpl(embedDim, embedDim);
        register_module("q_linear", qLinear);
        register_module("k_linear", kLinear);
        register_module("v_linear", vLinear);

        this.outLinear = new LinearImpl(embedDim, embedDim);
        register_module("out_linear", outLinear);

        this.ln1 = new LayerNormImpl(new LayerNormOptions(layerNormShape(embedDim)));
        this.ln2 = new LayerNormImpl(new LayerNormOptions(layerNormShape(embedDim)));
        register_module("ln1", ln1);
        register_module("ln2", ln2);

        this.ff1 = new LinearImpl(embedDim, embedDim * 4L);
        this.ff2 = new LinearImpl(embedDim * 4L, embedDim);
        register_module("ff1", ff1);
        register_module("ff2", ff2);

        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        // ALiBi slopes
        Tensor s = torch.zeros(
                new long[]{numHeads},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        for (int h = 0; h < numHeads; h++) {
            float slope = (float) Math.pow(2, -8.0 * (h + 1) / numHeads);
            s.select(0, h).fill_(new Scalar(-slope));
        }
        // ★ 必须先搬到目标设备，再注册为 parameter ★
        //
        // 原因有二：
        //   1. register_parameter 注册的是「当前这个张量句柄」，
        //      如果注册时它还在 CPU，那么底层 C++ Module 的 _parameters
        //      里存的就是 CPU 张量，后续 to(device) 也不会更新它
        //      （JavaCPP 的 Tensor.to 是 out-of-place，返回新实例）；
        //   2. 更要命的是，验证器会用「第一个 parameter 的设备」当作
        //      整个模型的参考设备，slopes 在 CPU 会让验证器误判
        //      模型在 CPU 上，于是 Linear 权重(MPS) 与输入(CPU) 混合，
        //      最终报 "Tensor for argument #1 'mat1' is on CPU,
        //      but expected it to be on GPU"。
        if (!"cpu".equals(device)) {
            try {
                s = s.to(new Device(device), ScalarType.Float);
            } catch (Throwable ignored) {
                // 搬不动就保持原样
            }
        }
        this.slopes = s;
        register_parameter("slopes", slopes);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            qLinear.to(dev, false);
            kLinear.to(dev, false);
            vLinear.to(dev, false);
            outLinear.to(dev, false);
            ff1.to(dev, false);
            ff2.to(dev, false);
            // ★ LayerNorm 也必须搬到目标设备 ★
            //
            // 之前只搬了 6 个 Linear，漏掉了 ln1 / ln2。
            // 而 layer_norm_mps 会把 weight / bias 直接交给 Metal kernel，
            // 参数还在 CPU 上就会报：
            //   "Passed CPU tensor to MPS op"
            //   （mtl_setBuffer at ATen/native/mps/OperationUtils.h:483）
            ln1.to(dev, false);
            ln2.to(dev, false);
        }
    
        ConstructorArgs.record(this, "embedDim", embedDim, "numHeads", numHeads, "r", r, "gamma", gamma, "dropout", dropout, "device", device);
}

    private static LongVector layerNormShape(int d) {
        LongVector v = new LongVector(1);
        v.put(0, d);
        return v;
    }

    public T_TensorTensor_T forwardPair(Tensor x, Tensor y) {
        return forwardPair(x, y, false);
    }

    public T_TensorTensor_T forwardPair(Tensor x, Tensor y, boolean useReg) {
        int batchSize = (int) x.size(0);
        int seqLen = (int) x.size(1);

        Tensor q = qLinear.forward(x).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);
        Tensor k = kLinear.forward(y).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);
        Tensor v = vLinear.forward(y).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);

        float scaleVal = (float) Math.sqrt(headDim);
        Scalar scale = new Scalar(scaleVal);
        Tensor stdScores = torch.matmul(
                q.narrow(1, 0, halfHeads),
                k.narrow(1, 0, halfHeads).transpose(2, 3)).div(scale);

        Tensor penumbralScores = penumbralAttention(
                q.narrow(1, halfHeads, halfHeads),
                k.narrow(1, halfHeads, halfHeads),
                r, gamma);

        Tensor scores = torch.cat(new TensorVector(stdScores, penumbralScores), 1);

        Tensor alibiBias = computeAliBi(seqLen, numHeads, scores);
        // ★ 设备对齐 ★
        // computeAliBi 用 tracer_safe_constant_f32 造张量 —— 它**一定在 CPU**
        // （这是 trace-safe 路径的要求，不能改成 MPS）。
        // 直接 add 到 MPS 的 scores 上会报
        //   "Expected all tensors to be on the same device, but found at least two devices, mps:0 and cpu!"
        alibiBias = DevConst.align(scores, alibiBias);
        Tensor biasedScores = scores.add(alibiBias);

        Tensor finalOut;
        if (seqLen > 1) {
            // ★ causalMask 必须与 biasedScores 同设备 ★
            // torch.ones 默认在 CPU 上分配，
            // 与 MPS 上的 biasedScores 相加会报
            // "Expected all tensors to be on the same device"。
            Tensor causalMask = torch.triu(
                    torch.ones(new long[]{seqLen, seqLen},
                            new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)))
                            .to(biasedScores.device(), ScalarType.Float),
                    1)
                    .mul(new Scalar(-1e9))
                    .unsqueeze(0).unsqueeze(0);
            // 同上：causalMask 是在默认设备（CPU）上造出来的，必须对齐。
            causalMask = DevConst.align(biasedScores, causalMask);
            Tensor maskedScores = biasedScores.add(causalMask);
            Tensor attnWeights = maskedScores.softmax(-1);
            Tensor attended = torch.matmul(dropoutLayer.forward(attnWeights), v);

            Tensor reshaped = attended.transpose(1, 2).contiguous().view(batchSize, seqLen, embedDim);
            Tensor outProj = outLinear.forward(reshaped);

            Tensor withRes = x.add(outProj);
            Tensor normed1 = ln1.forward(withRes);

            Tensor ffOut = torch.relu(ff1.forward(normed1));
            Tensor ffDropped = dropoutLayer.forward(ffOut);
            Tensor ffResult = ff2.forward(ffDropped);

            finalOut = ln2.forward(normed1.add(ffResult));
        } else {
            Tensor attnWeights = biasedScores.softmax(-1);
            Tensor attended = torch.matmul(dropoutLayer.forward(attnWeights), v);

            Tensor reshaped = attended.transpose(1, 2).contiguous().view(batchSize, seqLen, embedDim);
            Tensor outProj = outLinear.forward(reshaped);

            Tensor withRes = x.add(outProj);
            Tensor normed1 = ln1.forward(withRes);

            Tensor ffOut = torch.relu(ff1.forward(normed1));
            Tensor ffDropped = dropoutLayer.forward(ffOut);
            Tensor ffResult = ff2.forward(ffDropped);

            finalOut = ln2.forward(normed1.add(ffResult));
        }
        return new T_TensorTensor_T(finalOut, y);
    }

    private Tensor computeAliBi(int seqLen, int numHeads, Tensor ref) {
        int total = 1 * numHeads * seqLen * seqLen;
        float[] flat = new float[total];
        for (int h = 0; h < numHeads; h++) {
            float slope = slopes.select(0, h).item().toFloat();
            for (int i = 0; i < seqLen; i++) {
                for (int j = 0; j < seqLen; j++) {
                    int distance = j - i;
                    float bias = slope * distance;
                    int idx = ((0 * numHeads + h) * seqLen + i) * seqLen + j;
                    flat[idx] = bias;
                }
            }
        }
        Tensor t = TensorHelpers.tensor(flat, new long[]{1L, numHeads, seqLen, seqLen});
        // ★ ALiBi 偏置必须与 scores 同设备 ★
        // TensorHelpers.tensor 走 from_blob，在 CPU 上创建；
        // 与 MPS 上的 scores 相加会报 "Expected all tensors to be on the same device"。
        return DevConst.align(ref, t);
    }

    private Tensor penumbralAttention(Tensor q, Tensor k, float r, float gamma) {
        int headDimLocal = (int) q.size(3);

        Tensor qExpand = q.unsqueeze(3);
        Tensor kExpand = k.unsqueeze(2);
        Tensor diff = qExpand.sub(kExpand);
        // 用基础算子手写「沿最后一维的 L2 范数」。
        //
        // 不能用 torch.norm：libtorch 的 ONNX 导出器把它翻成 ReduceL2 时
        // 会丢掉 reduce 的轴信息（生成的节点没有 axes 属性），
        // 于是导出的图里 pairwiseDist 仍保持 5 维，
        // 与 4 维的 stdScores 拼接时报
        // "All inputs to Concat must have same rank"。
        Tensor pairwiseDist = diff.mul(diff).sum(new long[]{-1L}).sqrt();

        Tensor penumbralScores = torch.exp(pairwiseDist.mul(new Scalar((double) (-gamma))));

        float scaleVal = (float) Math.sqrt(headDimLocal);
        return penumbralScores.div(new Scalar((double) scaleVal));
    }
}
