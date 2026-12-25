/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/BST.scala (BSTEncoderLayer)
 *
 * BST Encoder Layer - Transformer Encoder Layer with LeakyReLU activation.
 * Note: BST.forward currently bypasses the full transformer path (mirrors Scala).
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.recommend.basic.layers.RecLeakyReLU;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class BSTEncoderLayer extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int itemDim;
    private final int numHeads;
    private final int headDim;
    private final float dropout;
    private final LinearImpl attnLinear;
    private final LinearImpl attnOutProj;
    private final LinearImpl ffnLinear1;
    private final LinearImpl ffnLinear2;
    private final LayerNormImpl norm1;
    private final LayerNormImpl norm2;
    private final RecLeakyReLU leakyReLU;

    public BSTEncoderLayer(int itemDim, int numHeads, float dropout, String device) {
        super("BSTEncoderLayer");
        this.itemDim = itemDim;
        this.numHeads = numHeads;
        this.headDim = itemDim / numHeads;
        this.dropout = dropout;
        Device targetDevice = new Device(device);

        this.attnLinear = new LinearImpl(itemDim, 3L * itemDim);
        this.attnOutProj = new LinearImpl(itemDim, itemDim);
        this.ffnLinear1 = new LinearImpl(itemDim, itemDim * 4L);
        this.ffnLinear2 = new LinearImpl(itemDim * 4L, itemDim);

        LongVector n1 = new LongVector(1);
        n1.put(0, itemDim);
        this.norm1 = new LayerNormImpl(n1);
        LongVector n2 = new LongVector(1);
        n2.put(0, itemDim);
        this.norm2 = new LayerNormImpl(n2);

        this.leakyReLU = new RecLeakyReLU();

        register_module("attnLinear", attnLinear);
        register_module("attnOutProj", attnOutProj);
        register_module("ffnLinear1", ffnLinear1);
        register_module("ffnLinear2", ffnLinear2);
        register_module("norm1", norm1);
        register_module("norm2", norm2);
        register_module("leakyReLU", leakyReLU);

        for (Module m : new Module[]{attnLinear, attnOutProj, ffnLinear1, ffnLinear2, norm1, norm2}) {
            m.to(targetDevice, false);
        }
    
        ConstructorArgs.record(this, "itemDim", itemDim, "numHeads", numHeads, "dropout", dropout, "device", device);
}

    public Tensor forward(Tensor x, Tensor keyPaddingMask) {
        int bs = (int) x.size(0);
        int sl = (int) x.size(1);

        Tensor nx = norm1.forward(x);

        // ★ qkv 的拆分维度必须是「3（Q/K/V）在前，序列维在后」 ★
        //
        // qkv: (B, S, 3*itemDim) -> (B, S, 3, numHeads, headDim)
        // 目标：q/k/v 各为 (B, numHeads, S, headDim)
        //
        // 正确做法是 permute(2, 0, 3, 1, 4)：
        //   (B, S, 3, H, Dh) -> (3, B, H, S, Dh)
        // 然后 select(0, k) 取出第 k 组。
        //
        // 之前写的是 transpose(1, 2)：
        //   (B, S, 3, H, Dh) -> (B, 3, S, H, Dh)
        // 再 select(2, k) 取出的是 **(B, 3, H, Dh)** —— 序列维 S 被丢掉，
        // 「3」被当成了序列维。后续 matmul 的维度自然对不上，报
        //   "The size of tensor a (4) must match the size of tensor b (2)
        //    at non-singleton dimension 3"
        Tensor qkv = attnLinear.forward(nx)
                .view(bs, sl, 3, numHeads, headDim)
                .permute(2, 0, 3, 1, 4); // (3, B, H, S, Dh)
        Tensor q = qkv.select(0, 0);
        Tensor k = qkv.select(0, 1);
        Tensor v = qkv.select(0, 2);

        float scale = 1.0f / (float) Math.sqrt(headDim);
        Tensor attnScores = torch.matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));

        Tensor attnWeights;
        if (keyPaddingMask != null && keyPaddingMask.numel() > 0) {
            Tensor expandedMask = keyPaddingMask.unsqueeze(1).unsqueeze(2);
            // ★ mask 必须是 **Bool** ★
            // MPS 的 masked_fill 要求掩码是 bool：
            //   "expected mask dtype to be Bool but got Float"
            // 用例传入的是 float 的 0/1 掩码，这里转成 bool
            // （非零 = True = 屏蔽，与原语义一致）。
            if (expandedMask.scalar_type() != org.bytedeco.pytorch.global.torch.ScalarType.Bool) {
                expandedMask = expandedMask.toType(
                        org.bytedeco.pytorch.global.torch.ScalarType.Bool);
            }
            Tensor maskedScores = attnScores.masked_fill(expandedMask, new Scalar(Double.NEGATIVE_INFINITY));
            attnWeights = maskedScores.softmax(-1);
        } else {
            attnWeights = attnScores.softmax(-1);
        }

        Tensor droppedAttn = torch.dropout(attnWeights, dropout, is_training());
        Tensor attnOut = torch.matmul(droppedAttn, v);
        Tensor attnOutPermuted = attnOut.transpose(1, 2).contiguous().view(bs, sl, itemDim);
        Tensor attnProjected = attnOutProj.forward(attnOutPermuted);

        Tensor residual1 = x.add(attnProjected);

        Tensor nx2 = norm2.forward(residual1);
        Tensor ffnHidden = leakyReLU.forward(ffnLinear1.forward(nx2));
        Tensor droppedFfn = torch.dropout(ffnHidden, dropout, is_training());
        Tensor ffnOut = ffnLinear2.forward(droppedFfn);

        return residual1.add(ffnOut);
    }
}
