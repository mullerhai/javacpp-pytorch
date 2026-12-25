/*
 * Ported from torch-rechub-scala: torchrec/models/matching/ComirecDR.scala
 * (DynamicRouter + ComirecDR)
 *
 * Comirec-DR: Dynamic Routing Multi-Interest Framework. Reference: RecSys 2020
 */
package org.bytedeco.pytorch.recommend.models.matching;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;

/** Dynamic Router for Multiple Interests. */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class DynamicRouter extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int embedDim;
    private final int numInterests;
    private final int numRoutings;
    /**
     * 路由的「胶囊」向量 —— 必须是<b>可学习参数</b>。
     *
     * <p>之前是在 {@link #forward} 里用 {@code torch.randn} 现场生成的，
     * 这有三个致命问题：</p>
     * <ol>
     *   <li><b>不确定性</b>：每次前向的胶囊都不一样，eager 基准与
     *       「导出 → 回填 → 前向」的回读结果必然对不上（实测偏差 1.5e-1 量级）。</li>
     *   <li><b>权重不落盘</b>：随机生成的张量既不是 parameter 也不是 buffer，
     *       导出 / 回填链路完全拿不到它。</li>
     *   <li><b>不满足原论文</b>：ComiRec 的动态路由用的是<b>可学习</b>的胶囊向量
     *       （Dynamic Routing 的 "capsule" 是网络参数）。</li>
     * </ol>
     */
    private final Tensor capsules;

    public DynamicRouter(int embedDim, int numInterests) {
        this(embedDim, numInterests, 3);
    }

    public DynamicRouter(int embedDim, int numInterests, int numRoutings) {
        super("DynamicRouter");
        this.embedDim = embedDim;
        this.numInterests = numInterests;
        this.numRoutings = numRoutings;

        // 胶囊参数：形状 (num_interests, embed_dim)，小随机初值。
        // 直接注册原始张量（不能对 `new Tensor()` 空张量 copy_，
        // autograd 要求 self 是合法 Tensor）。
        Tensor caps = torch.randn(numInterests, embedDim)
                .mul(new Scalar(0.1f))
                .to(ScalarType.Float);
        register_parameter("capsules", caps);
        this.capsules = caps;
    
        ConstructorArgs.record(this, "embedDim", embedDim, "numInterests", numInterests, "numRoutings", numRoutings);
}

    @Override
    public Tensor forward(Tensor x) {
        // x: (batch, seq_len, embed_dim)
        int batchSize = (int) x.size(0);

        // 胶囊是<b>参数</b>，不是每次现生成的随机数 —— 保证前向确定性，
        // 并且能被导出 / 回填链路正确地存取。
        Tensor caps = capsules.to(x.device(), ScalarType.Float);
        Tensor capB = caps.unsqueeze(0); // (1, num_interests, embed_dim)

        Tensor weightedItems = capB.repeat(batchSize, 1, 1);
        for (int r = 0; r < numRoutings; r++) {
            Tensor expandedCaps = weightedItems.unsqueeze(1); // (batch, 1, num_interests, embed_dim)
            Tensor expandedItems = x.unsqueeze(2); // (batch, seq_len, 1, embed_dim)
            Tensor similarities = expandedCaps.mul(expandedItems).sum(3); // (batch, seq_len, num_interests)

            Tensor weights = similarities.softmax(2);

            weightedItems = x.unsqueeze(2).mul(weights.unsqueeze(3)).sum(1); // (batch, num_interests, embed_dim)

            if (r < numRoutings - 1) {
                weightedItems = weightedItems.add(capB);
            }
        }
        return weightedItems;
    }
}
