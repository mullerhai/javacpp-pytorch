/*
 * Ported from torch-rechub-scala: torchrec/basic/layers/AveragePooling.scala
 */
package org.bytedeco.pytorch.recommend.basic.layers;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

/**
 * Mean pooling over sequence embeddings.
 *
 * <p>Shape
 * <ul>
 *   <li>Input x: {@code (B, L, D)}</li>
 *   <li>mask: {@code (B, 1, L)}</li>
 *   <li>Output: {@code (B, D)}</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class AveragePooling extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    public AveragePooling() {
        super("AveragePooling");
    }

    /**
     * Mean pooling over the sequence dimension, with optional padding mask.
     *
     * <p>Shape
     * <ul>
     *   <li>Input x: {@code (B, L, D)}</li>
     *   <li>mask: {@code (B, 1, L)} — 1 = valid position, 0 = padding</li>
     *   <li>Output: {@code (B, D)}</li>
     * </ul>
     *
     * <p><b>修复说明（形状错误）</b>：早期版本写的是
     * {@code Tensor nonPaddingLength = mask.sum(1L);}。
     * 由于 mask 的形状是 {@code (B, 1, L)}，在 dim=1 上求和会把长度 1 的那一维
     * 消掉，得到 {@code (B, L)} —— 也就是<b>每个时间步一个计数</b>，
     * 而真正需要的是<b>每个样本一个有效长度</b>。</p>
     *
     * <p>后果：{@code sumPoolingMatrix} 形状为 {@code (B, D)}，
     * 而 {@code nonPaddingLength} 形状为 {@code (B, L)}，
     * 二者相除时按广播规则会尝试把 {@code (B, L)} 对齐到 {@code (B, D)}，
     * 当 {@code L != D} 时直接抛维度不匹配异常；
     * 即使 {@code L == D} 侥幸能算，结果也是<b>错的</b>
     * （除的是逐步计数而不是总长度）。</p>
     *
     * <p>正确做法：在 {@code dim=2}（时间维）上求和，得到 {@code (B, 1)}，
     * 再 keepdim 保持可广播性。</p>
     */
    public Tensor forward(Tensor x, Tensor mask) {
        if (mask == null || mask.isNull()) {
            return torch.mean(x, 1L);
        }
        // (B, 1, L) x (B, L, D) -> (B, 1, D) -> (B, D)
        Tensor sumPoolingMatrix = torch.bmm(mask, x).squeeze(1L);
        // ★ 在时间维 (dim=2) 上求和，得到 (B, 1) ★
        // 注意：不能再额外 unsqueeze，否则会变成 (B, 1, 1)，
        // 与 (B, D) 相除时广播规则会把它当成 3D 参与对齐，
        // 结果张量膨胀成 (B, B, D)，是错误的。
        Tensor nonPaddingLength = mask.sum(2L);
        return sumPoolingMatrix.div(nonPaddingLength.add(new Scalar(1e-16f)));
    }

    @Override
    public Tensor forward(Tensor x) {
        return forward(x, (Tensor) null);
    }
}
