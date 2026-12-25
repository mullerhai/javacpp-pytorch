/*
 * 验证 0 维（标量）张量的构造方式：
 *   - torch.tensor(long[])           → shape [1]（不是 0 维！）
 *   - .reshape(new long[]{})        → shape [] ?
 *   - .squeeze(0)                   → shape [] ?
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

public class ScalarShapeProbe {
    public static void main(String[] args) {
        System.out.println("=== 0 维张量构造探针 ===");
        long[] one = new long[]{7L};

        Tensor a = torch.tensor(one);
        System.out.println("  torch.tensor(long[1])        dim=" + a.dim() + " shape=[" + a.size(0) + "]");

        try {
            Tensor b = a.reshape(new long[]{});
            System.out.println("  .reshape(new long[]{})      dim=" + b.dim()
                    + (b.dim() == 0 ? "  ✓ 0 维" : " shape=[" + b.size(0) + "]"));
        } catch (Throwable t) {
            System.out.println("  .reshape(new long[]{})      失败: " + t.getMessage());
        }
        try {
            Tensor c = a.squeeze(0);
            System.out.println("  .squeeze(0)                 dim=" + c.dim()
                    + (c.dim() == 0 ? "  ✓ 0 维" : " shape=[" + c.size(0) + "]"));
        } catch (Throwable t) {
            System.out.println("  .squeeze(0)                 失败: " + t.getMessage());
        }
        // 目标 buffer 的形状参照
        System.out.println("  说明：PyTorch 的 BatchNorm.num_batches_tracked 是 0 维标量");
    }
}
