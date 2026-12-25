package org.bytedeco.pytorch.recommend.benchmarks;

import java.lang.reflect.Field;
import java.util.Arrays;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

/** 统计 MLP.sequential 实际压入的层数 vs children() 返回的层数。 */
public final class ChildrenCountProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        // MLP(input=32, hidden=[128], output=128) → 应压入 Linear, ReLU, Linear 共 3 层
        MLP mlp = new MLP(32L, new long[]{128L}, 128L, "relu", 0.0f, false, false, true, "cpu");
        Field sf = MLP.class.getDeclaredField("sequential");
        sf.setAccessible(true);
        SequentialImpl seq = (SequentialImpl) sf.get(mlp);

        for (int round = 0; round < 5; round++) {
            System.out.println("===== round " + round + " =====");
            System.out.println("  children().size()      = " + seq.children().size());
            System.out.println("  named_children().size()= " + seq.named_children().size());

            System.out.println("  -- children() 逐个 --");
            for (int i = 0; i < seq.children().size(); i++) {
                Module c = seq.children().get(i);
                Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(c);
                System.out.println("    [" + i + "] raw=" + c.getClass().getSimpleName()
                        + " addr=" + c.address() + " id=" + c.moduleObjectId()
                        + " -> " + r.getClass().getSimpleName());
            }

            System.out.println("  -- named_children() 大小 --");
            System.out.println("    " + seq.named_children().size());

            // 前向验证：输入 [4,32] 应输出 [4,128]；少跑一层则输出 [4,128] 也可能碰巧对，
            // 换成 outputDim=1 就能暴露差异
            MLP mlp2 = new MLP(32L, new long[]{128L}, 1L, "relu", 0.0f, false, false, true, "cpu");
            Field sf2 = MLP.class.getDeclaredField("sequential");
            sf2.setAccessible(true);
            SequentialImpl seq2 = (SequentialImpl) sf2.get(mlp2);
            System.out.println("  MLP(output=1) sequential.children().size() = "
                    + seq2.children().size() + "  (应为 3)");
            org.bytedeco.pytorch.Tensor x =
                    org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
            System.out.println("  MLP(output=1).forward -> "
                    + Arrays.toString(mlp2.forward(x).shape()) + "  (应为 [4,1])");
        }
    }
}
