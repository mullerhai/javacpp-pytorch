package org.bytedeco.pytorch.recommend.benchmarks;

import java.lang.reflect.Field;
import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

/**
 * 复现 PR #1824 描述的场景：
 * 把 DropoutImpl 压进 SequentialImpl，然后遍历 children()，
 * 确认遍历到的每一层都还活着（参数能正确读出、forward 维度正确）。
 */
public final class DropoutSequentialProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== 场景1: 直接 SequentialImpl 压 DropoutImpl ===");
        testSequentialWithDropout();

        System.out.println("\n=== 场景2: MLP(dropout>0) 内部 sequential ===");
        testMlpWithDropout();

        System.out.println("\n=== 场景3: MLP(dropout=0) 内部 sequential ===");
        testMlpNoDropout();
    }

    static void testSequentialWithDropout() {
        SequentialImpl seq = new SequentialImpl();
        seq.push_back("lin", new LinearImpl(32L, 128L));
        seq.push_back("drop", new DropoutImpl(0.5));
        seq.push_back("lin2", new LinearImpl(128L, 1L));

        System.out.println("  children().size() = " + seq.children().size()
                + " (应为 3)");
        for (int i = 0; i < seq.children().size(); i++) {
            Module c = seq.children().get(i);
            Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(c);
            System.out.println("    [" + i + "] " + r.getClass().getSimpleName()
                    + " addr=" + c.address() + " id=" + c.moduleObjectId());
        }
        Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
        try {
            Tensor o = seq.forward(x);
            System.out.println("  seq.forward -> " + Arrays.toString(o.shape())
                    + " (应为 [4,1])");
        } catch (Throwable t) {
            System.out.println("  seq.forward 失败: " + t);
        }
    }

    static void testMlpWithDropout() throws Exception {
        MLP mlp = new MLP(32L, new long[]{128L}, 1L, "relu", 0.5f, false, false, true, "cpu");
        dumpSeq(mlp, "MLP(dropout=0.5)");
        Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
        System.out.println("  forward -> " + Arrays.toString(mlp.forward(x).shape())
                + " (应为 [4,1])");
    }

    static void testMlpNoDropout() throws Exception {
        MLP mlp = new MLP(32L, new long[]{128L}, 1L, "relu", 0.0f, false, false, true, "cpu");
        dumpSeq(mlp, "MLP(dropout=0)");
        Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
        System.out.println("  forward -> " + Arrays.toString(mlp.forward(x).shape())
                + " (应为 [4,1])");
    }

    static void dumpSeq(MLP mlp, String tag) throws Exception {
        Field sf = MLP.class.getDeclaredField("sequential");
        sf.setAccessible(true);
        SequentialImpl seq = (SequentialImpl) sf.get(mlp);
        System.out.println("  [" + tag + "] children().size() = " + seq.children().size());
        for (int i = 0; i < seq.children().size(); i++) {
            Module c = seq.children().get(i);
            Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(c);
            System.out.println("    [" + i + "] " + r.getClass().getSimpleName()
                    + " addr=" + c.address() + " id=" + c.moduleObjectId());
        }
    }
}
