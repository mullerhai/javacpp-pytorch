package org.bytedeco.pytorch.recommend.benchmarks;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

/**
 * 关键验证：children() 返回的临时 peer 在 vector 析构后，其 address() 是否被置 0，
 * 以及 REGISTRY 是否会因此把「同一个 C++ 对象」误判成失效。
 */
public final class PeerLifetimeProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        MLP mlp = new MLP(32L, new long[]{128L}, 128L, "relu", 0.0f, false, false, true, "cpu");
        Field sf = MLP.class.getDeclaredField("sequential");
        sf.setAccessible(true);
        SequentialImpl seq = (SequentialImpl) sf.get(mlp);

        System.out.println("=== children() 临时 peer 的生命周期 ===");
        long[] ids = new long[3];
        for (int i = 0; i < 3; i++) {
            Module c = seq.children().get(i);
            ids[i] = c.moduleObjectId();
            System.out.println("  第一次取 children()[" + i + "] id=" + ids[i]
                    + " addr=" + c.address() + " class=" + c.getClass().getSimpleName());
        }
        System.gc();
        Thread.sleep(50);
        System.out.println("  --- GC 后重新取 ---");
        for (int i = 0; i < 3; i++) {
            Module c = seq.children().get(i);
            System.out.println("  第二次取 children()[" + i + "] id=" + c.moduleObjectId()
                    + " addr=" + c.address()
                    + " 与第一次相同? " + (c.moduleObjectId() == ids[i]));
        }

        System.out.println("=== MLP.forward 连续调用 5 次，看输出是否稳定 ===");
        Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
        for (int i = 0; i < 5; i++) {
            System.out.println("  第" + i + "次: " + Arrays.toString(mlp.forward(x).shape()));
        }

        System.out.println("=== 关键：先取 children 存到数组，再前向（模拟 MLP.forward） ===");
        Module[] kids = seq.children().get();
        System.out.println("  kids.length=" + kids.length);
        for (int i = 0; i < kids.length; i++) {
            System.out.println("  kids[" + i + "] id=" + kids[i].moduleObjectId()
                    + " addr=" + kids[i].address()
                    + " class=" + kids[i].getClass().getSimpleName());
        }
        Module recovered = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(kids[0]);
        System.out.println("  recover(kids[0]) = " + recovered.getClass().getSimpleName());
        Tensor o = recovered.forward(x);
        System.out.println("  recovered.forward -> " + Arrays.toString(o.shape())
                + " (应为 [4,128])");
    }
}
