package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;

/** 验证 ModuleAsHelper 注册表 / ModuleListImpl.get 的分派行为。 */
public final class RegistryProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        org.bytedeco.pytorch.recommend.basic.layers.MLP mlp =
                new org.bytedeco.pytorch.recommend.basic.layers.MLP(
                        32L, new long[]{128L}, 128L, "relu", 0.0f, false, false, true, "cpu");

        System.out.println("MLP peer      : " + mlp.getClass().getName() + "@" + mlp.address());
        System.out.println("moduleObjectId: " + safeId(mlp));

        System.out.println("--- 注册表（remember 之后）---");
        System.out.println(ModuleAsHelper.debugRegistry());

        ModuleListImpl list = new ModuleListImpl();
        list.insert(0, mlp);

        System.out.println("--- insert 后注册表 ---");
        System.out.println(ModuleAsHelper.debugRegistry());

        Module got = list.get(0);
        System.out.println("list.get(0)   : " + got.getClass().getName() + "@" + got.address());
        System.out.println("  id=" + safeId(got) + " (MLP id=" + safeId(mlp) + ")");
        System.out.println("  同地址? " + (got.address() == mlp.address()));

        Module recovered = ModuleAsHelper.recover(got);
        System.out.println("recover(get0) : " + recovered.getClass().getName());

        Module recovered2 = ModuleAsHelper.recoverTyped(got);
        System.out.println("recoverTyped  : " + recovered2.getClass().getName());

        // 直接用 recover 后的结果做前向
        org.bytedeco.pytorch.Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
        try {
            org.bytedeco.pytorch.Tensor o = recovered.forward(x);
            System.out.println("recovered.forward(x) = " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("recovered.forward FAILED: " + t);
        }
        try {
            org.bytedeco.pytorch.Tensor o2 = got.forward(x);
            System.out.println("got.forward(x)        = " + Arrays.toString(o2.shape()));
        } catch (Throwable t) {
            System.out.println("got.forward FAILED: " + t);
        }
    }

    static long safeId(Module m) {
        try {
            return m.moduleObjectId();
        } catch (Throwable t) {
            System.out.println("  !! moduleObjectId 抛异常: " + t);
            return -1;
        }
    }
}
