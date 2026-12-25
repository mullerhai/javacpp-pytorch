package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

/**
 * 验证「native 地址复用 -> 注册表串型」这个根本风险。
 *
 * <p>做法：
 *   1. 在 PointerScope 里建一批容器，压入 BlockA；
 *   2. 关闭 scope（native 释放，peer 的 address 置 0）；
 *   3. 立刻建**同样结构但类型不同**的容器（BlockB）；
 *   4. 检查恢复出来的类型是否串了。
 *
 * <p>如果串了，就证明「地址做 key」不可靠，必须换掉 key 机制。</p>
 */
public final class AddressReuseTypeSwapProbe {

    /** 自定义 block A。 */
    public static class BlockA extends Module {
        public BlockA(long in, long out) {
            super();
            inner = new LinearImpl(in, out);
            register_module("inner", inner);
        }
        private final LinearImpl inner;
        @Override public Tensor forward(Tensor x) {
            return inner.forward(x);
        }
    }

    /** 自定义 block B（与 A 结构相同但类型不同）。 */
    public static class BlockB extends Module {
        public BlockB(long in, long out) {
            super();
            inner = new LinearImpl(in, out);
            register_module("inner", inner);
        }
        private final LinearImpl inner;
        @Override public Tensor forward(Tensor x) {
            return inner.forward(x);
        }
    }

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 1; round <= 6; round++) {
            System.out.println("########## round " + round + " ##########");
            try (PointerScope scope = new PointerScope()) {
                SequentialImpl s = new SequentialImpl();
                s.push_back("a", new BlockA(8L, 4L));
                s.push_back("r", new ReLUImpl());
                ModuleListImpl ml = new ModuleListImpl();
                ml.push_back(new BlockA(8L, 4L));
                Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
                s.forward(x);
            }
            SequentialImpl s2 = new SequentialImpl();
            s2.push_back("a", new BlockB(8L, 4L));
            s2.push_back("r", new ReLUImpl());
            ModuleListImpl ml2 = new ModuleListImpl();
            ml2.push_back(new BlockB(8L, 4L));

            org.bytedeco.pytorch.nn.modules.container.SharedModuleVector kids = s2.children();
            for (int i = 0; i < kids.size(); i++) {
                Module raw = kids.get(i);
                Module typed = ModuleAsHelper.recoverTyped(raw);
                String tn = typed == null ? "null" : typed.getClass().getSimpleName();
                boolean ok = "BlockB".equals(tn) || "ReLUImpl".equals(tn);
                System.out.println("  Sequential[" + i + "] 恢复=" + tn + (ok ? "  OK" : "  *** 串型！***"));
            }
            for (int i = 0; i < ml2.size(); i++) {
                Module raw = ml2.get(i);
                Module typed = ModuleAsHelper.recoverTyped(raw);
                String tn = typed == null ? "null" : typed.getClass().getSimpleName();
                boolean ok = "BlockB".equals(tn);
                System.out.println("  ModuleList[" + i + "] 恢复=" + tn + (ok ? "  OK" : "  *** 串型！***"));
            }
            System.gc();
        }
    }
}
