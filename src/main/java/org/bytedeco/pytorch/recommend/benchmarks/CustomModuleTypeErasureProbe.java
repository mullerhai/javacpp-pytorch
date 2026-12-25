package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.CosineSimilarityImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleDictImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.container.SharedModuleVector;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem;

/**
 * 用户最关心的场景验证：
 *   Sequential / ModuleList / ModuleDict 三种容器
 *   压入「用户自定义 Module」（类型会被擦除成基类）
 *   之后遍历 / get 必须能拿回**具体 Java 类型**，且 forward 行为正确。
 *
 * <p>这是「类型擦除」风险点的正面验证。</p>
 */
public final class CustomModuleTypeErasureProbe {

    /** 用户自定义的 block：覆写 forward，模拟 MLP / CGC 这类容器。 */
    public static class MyBlock extends Module {
        private final Module inner;

        public MyBlock(long in, long out) {
            super();
            inner = new LinearImpl(in, out);
            register_module("inner", inner);
        }

        @Override
        public Tensor forward(Tensor x) {
            return inner.forward(x).relu();
        }
    }

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== 1) Sequential 压自定义 Module，遍历 children ===");
        {
            SequentialImpl s = new SequentialImpl();
            s.push_back("blk", new MyBlock(8L, 4L));
            s.push_back("act", new ReLUImpl());
            SharedModuleVector kids = s.children();
            System.out.println("  children().size()=" + kids.size());
            for (int i = 0; i < kids.size(); i++) {
                Module raw = kids.get(i);
                Module typed = ModuleAsHelper.recoverTyped(raw);
                System.out.println("    [" + i + "] 裸=" + raw.getClass().getSimpleName()
                        + " -> 恢复=" + (typed == null ? "null" : typed.getClass().getSimpleName()));
                if (typed == null || typed.getClass() == Module.class) {
                    System.out.println("        *** 类型丢失！***");
                }
            }
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = s.forward(x);
            System.out.println("  C++ Sequential.forward -> " + Arrays.toString(o.shape()) + " (应为 [4,4])");
        }

        System.out.println("\n=== 2) ModuleList 压自定义 Module，get(i) ===");
        {
            ModuleListImpl ml = new ModuleListImpl();
            ml.push_back(new MyBlock(8L, 4L));
            ml.push_back(new ReLUImpl());
            System.out.println("  size=" + ml.size());
            for (int i = 0; i < ml.size(); i++) {
                Module raw = ml.get(i);
                Module typed = ModuleAsHelper.recoverTyped(raw);
                System.out.println("    [" + i + "] 裸=" + raw.getClass().getSimpleName()
                        + " -> 恢复=" + (typed == null ? "null" : typed.getClass().getSimpleName()));
                if (typed == null || typed.getClass() == Module.class) {
                    System.out.println("        *** 类型丢失！***");
                }
            }
        }

        System.out.println("\n=== 3) ModuleDict 压自定义 Module，get(key) ===");
        {
            ModuleDictImpl md = new ModuleDictImpl();
            md.insert("blk", new MyBlock(8L, 4L));
            md.insert("act", new ReLUImpl());
            System.out.println("  size=" + md.size());
            for (String k : new String[]{"blk", "act"}) {
                Module raw = md.get(k);
                Module typed = ModuleAsHelper.recoverTyped(raw);
                System.out.println("    [" + k + "] 裸=" + raw.getClass().getSimpleName()
                        + " -> 恢复=" + (typed == null ? "null" : typed.getClass().getSimpleName()));
                if (typed == null || typed.getClass() == Module.class) {
                    System.out.println("        *** 类型丢失！***");
                }
            }
        }

        System.out.println("\n=== 4) 自定义 Module 的 forward 是否真被调用（不是基类 shim）===");
        {
            SequentialImpl s = new SequentialImpl();
            s.push_back("blk", new MyBlock(8L, 4L));
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            SharedModuleVector kids = s.children();
            Module typed = ModuleAsHelper.recoverTyped(kids.get(0));
            System.out.println("  恢复类型 = " + typed.getClass().getSimpleName());
            Tensor o = typed.forward(x);
            System.out.println("  forward -> " + Arrays.toString(o.shape()) + " (应为 [4,4])");
            System.out.println("  是否走了 MyBlock.forward = "
                    + (typed.getClass() == MyBlock.class));
        }

        System.out.println("\n=== 5) 迭代器遍历 for-each（走 Iterator.get()）===");
        {
            SequentialImpl s = new SequentialImpl();
            s.push_back("blk", new MyBlock(8L, 4L));
            s.push_back("act", new ReLUImpl());
            SharedModuleVector kids = s.children();
            int idx = 0;
            // 注意：JavaCPP 的 SharedModuleVector 不是 java.lang.Iterable，
            // 必须用 size() / get(i) 逐个取。
            for (int i = 0; i < kids.size(); i++) {
                Module m = kids.get(i);
                System.out.println("    迭代器[" + idx + "] 类型 = " + m.getClass().getSimpleName()
                        + (m.getClass() == Module.class ? "  *** 类型丢失！***" : "  OK"));
                idx++;
            }
        }

        System.out.println("\n=== 6) named_children() 字典遍历 ===");
        {
            SequentialImpl s = new SequentialImpl();
            s.push_back("blk", new MyBlock(8L, 4L));
            s.push_back("act", new ReLUImpl());
            StringSharedModuleDict named = s.named_children();
            for (long i = 0; i < named.size(); i++) {
                StringSharedModuleDictItem it = named.get(i);
                String key = it.key().getString();
                Module m = named.get(key);
                System.out.println("    [" + key + "] 类型 = " + m.getClass().getSimpleName()
                        + (m.getClass() == Module.class ? "  *** 类型丢失！***" : "  OK"));
            }
        }

        System.out.println("\n=== 7) 不同签名的 layer forward 分派 ===");
        {
            // 单参数 -> Tensor
            SequentialImpl s1 = new SequentialImpl();
            s1.push_back("lin", new LinearImpl(8L, 4L));
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            System.out.println("  Linear(单参) -> " + Arrays.toString(s1.forward(x).shape()));

            // 两参数 -> Tensor (CosineSimilarity)
            SequentialImpl s2 = new SequentialImpl();
            s2.push_back("cos", new CosineSimilarityImpl());
            Tensor a = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor b = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            System.out.println("  CosineSimilarity(双参) -> "
                    + Arrays.toString(s2.forward(a, b).shape()));
        }
    }
}
