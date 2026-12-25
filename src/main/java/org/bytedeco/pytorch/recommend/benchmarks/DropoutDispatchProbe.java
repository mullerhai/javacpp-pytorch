package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.AlphaDropoutImpl;
import org.bytedeco.pytorch.nn.modules.Dropout2dImpl;
import org.bytedeco.pytorch.nn.modules.Dropout3dImpl;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.FeatureAlphaDropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

/**
 * 关键对照实验：验证「AnyModule 按静态类型记录 forward 签名」这一根因。
 *
 * <p>每个 dropout 变体测三条路径：
 * <ol>
 *   <li>C1：<b>具体类型</b>静态类型压栈 + C++ Sequential.forward</li>
 *   <li>C2：<b>基类 Module</b>静态类型压栈 + C++ Sequential.forward</li>
 *   <li>C3：具体类型压栈 + Java 侧遍历 children 逐个 forward</li>
 * </ol>
 *
 * <p>若根因判断正确，C1/C3 应成功、C2 应失败。
 */
public final class DropoutDispatchProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("################ dropout 家族 ################");
        runDropout();
        System.out.println("\n################ 对照组 ################");
        runReLU();
        runLinear();
    }

    static void runDropout() {
        probe("DropoutImpl", new DropoutImpl(0.5), "act");
        probe("Dropout2dImpl", new Dropout2dImpl(0.5), "act");
        probe("Dropout3dImpl", new Dropout3dImpl(0.5), "act");
        probe("AlphaDropoutImpl", new AlphaDropoutImpl(0.5), "act");
        probe("FeatureAlphaDropoutImpl", new FeatureAlphaDropoutImpl(0.5), "act");
    }

    static void runReLU() {
        probe("ReLUImpl", new ReLUImpl(), "act");
    }

    static void runLinear() {
        probe("LinearImpl", new LinearImpl(8L, 4L), "act");
    }

    /** 用具体类型静态类型压栈（C1/C3），以及基类静态类型压栈（C2）。 */
    static void probe(String label, Module concrete, String name) {
        System.out.println("\n>>> " + label);

        // C1: 具体类型压栈 + C++ forward
        try {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            pushTyped(s, name, concrete);
            s.push_back("lin2", new LinearImpl(16L, 4L));
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = s.forward(x);
            System.out.println("  C1 具体类型压栈 + C++ forward -> OK " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("  C1 具体类型压栈 + C++ forward -> 失败: " + firstLine(t));
        }

        // C2: 基类 Module 静态类型压栈 + C++ forward
        try {
            SequentialImpl s = new SequentialImpl();
            Module asBase = concrete;
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back(name, asBase);
            s.push_back("lin2", new LinearImpl(16L, 4L));
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = s.forward(x);
            System.out.println("  C2 基类Module压栈 + C++ forward -> OK " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("  C2 基类Module压栈 + C++ forward -> 失败: " + firstLine(t));
        }

        // C3: 具体类型压栈 + Java 遍历 forward
        try {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            pushTyped(s, name, concrete);
            s.push_back("lin2", new LinearImpl(16L, 4L));
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = javaForward(s, x);
            System.out.println("  C3 具体类型压栈 + Java遍历 forward -> OK " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("  C3 具体类型压栈 + Java遍历 forward -> 失败: " + firstLine(t));
        }
    }

    /** 通过反射调用与运行时类型匹配的 push_back(String, <具体类型>) 重载。 */
    static void pushTyped(SequentialImpl s, String name, Module m) throws Exception {
        Class<?> cls = m.getClass();
        java.lang.reflect.Method mb =
                SequentialImpl.class.getMethod("push_back", String.class, cls);
        mb.invoke(s, name, m);
    }

    /** Java 侧遍历 children 逐个前向，绕开 C++ 的 AnyModule 类型擦除。 */
    static Tensor javaForward(SequentialImpl s, Tensor x) {
        org.bytedeco.pytorch.nn.modules.container.SharedModuleVector kids = s.children();
        for (int i = 0; i < kids.size(); i++) {
            Module raw = kids.get(i);
            Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
            x = typed.forward(x);
        }
        return x;
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
