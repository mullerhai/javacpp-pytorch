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
 * 三条前向路径对照实验，定位「参数个数转译不匹配」的真正落点。
 *
 * <p>路径 1：C++ SequentialImpl.forward（走 AnyModule::any_forward 的类型擦除分派）
 * <p>路径 2：Java 侧遍历 children 逐个 forward（完全绕开 C++ 类型擦除）
 *
 * <p>每条路径分别用「具体类型静态类型」和「基类 Module 静态类型」压栈，
 * 因为 AnyModule 在构造时按<b>静态类型</b>记录 forward 签名。
 */
public final class ForwardPathMatrixProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("################ dropout 家族逐个测试 ################");
        test("DropoutImpl", () -> new DropoutImpl(0.5));
        test("Dropout2dImpl", () -> new Dropout2dImpl(0.5));
        test("Dropout3dImpl", () -> new Dropout3dImpl(0.5));
        test("AlphaDropoutImpl", () -> new AlphaDropoutImpl(0.5));
        test("FeatureAlphaDropoutImpl", () -> new FeatureAlphaDropoutImpl(0.5));

        System.out.println("\n################ 对照：ReLU / Linear ################");
        test("ReLUImpl", () -> new ReLUImpl());
        test("LinearImpl", () -> new LinearImpl(8L, 4L));
    }

    interface Sup { Module get(); }
    interface SeqSup { SequentialImpl get(); }

    static void test(String name, Sup sup) {
        System.out.println("\n>>> " + name);

        // ---- 路径 1：具体类型压栈 + C++ forward ----
        run("P1 具体类型压栈 -> C++ Sequential.forward", () -> {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("act", sup.get());
            s.push_back("lin2", new LinearImpl(16L, 4L));
            return s;
        }, true);

        // ---- 路径 2：基类 Module 静态类型压栈 + C++ forward ----
        run("P2 基类Module压栈 -> C++ Sequential.forward", () -> {
            SequentialImpl s = new SequentialImpl();
            Module m = sup.get();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("act", m);
            s.push_back("lin2", new LinearImpl(16L, 4L));
            return s;
        }, true);

        // ---- 路径 3：具体类型压栈 + Java 遍历 forward ----
        run("P3 具体类型压栈 -> Java 遍历 forward", () -> {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("act", sup.get());
            s.push_back("lin2", new LinearImpl(16L, 4L));
            return s;
        }, false);

        // ---- 路径 4：基类 Module 压栈 + Java 遍历 forward ----
        run("P4 基类Module压栈 -> Java 遍历 forward", () -> {
            SequentialImpl s = new SequentialImpl();
            Module m = sup.get();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("act", m);
            s.push_back("lin2", new LinearImpl(16L, 4L));
            return s;
        }, false);
    }

    static void run(String label, SeqSup seqSup, boolean cppForward) {
        try {
            SequentialImpl s = seqSup.get();
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o;
            if (cppForward) {
                o = s.forward(x);
            } else {
                o = javaForward(s, x);
            }
            System.out.println("  " + label + " -> OK " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("  " + label + " -> 失败: " + firstLine(t));
        }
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
