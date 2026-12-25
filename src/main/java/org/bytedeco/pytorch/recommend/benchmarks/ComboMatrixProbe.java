package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

/**
 * 精确定位：哪种组合会让 Sequential.forward 崩。
 *
 * <p>已知事实：
 *   * 只有 Dropout（基类压栈） -> OK
 *   * Linear + Dropout + Linear（基类压栈 Dropout） -> 崩
 * </p>
 */
public final class ComboMatrixProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("组合1: Dropout(基类) 单独");
        combo("组合1", (s) -> {
            Module m = new DropoutImpl(0.5);
            s.push_back("drop", m);
        });

        System.out.println("\n组合2: Linear(具体) + Dropout(基类)");
        combo("组合2", (s) -> {
            s.push_back("lin", new LinearImpl(8L, 16L));
            Module m = new DropoutImpl(0.5);
            s.push_back("drop", m);
        });

        System.out.println("\n组合3: Linear(具体) + Dropout(基类) + Linear(具体)");
        combo("组合3", (s) -> {
            s.push_back("lin", new LinearImpl(8L, 16L));
            Module m = new DropoutImpl(0.5);
            s.push_back("drop", m);
            s.push_back("lin2", new LinearImpl(16L, 4L));
        });

        System.out.println("\n组合4: Linear(具体) + Dropout(具体) + Linear(具体)");
        combo("组合4", (s) -> {
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("drop", new DropoutImpl(0.5));
            s.push_back("lin2", new LinearImpl(16L, 4L));
        });

        System.out.println("\n组合5: Linear(基类) + Dropout(基类) + Linear(基类)");
        combo("组合5", (s) -> {
            Module a = new LinearImpl(8L, 16L);
            Module b = new DropoutImpl(0.5);
            Module c = new LinearImpl(16L, 4L);
            s.push_back("lin", a);
            s.push_back("drop", b);
            s.push_back("lin2", c);
        });

        System.out.println("\n组合6: ReLU(具体) + Dropout(具体)");
        combo("组合6", (s) -> {
            s.push_back("relu", new ReLUImpl());
            s.push_back("drop", new DropoutImpl(0.5));
        });
    }

    interface Setup { void run(SequentialImpl s); }

    static void combo(String label, Setup setup) {
        try {
            SequentialImpl s = new SequentialImpl();
            setup.run(s);
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = s.forward(x);
            System.out.println("  " + label + " -> OK " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("  " + label + " -> 失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
