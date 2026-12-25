package org.bytedeco.pytorch.recommend.benchmarks;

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
 * 定位「Sequential 遍历 children 逐个 forward」崩溃的精确落点。
 *
 * <p>逐层、逐子模块地调用 forward，并分别打印：
 *   * children() 取出的裸 peer 类型；
 *   * recoverTyped 之后的类型；
 *   * 该层 forward 的成败。
 */
public final class ChildForwardTraceProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== 步骤 1: 只有 Linear，验证基线 ===");
        trace("Linear", new LinearImpl(8L, 4L));

        System.out.println("\n=== 步骤 2: Linear + ReLU ===");
        trace2("ReLU", new ReLUImpl());

        System.out.println("\n=== 步骤 3: 单独一个 Dropout ===");
        trace("Dropout", new DropoutImpl(0.5));
    }

    /** 单层：children() 取回后直接 forward。 */
    static void trace(String label, Module m) {
        SequentialImpl s = new SequentialImpl();
        s.push_back("m", m);
        dumpChildren(s, label);
    }

    /** 两层：Linear 后跟目标层。 */
    static void trace2(String label, Module m) {
        SequentialImpl s = new SequentialImpl();
        s.push_back("lin", new LinearImpl(8L, 4L));
        s.push_back("m", m);
        dumpChildren(s, label);
    }

    static void dumpChildren(SequentialImpl s, String label) {
        org.bytedeco.pytorch.nn.modules.container.SharedModuleVector kids = s.children();
        System.out.println("  [" + label + "] children().size() = " + kids.size());
        for (int i = 0; i < kids.size(); i++) {
            Module raw = kids.get(i);
            System.out.println("    [" + i + "] 裸 peer 类型 = " + raw.getClass().getSimpleName()
                    + "  addr=" + raw.address());
            Module typed = null;
            try {
                typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                System.out.println("         recoverTyped -> " + typed.getClass().getSimpleName());
            } catch (Throwable t) {
                System.out.println("         recoverTyped 失败: " + firstLine(t));
                continue;
            }
            try {
                Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
                Tensor o = typed.forward(x);
                System.out.println("         forward OK -> " + java.util.Arrays.toString(o.shape()));
            } catch (Throwable t) {
                System.out.println("         forward 失败: " + firstLine(t));
                Throwable c = t.getCause();
                while (c != null) {
                    System.out.println("           cause: " + firstLine(c));
                    c = c.getCause();
                }
            }
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
