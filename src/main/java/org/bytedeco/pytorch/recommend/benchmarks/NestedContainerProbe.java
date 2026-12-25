package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

/**
 * 验证「容器类」（Sequential / ModuleList 等）压进 Sequential 的行为。
 *
 * <p>上游 libtorch 的 AnyModule 明确不能存 nn::Sequential
 * （因为 SequentialImpl::forward 是模板，has_forward 静态断言不过）。
 * 这里要确认 JavaCPP 的处理是否安全、以及 children() 遍历能否恢复出类型。
 */
public final class NestedContainerProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== 1) Sequential 套 Sequential ===");
        try {
            SequentialImpl inner = new SequentialImpl();
            inner.push_back("lin", new LinearImpl(8L, 16L));
            inner.push_back("relu", new ReLUImpl());

            SequentialImpl outer = new SequentialImpl();
            outer.push_back("inner", inner);
            outer.push_back("lin2", new LinearImpl(16L, 4L));

            System.out.println("  outer.children().size() = " + outer.children().size());
            for (int i = 0; i < outer.children().size(); i++) {
                Module raw = outer.children().get(i);
                Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                System.out.println("    [" + i + "] " + typed.getClass().getSimpleName());
            }
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = outer.forward(x);
            System.out.println("  outer.forward -> " + Arrays.toString(o.shape()) + " (应为 [4,4])");
        } catch (Throwable t) {
            System.out.println("  失败: " + firstLine(t));
        }

        System.out.println("\n=== 2) ModuleList 压进 Sequential ===");
        try {
            ModuleListImpl ml = new ModuleListImpl();
            ml.push_back(new LinearImpl(8L, 16L));
            ml.push_back(new ReLUImpl());

            SequentialImpl outer = new SequentialImpl();
            outer.push_back("ml", ml);
            System.out.println("  outer.children().size() = " + outer.children().size());
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = outer.forward(x);
            System.out.println("  outer.forward -> " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("  失败: " + firstLine(t));
        }

        System.out.println("\n=== 3) Sequential 套 Sequential 后用 Java 遍历 forward ===");
        try {
            SequentialImpl inner = new SequentialImpl();
            inner.push_back("lin", new LinearImpl(8L, 16L));
            inner.push_back("relu", new ReLUImpl());

            SequentialImpl outer = new SequentialImpl();
            outer.push_back("inner", inner);
            outer.push_back("lin2", new LinearImpl(16L, 4L));

            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor out = x;
            org.bytedeco.pytorch.nn.modules.container.SharedModuleVector kids = outer.children();
            for (int i = 0; i < kids.size(); i++) {
                Module raw = kids.get(i);
                Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                System.out.println("    [" + i + "] " + typed.getClass().getSimpleName());
                out = typed.forward(out);
            }
            System.out.println("  Java 遍历 forward -> " + Arrays.toString(out.shape()) + " (应为 [4,4])");
        } catch (Throwable t) {
            System.out.println("  失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
