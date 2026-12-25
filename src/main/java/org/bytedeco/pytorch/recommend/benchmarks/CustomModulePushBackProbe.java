package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.functional.FunctionalDropout;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

/**
 * 定位基类兜底路径的回归：用户自定义 Module 子类压栈后，
 * C++ 侧 Sequential.forward 是否还正确。
 */
public final class CustomModulePushBackProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== 1) FunctionalDropout 压栈，C++ Sequential.forward ===");
        try {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("drop", new FunctionalDropout(0.5f));
            s.push_back("lin2", new LinearImpl(16L, 4L));
            System.out.println("  children().size()=" + s.children().size());
            for (int i = 0; i < s.children().size(); i++) {
                Module raw = s.children().get(i);
                Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                System.out.println("    [" + i + "] " + typed.getClass().getSimpleName());
            }
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = s.forward(x);
            System.out.println("  C++ forward -> " + Arrays.toString(o.shape()) + " (应为 [4,4])");
        } catch (Throwable t) {
            System.out.println("  失败: " + firstLine(t));
        }

        System.out.println("\n=== 2) 同样内容，Java 遍历 forward ===");
        try {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("drop", new FunctionalDropout(0.5f));
            s.push_back("lin2", new LinearImpl(16L, 4L));
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor out = x;
            org.bytedeco.pytorch.nn.modules.container.SharedModuleVector kids = s.children();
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
