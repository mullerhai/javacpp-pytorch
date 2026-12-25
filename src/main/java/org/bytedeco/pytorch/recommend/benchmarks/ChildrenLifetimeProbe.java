package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.container.SharedModuleVector;

/**
 * 验证假设：children() 返回 @ByVal 临时 vector，
 * 在循环里反复调用 children() 会导致 get(i) 拿到 use-after-free 的 peer。
 */
public final class ChildrenLifetimeProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        SequentialImpl s = new SequentialImpl();
        s.push_back("lin", new LinearImpl(8L, 16L));
        s.push_back("act", new ReLUImpl());
        s.push_back("drop", new DropoutImpl(0.5));
        s.push_back("lin2", new LinearImpl(16L, 4L));

        System.out.println("=== 写法 A（错误）：循环里反复调用 children() ===");
        try {
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor out = x;
            for (int i = 0; i < s.children().size(); i++) {
                Module raw = s.children().get(i);
                Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                System.out.println("  [" + i + "] " + typed.getClass().getSimpleName()
                        + " addr=" + raw.address());
                out = typed.forward(out);
            }
            System.out.println("  A 结果 -> " + Arrays.toString(out.shape()));
        } catch (Throwable t) {
            System.out.println("  A 失败: " + firstLine(t));
        }

        System.out.println("\n=== 写法 B（正确）：先取出 vector，再遍历 ===");
        try {
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor out = x;
            SharedModuleVector kids = s.children();
            for (int i = 0; i < kids.size(); i++) {
                Module raw = kids.get(i);
                Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                System.out.println("  [" + i + "] " + typed.getClass().getSimpleName()
                        + " addr=" + raw.address());
                out = typed.forward(out);
            }
            System.out.println("  B 结果 -> " + Arrays.toString(out.shape()));
        } catch (Throwable t) {
            System.out.println("  B 失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
