package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

/**
 * 隔离实验：只跑「基类静态类型压栈」，看它到底怎么崩。
 *
 * <p>前面 C2 之后进程就死了，需要看清是抛异常还是 SIGSEGV。</p>
 */
public final class BaseTypePushBackProbe {

    public static void main(String[] args) {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("步骤1: 构造 Sequential（基类静态类型压栈）");
        SequentialImpl s = new SequentialImpl();
        Module m = new DropoutImpl(0.5);
        System.out.println("步骤2: push_back 前");
        s.push_back("drop", m);
        System.out.println("步骤3: push_back 后，children().size()=" + s.children().size());
        System.out.println("步骤4: 取 child");
        Module raw = s.children().get(0);
        System.out.println("  raw=" + raw.getClass().getSimpleName() + " addr=" + raw.address());
        Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
        System.out.println("  typed=" + typed.getClass().getSimpleName());
        System.out.println("步骤5: 单独 forward 这个 dropout");
        Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
        Tensor o = typed.forward(x);
        System.out.println("  forward OK -> " + Arrays.toString(o.shape()));

        System.out.println("步骤6: C++ 侧 Sequential.forward");
        try {
            Tensor o2 = s.forward(x);
            System.out.println("  Sequential.forward OK -> " + Arrays.toString(o2.shape()));
        } catch (Throwable t) {
            System.out.println("  Sequential.forward 失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
