package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;

/**
 * 对比 SequentialImpl.push_back 的不同重载，找出「参数个数/类型转译不匹配」的那个。
 *
 * <p>关键：AnyModule 构造时会用 forward_method&lt;ModuleType&gt;() 记录模块
 * forward 的精确签名。若 push_back 走的是 shared_ptr&lt;Module&gt;（基类）重载，
 * 记录的就是基类 forward_tensor 的签名，Sequential 内部调用就会走基类实现，
 * 输入输出全乱。</p>
 */
public final class PushBackOverloadProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== A) push_back(String, LinearImpl) —— 静态类型是具体类 ===");
        run("A", () -> {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            s.push_back("relu", new ReLUImpl());
            s.push_back("lin2", new LinearImpl(16L, 4L));
            return s;
        });

        System.out.println("=== B) push_back(String, Module) —— 静态类型是基类 ===");
        run("B", () -> {
            SequentialImpl s = new SequentialImpl();
            Module m1 = new LinearImpl(8L, 16L);
            Module m2 = new ReLUImpl();
            Module m3 = new LinearImpl(16L, 4L);
            s.push_back("lin", m1);
            s.push_back("relu", m2);
            s.push_back("lin2", m3);
            return s;
        });

        System.out.println("=== C) push_back(Module) —— 无名，基类静态类型 ===");
        run("C", () -> {
            SequentialImpl s = new SequentialImpl();
            Module m1 = new LinearImpl(8L, 16L);
            Module m2 = new ReLUImpl();
            Module m3 = new LinearImpl(16L, 4L);
            s.push_back(m1);
            s.push_back(m2);
            s.push_back(m3);
            return s;
        });

        System.out.println("=== D) 无 Dropout，基类静态类型（对照组）===");
        run("D", () -> {
            SequentialImpl s = new SequentialImpl();
            Module m1 = new LinearImpl(8L, 16L);
            Module m2 = new ReLUImpl();
            Module m3 = new LinearImpl(16L, 4L);
            s.push_back("lin", m1);
            s.push_back("relu", m2);
            s.push_back("lin2", m3);
            return s;
        });

        System.out.println("=== E) 混合：具体类型 + 基类 ===");
        run("E", () -> {
            SequentialImpl s = new SequentialImpl();
            s.push_back("lin", new LinearImpl(8L, 16L));
            Module drop = new DropoutImpl(0.5);
            s.push_back("drop", drop);
            s.push_back("lin2", new LinearImpl(16L, 4L));
            return s;
        });
    }

    interface Builder { SequentialImpl build(); }

    static void run(String tag, Builder b) {
        try {
            SequentialImpl s = b.build();
            System.out.println("  children().size() = " + s.children().size());
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = s.forward(x);
            System.out.println("  forward -> " + Arrays.toString(o.shape()) + " (应为 [4,4])");
        } catch (Throwable t) {
            System.out.println("  forward 失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
