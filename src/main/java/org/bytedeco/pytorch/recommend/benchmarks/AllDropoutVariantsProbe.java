package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.AlphaDropoutImpl;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.Dropout2dImpl;
import org.bytedeco.pytorch.nn.modules.Dropout3dImpl;
import org.bytedeco.pytorch.nn.modules.FeatureAlphaDropoutImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

/**
 * 全面验证 5 个 dropout 变体：
 * 1) allocate 是否带 @SharedPtr（用反射读注解）
 * 2) 压进 Sequential 后 children 遍历是否稳定、forward 是否正确
 * 3) 原始 Java wrapper 被 GC 后（模拟所有权转移）是否仍可用
 */
public final class AllDropoutVariantsProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        System.out.println("=== 1) allocate 注解检查 ===");
        checkAnnotations(DropoutImpl.class, "DropoutImpl");
        checkAnnotations(Dropout2dImpl.class, "Dropout2dImpl");
        checkAnnotations(Dropout3dImpl.class, "Dropout3dImpl");
        checkAnnotations(AlphaDropoutImpl.class, "AlphaDropoutImpl");
        checkAnnotations(FeatureAlphaDropoutImpl.class, "FeatureAlphaDropoutImpl");

        System.out.println("\n=== 2) 每个变体压进 Sequential，遍历 children + forward ===");
        testVariant("Dropout", new DropoutImpl(0.5), new long[]{4, 8});
        testVariant("Dropout2d", new Dropout2dImpl(0.5), new long[]{4, 8});
        testVariant("Dropout3d", new Dropout3dImpl(0.5), new long[]{4, 8});
        testVariant("AlphaDropout", new AlphaDropoutImpl(0.5), new long[]{4, 8});
        testVariant("FeatureAlphaDropout", new FeatureAlphaDropoutImpl(0.5), new long[]{4, 8});

        System.out.println("\n=== 3) 所有权转移：丢弃原始 Java wrapper 后再前向 ===");
        testOwnershipTransfer();
    }

    static void checkAnnotations(Class<?> cls, String name) {
        System.out.print("  " + name + ": ");
        int shared = 0, makeShared = 0, total = 0;
        for (java.lang.reflect.Method m : cls.getDeclaredMethods()) {
            if (!m.getName().equals("allocate")) continue;
            total++;
            if (m.isAnnotationPresent(org.bytedeco.javacpp.annotation.SharedPtr.class)) shared++;
            org.bytedeco.javacpp.annotation.Name nm =
                    m.getAnnotation(org.bytedeco.javacpp.annotation.Name.class);
            if (nm != null) {
                for (String v : nm.value()) {
                    if (v.contains("make_shared")) { makeShared++; break; }
                }
            }
        }
        boolean ok = total > 0 && shared == total && makeShared == total;
        System.out.println((ok ? "[正常] " : "[异常] ")
                + "allocate 重载=" + total + " 带@SharedPtr=" + shared + " 带make_shared=" + makeShared);
    }

    static void testVariant(String name, Module dropout, long[] inShape) {
        System.out.println("  --- " + name + " ---");
        SequentialImpl seq = new SequentialImpl();
        seq.push_back("lin", new LinearImpl(inShape[1], 16L));
        seq.push_back("drop", dropout);
        seq.push_back("lin2", new LinearImpl(16L, 8L));

        int n = (int) seq.children().size();
        System.out.println("    children().size() = " + n + " (应为 3)");
        for (int i = 0; i < n; i++) {
            Module c = seq.children().get(i);
            Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(c);
            System.out.println("      [" + i + "] " + r.getClass().getSimpleName()
                    + " addr=" + c.address());
        }
        try {
            Tensor x = org.bytedeco.pytorch.global.torch.randn(inShape);
            Tensor o = seq.forward(x);
            System.out.println("    seq.forward -> " + Arrays.toString(o.shape())
                    + " (应为 [" + inShape[0] + ",8])");
        } catch (Throwable t) {
            System.out.println("    seq.forward 失败: " + firstLine(t));
        }
    }

    static void testOwnershipTransfer() {
        SequentialImpl seq = new SequentialImpl();
        seq.push_back("drop", new DropoutImpl(0.5));
        seq.push_back("lin", new LinearImpl(8L, 4L));
        System.gc();
        System.gc();
        try {
            Thread.sleep(100);
        } catch (InterruptedException ignored) { }
        System.gc();
        try {
            Tensor x = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 8});
            Tensor o = seq.forward(x);
            System.out.println("  GC 后 seq.forward -> " + Arrays.toString(o.shape())
                    + " (应为 [4,4])  所有权 OK");
        } catch (Throwable t) {
            System.out.println("  GC 后 seq.forward 失败（所有权丢失!）: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
