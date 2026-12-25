package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/**
 * MMOE / PLE / AITM 非确定性失败的根因探针。
 */
public final class MMOEProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        List<Feature> feats = sparseFeats(4);

        for (int round = 0; round < 4; round++) {
            System.out.println("========== round " + round + " ==========");

            org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                    new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                            feats, List.of("classification", "classification"), 2,
                            java.util.Collections.emptyMap(),
                            java.util.Collections.emptyList(), "cpu");

            Map<String, Tensor> x = new LinkedHashMap<>();
            for (int i = 0; i < feats.size(); i++) {
                x.put("f" + i, randint(4));
            }

            ModuleListImpl experts = field(mmoe, "experts");
            ModuleListImpl gates = field(mmoe, "gates");
            System.out.println("  experts.size=" + experts.size()
                    + " gates.size=" + gates.size());
            for (int k = 0; k < experts.size(); k++) {
                Module e = experts.get(k);
                Module g = gates.get(k);
                System.out.println("    experts[" + k + "]=" + e.getClass().getSimpleName()
                        + "@" + e.address() + "  gates[" + k + "]="
                        + g.getClass().getSimpleName() + "@" + g.address()
                        + (e.address() == g.address() ? "  <<< 地址相同!!!" : ""));
                try {
                    Tensor eo = forwardMap(e, x);
                    System.out.println("       expert[" + k + "] out="
                            + Arrays.toString(eo.shape()) + " (应为 [4,128])");
                } catch (Throwable t) {
                    System.out.println("       expert[" + k + "] FAILED: " + t.getMessage());
                }
                try {
                    Tensor go = forwardMap(g, x);
                    System.out.println("       gate[" + k + "] out="
                            + Arrays.toString(go.shape()) + " (应为 [4,2])");
                } catch (Throwable t) {
                    System.out.println("       gate[" + k + "] FAILED: " + t.getMessage());
                }
            }
        }
    }

    /** 直接读 Java 私有字段，绕开 children() 的 peer 恢复问题。 */
    static ModuleListImpl field(Object obj, String name) {
        try {
            java.lang.reflect.Field f = obj.getClass().getDeclaredField(name);
            f.setAccessible(true);
            return (ModuleListImpl) f.get(obj);
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(e);
        }
    }

    static Module getChild(Module parent, String name) {
        for (Module c : parent.children().get()) {
            try {
                if (name.equals(c.name_().get())) return c;
            } catch (Throwable ignored) { }
        }
        return null;
    }

    static Tensor forwardMap(Module m, Map<String, Tensor> x) {
        try {
            java.lang.reflect.Method fwd = m.getClass().getMethod("forward", Map.class);
            if (fwd.getDeclaringClass() == Module.class) {
                throw new IllegalStateException("no forward(Map) on " + m.getClass());
            }
            return (Tensor) fwd.invoke(m, x);
        } catch (java.lang.reflect.InvocationTargetException e) {
            Throwable c = e.getCause();
            throw (c instanceof RuntimeException) ? (RuntimeException) c : new RuntimeException(c);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    static Tensor randint(int n) {
        return org.bytedeco.pytorch.global.torch.randint(
                10L, new long[]{n},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long)));
    }

    static List<Feature> sparseFeats(int n) {
        List<Feature> list = new java.util.ArrayList<>();
        for (int i = 0; i < n; i++) {
            list.add(new SparseFeature("f" + i, VOCAB, EMB));
        }
        return list;
    }
}
