package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.multi_task.PLE;

/**
 * 定位 PLE.forward 里 towers.get(ti) / predictLayers.get(ti) 的类型恢复问题。
 *
 * <p>ModuleListImpl.get(i) 是 native 方法，返回的是裸 Module peer，
 * 不会自动 recoverTyped。这里检查裸 peer 的地址能否在注册表里命中。</p>
 */
public final class ModuleListGetProbe {

    static final int VOCAB = 100;
    static final int EMB = 8;
    static final int BATCH = 4;

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            feats.add(new SparseFeature("f" + i, VOCAB, EMB));
        }

        PLE ple = new PLE(feats, List.of("classification", "classification"),
                1, 1, 1, java.util.Collections.emptyMap(),
                java.util.Collections.emptyList(), "cpu");

        // 直接检查 PLE 内部的 ModuleList
        java.lang.reflect.Field[] fs = PLE.class.getDeclaredFields();
        for (java.lang.reflect.Field f : fs) {
            if (!f.getName().contains("tower") && !f.getName().contains("predict")) {
                continue;
            }
            f.setAccessible(true);
            Object v = f.get(ple);
            System.out.println("字段 " + f.getName() + " 类型=" + (v == null ? "null" : v.getClass().getSimpleName()));
            if (v instanceof org.bytedeco.pytorch.nn.modules.container.ModuleListImpl ml) {
                System.out.println("  size=" + ml.size());
                for (int i = 0; i < ml.size(); i++) {
                    Module raw = ml.get(i);
                    System.out.println("    [" + i + "] 裸 peer 类=" + raw.getClass().getSimpleName()
                            + " addr=" + raw.address());
                    Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
                    System.out.println("         recoverTyped -> "
                            + (typed == null ? "null" : typed.getClass().getSimpleName())
                            + " addr=" + (typed == null ? 0 : typed.address()));
                    if (typed == null || typed.getClass() == Module.class) {
                        System.out.println("         *** 未恢复出具体类型！这就是 bug ***");
                    }
                }
            }
        }

        System.out.println("\n--- PLE.forward ---");
        try {
            Map<String, Tensor> x = new LinkedHashMap<>();
            for (Feature f : feats) {
                x.put(f.name(), org.bytedeco.pytorch.global.torch.randint(VOCAB,
                        new long[]{BATCH},
                        new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
            }
            Tensor o = ple.forward(x);
            System.out.println("PLE.forward -> " + Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("PLE.forward 失败: " + firstLine(t));
        }
    }

    static String firstLine(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
