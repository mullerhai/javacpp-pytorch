package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/** 直接跑 MMOE.forward，观察失败点。 */
public final class MMOEForwardProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 0; round < 5; round++) {
            System.out.println("===== round " + round + " =====");
            try {
                run();
            } catch (Throwable t) {
                System.out.println("  失败: " + t);
                StackTraceElement[] st = t.getStackTrace();
                for (int i = 0; i < Math.min(8, st.length); i++) {
                    System.out.println("    at " + st[i]);
                }
            }
        }
    }

    static void run() {
        List<Feature> feats = new java.util.ArrayList<>();
        for (int i = 0; i < 4; i++) {
            feats.add(new SparseFeature("f" + i, 100, 8));
        }
        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(),
                        java.util.Collections.emptyList(), "cpu");

        Map<String, Tensor> x = new LinkedHashMap<>();
        for (int i = 0; i < feats.size(); i++) {
            x.put("f" + i, org.bytedeco.pytorch.global.torch.randint(
                    10L, new long[]{4},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
        Tensor out = mmoe.forward(x);
        System.out.println("  输出 shape = " + Arrays.toString(out.shape())
                + " (应为 [4,2])");
    }
}
