package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/** PLE / AITM 前向稳定性探针：多次运行 + 强制 GC，观察是否非确定性。 */
public final class PleAitmStabilityProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 0; round < 8; round++) {
            System.out.println("########## round " + round + " ##########");
            try {
                testPle();
            } catch (Throwable t) {
                System.out.println("  PLE 失败: " + shortMsg(t));
            }
            System.gc();
            try {
                testAitm();
            } catch (Throwable t) {
                System.out.println("  AITM 失败: " + shortMsg(t));
            }
            System.gc();
        }
    }

    static void testPle() {
        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 100, 8));
        org.bytedeco.pytorch.recommend.models.multi_task.PLE ple =
                new org.bytedeco.pytorch.recommend.models.multi_task.PLE(
                        feats, List.of("classification", "classification"), 1, 1, 1,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        Tensor out = ple.forward(inputs(feats.size()));
        System.out.println("  PLE 输出 = " + Arrays.toString(out.shape()) + " (应为 [4,2])");
    }

    static void testAitm() {
        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 100, 8));
        org.bytedeco.pytorch.recommend.models.multi_task.AITM aitm =
                new org.bytedeco.pytorch.recommend.models.multi_task.AITM(
                        feats, 2,
                        Map.of("dims", List.of(32L, 16L), "dropout", 0.0f),
                        List.of(Map.of("dims", List.of(16L), "dropout", 0.0f),
                                Map.of("dims", List.of(16L), "dropout", 0.0f)),
                        "cpu");
        Tensor out = aitm.forward(inputs(feats.size()));
        System.out.println("  AITM 输出 = " + Arrays.toString(out.shape()));
    }

    static Map<String, Tensor> inputs(int n) {
        Map<String, Tensor> x = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            x.put("f" + i, org.bytedeco.pytorch.global.torch.randint(
                    10L, new long[]{4},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
        return x;
    }

    static String shortMsg(Throwable t) {
        String m = t.getMessage();
        if (m == null) return t.toString();
        int i = m.indexOf("\n");
        return i > 0 ? m.substring(0, i) : m;
    }
}
