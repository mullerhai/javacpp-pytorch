package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/**
 * 验证「PointerScope 释放后 native 地址复用 → REGISTRY 陈旧条目污染」假设。
 *
 * <p>流程：先建 MMOE（往 REGISTRY 里塞一堆 MLP/Linear/ReLU 条目），
 * 在 PointerScope 里关闭它（native 对象被释放），然后建 PLE，
 * 看 PLE 是否因为拿到旧 peer 而崩溃。</p>
 */
public final class PollutionProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        for (int round = 0; round < 6; round++) {
            System.out.println("########## round " + round + " ##########");
            try {
                // ---- 步骤1: 建 MMOE 并在 PointerScope 中释放 ----
                try (PointerScope scope = new PointerScope()) {
                    buildMmoe().forward(inputs(4));
                    System.out.println("  MMOE 在 scope 内前向 OK");
                }
                System.out.println("  scope 已关闭（native 对象应已释放）");
            } catch (Throwable t) {
                System.out.println("  MMOE 失败: " + shortMsg(t));
            }

            System.out.println("  --- 释放后 REGISTRY 残留条目 ---");
            System.out.println(ModuleAsHelper.debugRegistry());

            // ---- 步骤2: 紧接着建 PLE ----
            try {
                org.bytedeco.pytorch.recommend.models.multi_task.PLE ple = buildPle();
                Tensor out = ple.forward(inputs(4));
                System.out.println("  PLE 输出 = " + Arrays.toString(out.shape()) + " (应为 [4,2])");
            } catch (Throwable t) {
                System.out.println("  !! PLE 失败: " + shortMsg(t));
            }
            System.gc();
        }
    }

    static org.bytedeco.pytorch.recommend.models.multi_task.MMOE buildMmoe() {
        return new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                feats(4), List.of("classification", "classification"), 2,
                java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
    }

    static org.bytedeco.pytorch.recommend.models.multi_task.PLE buildPle() {
        return new org.bytedeco.pytorch.recommend.models.multi_task.PLE(
                feats(4), List.of("classification", "classification"), 1, 1, 1,
                java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
    }

    static List<Feature> feats(int n) {
        List<Feature> l = new ArrayList<>();
        for (int i = 0; i < n; i++) l.add(new SparseFeature("f" + i, 100, 8));
        return l;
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
