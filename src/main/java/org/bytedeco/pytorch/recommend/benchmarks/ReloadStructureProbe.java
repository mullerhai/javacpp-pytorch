package org.bytedeco.pytorch.recommend.benchmarks;

import java.io.File;
import java.lang.reflect.Field;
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
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

/** 模拟 safetensors 通路：导出 → 建新实例 → 回填 → 前向，逐层检查结构。 */
public final class ReloadStructureProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 100, 8));

        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");

        System.out.println("=== 原实例 ===");
        dumpMlpStructure(mmoe, "expert_0");

        File dir = new File("/tmp/reload_probe_st");
        dir.mkdirs();
        org.bytedeco.pytorch.export.SafeTensorsExporter.export(mmoe, dir, "mmoe", null);
        System.out.println("\n已导出到 " + dir);

        System.out.println("\n=== 新实例（回填前）===");
        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe2 =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        dumpMlpStructure(mmoe2, "expert_0");

        int n = org.bytedeco.pytorch.loader.ModelLoader.loadModule(dir, mmoe2);
        System.out.println("\n回填张量数 = " + n);

        System.out.println("\n=== 新实例（回填后）===");
        dumpMlpStructure(mmoe2, "expert_0");

        Map<String, Tensor> x = new LinkedHashMap<>();
        for (int i = 0; i < 4; i++) {
            x.put("f" + i, org.bytedeco.pytorch.global.torch.randint(
                    10L, new long[]{4},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
        System.out.println("原实例前向 = " + Arrays.toString(mmoe.forward(x).shape()));
        System.out.println("新实例前向 = " + Arrays.toString(mmoe2.forward(x).shape()));
    }

    static void dumpMlpStructure(Module root, String prefix) throws Exception {
        // 找到名为 prefix 的子模块
        Module target = null;
        for (Module c : root.children().get()) {
            try {
                if (prefix.equals(c.name_().get())) { target = c; break; }
            } catch (Throwable ignored) { }
        }
        if (target == null) { System.out.println("  找不到子模块 " + prefix); return; }
        Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(target);
        System.out.println("  " + prefix + " 类型=" + typed.getClass().getSimpleName());
        if (!(typed instanceof MLP)) return;
        Field sf = MLP.class.getDeclaredField("sequential");
        sf.setAccessible(true);
        SequentialImpl seq = (SequentialImpl) sf.get(typed);
        System.out.println("    sequential.children().size() = " + seq.children().size());
        for (int i = 0; i < seq.children().size(); i++) {
            Module c = seq.children().get(i);
            Module r = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(c);
            System.out.println("      [" + i + "] " + r.getClass().getSimpleName());
        }
        Tensor probe = org.bytedeco.pytorch.global.torch.randn(new long[]{4, 32});
        System.out.println("    MLP.forward([4,32]) = "
                + Arrays.toString(typed.forward(probe).shape()) + " (应为 [4,128])");
    }
}
