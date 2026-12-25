package org.bytedeco.pytorch.recommend.benchmarks;

import java.io.File;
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

/** 精确复现 benchmark 的 safetensors 通路（含 FeatureMapAdapter 包装）。 */
public final class BenchPathProbe {

    static final int BATCH = 4;

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));
        org.bytedeco.pytorch.global.torch.manual_seed(20261106L);

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 64, 8));

        // ---- build 模型 ----
        org.bytedeco.pytorch.recommend.models.multi_task.MMOE model =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        model.eval();

        // ---- inputs ----
        Map<String, Tensor> inputs = new LinkedHashMap<>();
        for (Feature f : feats) {
            inputs.put(f.name(), org.bytedeco.pytorch.global.torch.randint(
                    64L, new long[]{BATCH},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }

        // ---- 基准前向（Map 入口）----
        Tensor expected = model.forward(inputs);
        System.out.println("基准前向 (Map 入口) shape=" + Arrays.toString(expected.shape())
                + " 元素数=" + expected.numel());
        expected = expected.contiguous();
        System.out.println("contiguous 后 元素数=" + expected.numel()
                + " data_ptr=" + expected.data_ptr().address());

        // ---- exportable = FeatureMapAdapter(model) ----
        org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter =
                new org.bytedeco.pytorch.recommend.FeatureMapAdapter(model);
        adapter.bindInputs(inputs);
        Tensor flat = adapter.flatten(inputs).contiguous();
        System.out.println("adapter.flatten shape=" + Arrays.toString(flat.shape()));

        Tensor adapterOut = adapter.forward(flat);
        System.out.println("adapter.forward shape=" + Arrays.toString(adapterOut.shape())
                + " 元素数=" + adapterOut.numel());
        System.out.println("adapter 输出与基准一致? "
                + (adapterOut.numel() == expected.numel()
                   && org.bytedeco.pytorch.global.torch.allclose(adapterOut, expected, 1e-4, 1e-3, true)));

        // ---- 导出 ----
        File dir = new File("/tmp/bench_path_st");
        dir.mkdirs();
        org.bytedeco.pytorch.export.SafeTensorsExporter.export(adapter, dir, "mmoe", null);

        // ---- 新实例 + 适配器 ----
        org.bytedeco.pytorch.recommend.models.multi_task.MMOE model2 =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        model2.eval();
        org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter2 =
                new org.bytedeco.pytorch.recommend.FeatureMapAdapter(model2);
        adapter2.bindInputs(inputs);

        int n = org.bytedeco.pytorch.loader.ModelLoader.loadModule(dir, adapter2);
        System.out.println("\n回填张量数 = " + n);

        Map<String, Tensor> expInputs = new LinkedHashMap<>();
        expInputs.put("input", adapter2.flatten(inputs).contiguous());
        Tensor got = adapter2.forward(expInputs.get("input"));
        System.out.println("回填后 adapter.forward shape=" + Arrays.toString(got.shape())
                + " 元素数=" + got.numel());
        System.out.println("expected 元素数=" + expected.numel());
        System.out.println("一致? " + (got.numel() == expected.numel()
                && org.bytedeco.pytorch.global.torch.allclose(got, expected, 1e-4, 1e-3, true)));
    }
}
