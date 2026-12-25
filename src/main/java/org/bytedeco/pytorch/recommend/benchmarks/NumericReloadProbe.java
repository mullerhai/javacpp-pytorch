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

/** 复现 benchmark 的 safetensors 通路：同实例导出 → 新实例回填 → 对比数值。 */
public final class NumericReloadProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));
        org.bytedeco.pytorch.global.torch.manual_seed(20261106L);

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 100, 8));

        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        mmoe.eval();

        Map<String, Tensor> x = new LinkedHashMap<>();
        for (int i = 0; i < 4; i++) {
            x.put("f" + i, org.bytedeco.pytorch.global.torch.randint(
                    10L, new long[]{4},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }
        Tensor expected = mmoe.forward(x);
        System.out.println("expected shape = " + Arrays.toString(expected.shape())
                + " 元素数=" + expected.numel());
        System.out.println("expected 值 = " + flat(expected));

        File dir = new File("/tmp/numeric_probe_st");
        dir.mkdirs();
        org.bytedeco.pytorch.export.SafeTensorsExporter.export(mmoe, dir, "mmoe", null);

        org.bytedeco.pytorch.recommend.models.multi_task.MMOE mmoe2 =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        mmoe2.eval();
        int n = org.bytedeco.pytorch.loader.ModelLoader.loadModule(dir, mmoe2);
        System.out.println("\n回填张量数 = " + n);

        Tensor got = mmoe2.forward(x);
        System.out.println("got shape = " + Arrays.toString(got.shape())
                + " 元素数=" + got.numel());
        System.out.println("got 值 = " + flat(got));

        // 逐个 expert 对比权重
        System.out.println("\n=== 逐 expert 权重对比 ===");
        compareExperts(mmoe, mmoe2);
    }

    static void compareExperts(Module a, Module b) throws Exception {
        org.bytedeco.pytorch.StringTensorDict da = a.named_parameters(true);
        org.bytedeco.pytorch.StringTensorDict db = b.named_parameters(true);
        System.out.println("  原实例参数数=" + da.size() + " 新实例参数数=" + db.size());
        Map<String, Tensor> mb = new LinkedHashMap<>();
        for (long i = 0; i < db.size(); i++) {
            mb.put(db.get(i).key().getString(), db.get(i).value());
        }
        for (long i = 0; i < da.size(); i++) {
            String k = da.get(i).key().getString();
            Tensor va = da.get(i).value();
            Tensor vb = mb.get(k);
            if (vb == null) {
                System.out.println("  新实例缺少键: " + k);
                continue;
            }
            boolean same = va.data_ptr().address() == vb.data_ptr().address();
            float maxDiff = 0f;
            if (va.numel() == vb.numel() && va.numel() > 0) {
                float[] fa = flatArr(va);
                float[] fb = flatArr(vb);
                for (int j = 0; j < fa.length; j++) {
                    maxDiff = Math.max(maxDiff, Math.abs(fa[j] - fb[j]));
                }
            }
            System.out.println("  " + k + "  同一张量? " + same
                    + "  最大偏差=" + maxDiff);
        }
    }

    static String flat(Tensor t) {
        return Arrays.toString(flatArr(t));
    }

    static float[] flatArr(Tensor t) {
        int n = (int) t.numel();
        float[] out = new float[n];
        Tensor flat = t.flatten();
        for (int i = 0; i < n; i++) {
            out[i] = flat.select(0, i).item_float();
        }
        return out;
    }
}
