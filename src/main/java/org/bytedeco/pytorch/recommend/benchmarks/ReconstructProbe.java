package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.export.HfModelConfig;
import org.bytedeco.pytorch.export.ModelStructureReconstructor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

import java.io.File;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 探针：从 config.json + safetensors 复原模型，验证推理结果逐位一致。
 */
public final class ReconstructProbe {
    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType("cpu"));

        List<Feature> f = new ArrayList<>();
        for (int i = 0; i < 4; i++) f.add(new SparseFeature("f" + i, 32, 8));

        org.bytedeco.pytorch.recommend.models.ranking.DeepFM m = new org.bytedeco.pytorch.recommend.models.ranking.DeepFM(
                f, f, 8, new long[]{32L, 16L}, 0.2f, "cpu");
        m.eval();

        File dir = new File("/tmp/recon_probe");
        HfModelConfig.export(m, dir, "deepfm", "DeepFMForRanking", null, 0L, null, null);

        System.out.println("=== config.json (blocks / model_class / model_args) ===");
        Map<String, Object> cfg = HfModelConfig.readConfig(dir);
        System.out.println("model_class = " + cfg.get("model_class"));
        System.out.println("model_args  = " + cfg.get("model_args"));
        System.out.println("blocks      = " + cfg.get("blocks"));

        System.out.println("=== reconstruct ===");
        org.bytedeco.pytorch.recommend.models.ranking.DeepFM r =
                (org.bytedeco.pytorch.recommend.models.ranking.DeepFM) ModelStructureReconstructor.reconstruct(dir);
        System.out.println("report: " + ModelStructureReconstructor.lastReport());
        System.out.println("class: " + r.getClass().getSimpleName());

        int n = HfModelConfig.loadAsModuleZeroCopy(r, dir, true);
        System.out.println("injected " + n + " tensors");

        // ---- 前向对比 ----
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        for (int i = 0; i < 4; i++) {
            sparse.put("f" + i, org.bytedeco.pytorch.global.torch.randint(32L,
                    new long[]{2L, 1L}));
        }
        Map<String, Tensor> dense = new LinkedHashMap<>();

        Tensor o1 = m.forward(sparse, dense);
        Tensor o2 = r.forward(sparse, dense);
        System.out.println("orig  : " + shape(o1) + " " + str(o1));
        System.out.println("recon : " + shape(o2) + " " + str(o2));
        System.out.println("max abs diff = " + diff(o1, o2));
    }

    static String shape(Tensor t) {
        return t == null ? "null" : java.util.Arrays.toString(t.shape()).toString();
    }

    static String str(Tensor t) {
        if (t == null) return "null";
        return String.valueOf(t.contiguous().cpu().data_ptr_float().get(0));
    }

    static double diff(Tensor a, Tensor b) {
        if (a == null || b == null) return Double.NaN;
        int n = (int) a.numel();
        org.bytedeco.javacpp.FloatPointer pa = a.contiguous().cpu().data_ptr_float();
        org.bytedeco.javacpp.FloatPointer pb = b.contiguous().cpu().data_ptr_float();
        double m = 0;
        for (int i = 0; i < n; i++) {
            m = Math.max(m, Math.abs(pa.get(i) - pb.get(i)));
        }
        return m;
    }
}
