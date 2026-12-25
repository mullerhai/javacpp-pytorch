package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.FeatureMapAdapter;

/**
 * 适配器连通性探针：验证 {@link FeatureMapAdapter} 能把
 * 「Map 输入的推荐模型」包装成「单张量输入」，且前向数值一致。
 */
public final class AdapterProbe {

    private AdapterProbe() { }

    public static void main(String[] args) throws Exception {
        org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class);
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));

        // DeepFM：forward(Map)
        Module deepfm = new org.bytedeco.pytorch.recommend.models.ranking.DeepFM(
                feats(4), feats(4), 8, new long[]{32L, 16L}, 0.0f, "cpu");
        deepfm.eval();

        Map<String, Tensor> x = new LinkedHashMap<>();
        for (int i = 0; i < 4; i++) {
            x.put("f" + i, org.bytedeco.pytorch.global.torch.randint(
                    64, new long[]{4},
                    new org.bytedeco.pytorch.TensorOptions().dtype(
                            new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Long))));
        }

        Tensor direct = ((org.bytedeco.pytorch.recommend.models.ranking.DeepFM) deepfm).forward(x);
        System.out.println("[探针] 原始 forward(Map) 输出形状 = " + direct.sizes());

        FeatureMapAdapter adapter = new FeatureMapAdapter(deepfm, "f0", "f1", "f2", "f3");
        adapter.bindInputs(x);
        Tensor flat = adapter.flatten(x);
        System.out.println("[探针] 展平后形状 = " + flat.sizes());

        Tensor viaAdapter = adapter.forward(flat);
        System.out.println("[探针] 适配器 forward 输出形状 = " + viaAdapter.sizes());

        boolean ok = org.bytedeco.pytorch.global.torch.allclose(
                viaAdapter, direct, 1e-5, 1e-4, true);
        System.out.println("[探针] 数值一致 = " + ok);
        if (!ok) {
            System.out.println("[探针] 直接前向值 = " + direct.item_float());
            System.out.println("[探针] 适配器值   = " + viaAdapter.item_float());
        }
        System.out.println("[探针] 完成");
    }

    private static java.util.List<org.bytedeco.pytorch.recommend.basic.features.Feature> feats(int n) {
        java.util.List<org.bytedeco.pytorch.recommend.basic.features.Feature> l =
                new java.util.ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            l.add(new org.bytedeco.pytorch.recommend.basic.features.SparseFeature(
                    "f" + i, 64, 8));
        }
        return l;
    }
}
