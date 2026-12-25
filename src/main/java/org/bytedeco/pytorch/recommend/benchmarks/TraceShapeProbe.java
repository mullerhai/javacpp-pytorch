package org.bytedeco.pytorch.recommend.benchmarks;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.FeatureMapAdapter;

/** 探针：dump 适配器 trace 出的 ONNX 图，定位形状异常。 */
public final class TraceShapeProbe {

    private TraceShapeProbe() { }

    public static void main(String[] args) throws Exception {
        org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class);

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

        FeatureMapAdapter adapter = new FeatureMapAdapter(deepfm);
        adapter.bindInputs(x);
        Tensor flat = adapter.flatten(x);
        System.out.println("[探针] flat 形状 = " + flat.sizes());

        // 打印 adapter 的 forward 走的是哪条路径
        System.out.println("[探针] inner 类型 = " + deepfm.getClass().getName());

        // 走 ONNX graph string，看 trace 出来的图
        try {
            String g = org.bytedeco.pytorch.onnx.ONNXExporter.graphString(
                    adapter, new Tensor[]{flat},
                    new org.bytedeco.pytorch.onnx.ExportOptions()
                            .inputNames("input").outputNames("output"));
            System.out.println("[探针] ===== ONNX 图 =====");
            System.out.println(g);
        } catch (Throwable t) {
            System.out.println("[探针] graphString 失败: " + t);
            t.printStackTrace(System.out);
        }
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
