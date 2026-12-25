package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.pytorch.recommend.FeatureMapAdapter;

import java.util.Map;

/**
 * 诊断工具：导出指定模型并打印 ATen 图的节点类型 / rank / 尺寸。
 *
 * <p>用途：定位 ONNX 导出时 squeeze/unsqueeze 的 axes 与实际尺寸不符、
 * matmul 两输入 rank 不匹配等问题。</p>
 */
public final class AtenGraphDump {

    private AtenGraphDump() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        try (PointerScope scope = new PointerScope()) {
            String which = args.length > 0 ? args[0] : "matching/DSSM";
            RecommendOnnxExportVerify.Case kase = null;
            for (java.util.Map.Entry<String, RecommendOnnxExportVerify.Case> e
                    : RecommendOnnxExportVerify.cases()) {
                if (e.getKey().equals(which)) { kase = e.getValue(); break; }
            }
            if (kase == null) {
                System.out.println("找不到用例 " + which);
                return;
            }
            Module model = kase.build();
            model.eval();
            Map<String, Tensor> inputs = kase.inputs(model);
            FeatureMapAdapter adapter = new FeatureMapAdapter(model);
            adapter.bindInputs(inputs);
            Tensor flat = adapter.flatten(inputs).contiguous();

            ExportOptions opts = new ExportOptions()
                    .inputNames("input")
                    .outputNames("output")
                    .opsetVersion(17)
                    .verbose(true);
            ONNXJavaExporter.Result r =
                    ONNXJavaExporter.exportJavaWithReport(adapter, new Tensor[]{flat}, opts);
            System.out.println(r.getReport());
        }
    }
}
