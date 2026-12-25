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
 * 打印 Java ONNX 导出路径的诊断信息（警告 / 未映射算子）。
 */
public final class OnnxJavaReportProbe {

    private OnnxJavaReportProbe() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        try (PointerScope scope = new PointerScope()) {
            RecommendOnnxExportVerify.Case kase =
                    RecommendOnnxExportVerify.cases().get(0).getValue();
            Module model = kase.build();
            model.eval();
            Map<String, Tensor> inputs = kase.inputs(model);
            FeatureMapAdapter adapter = new FeatureMapAdapter(model);
            adapter.bindInputs(inputs);
            Tensor flat = adapter.flatten(inputs).contiguous();

            ExportOptions opts = new ExportOptions()
                    .inputNames("input")
                    .outputNames("output")
                    .opsetVersion(17);
            ONNXJavaExporter.Result r =
                    ONNXJavaExporter.exportJavaWithReport(adapter, new Tensor[]{flat}, opts);
            System.out.println(r.getReport());
        }
    }
}
