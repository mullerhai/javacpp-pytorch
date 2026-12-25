package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.pytorch.recommend.FeatureMapAdapter;

import java.io.File;
import java.io.FileOutputStream;
import java.util.Map;

/**
 * 诊断工具：把 Java ONNX 导出的字节落盘，便于用 onnx/onnxruntime 检查节点。
 */
public final class DumpJavaOnnx {

    private DumpJavaOnnx() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        try (PointerScope scope = new PointerScope()) {
            String which = args.length > 0 ? args[0] : "matching/GRU4Rec";
            String out = args.length > 1 ? args[1] : "/tmp/java_export.onnx";
            RecommendOnnxExportVerify.Case kase = null;
            for (Map.Entry<String, RecommendOnnxExportVerify.Case> e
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
            try (FileOutputStream fos = new FileOutputStream(new File(out))) {
                fos.write(r.getBytes());
            }
            System.out.println("已写出 " + out + " (" + r.getBytes().length + " 字节)");
            System.out.println(r.getReport());
        }
    }
}
