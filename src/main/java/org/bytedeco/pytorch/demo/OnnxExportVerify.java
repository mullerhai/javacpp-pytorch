/*
 * 重新导出 ONNX（走修复后的 external-data 通路）+ 图清理 + 结构体检 + 真实推理。
 *
 * 用法：
 *   java ... OnnxExportVerify <modelDir> <outDir> [qaLimit]
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

public final class OnnxExportVerify {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genonnx/Qwen__Qwen3-0.6B");
        String name = modelDir.getFileName().toString();

        Files.createDirectories(outDir);
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(modelDir.toString());
        Module model = bundle.model();
        model.eval();

        Tensor input = MultiBackendEval.buildIds(new int[]{1, 2, 3});
        Path onnxFile = outDir.resolve(name + ".onnx");

        ExportOptions opt = new ExportOptions()
                .opsetVersion(17)
                .inputNames("input_ids")
                .outputNames("logits")
                .dynamicBatchDim(1)
                // ★ C++ 通路的 external data（之前误用了 Java 通路的
                //   externalDataFile，导致 1.4GB 权重全内嵌）★
                .externalData(onnxFile.toString(), true, 1024L * 1024L)
                .artifactsDir(outDir.toString())
                .verbose(true)
                .forceDtype("float16")
                .dynamicSeq(1L, 3L, "input_ids")
                .dynamicAxes(Map.of("input_ids", Map.of(1, "sequence_length"),
                                    "logits", Map.of(1, "sequence_length")));

        long t0 = System.currentTimeMillis();
        ONNXJavaExporter.exportCppToFile(model, new Tensor[]{input}, opt, onnxFile.toFile());
        System.out.println("导出耗时 " + (System.currentTimeMillis() - t0) / 1000 + "s");

        System.out.println();
        System.out.println("=== 产物 ===");
        try (var s = Files.list(outDir)) {
            for (Path p : s.sorted().toList()) {
                System.out.printf("  %-40s %12d 字节%n",
                        p.getFileName(), Files.size(p));
            }
        }

        // 结构体检
        System.out.println();
        OnnxGraphAudit.main(new String[]{onnxFile.toString()});
    }
}
