import java.io.File;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter.Backend;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter.CompareResult;
import org.bytedeco.pytorch.onnx.schema.ONNXOpClassMapping;

import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 双通路 ONNX 导出端到端验证：
 *   1. C++ 通路导出 + 官方 schema 校验 + ONNX Runtime 加载推理
 *   2. Java 通路导出 + 官方 schema 校验 + ONNX Runtime 加载推理
 *   3. 两条通路结果对照
 */
public class DualBackendExportVerify {

    public static void main(String[] args) throws Exception {
        System.out.print(ONNXOpClassMapping.verify());

        // ---- 搭一个简单模型 ----
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        model.push_back(new ReLUImpl());
        model.push_back(new LinearImpl(16, 4));

        Tensor input = randn(new long[]{2, 8});
        Tensor[] inputs = new Tensor[]{input};

        ExportOptions opts = new ExportOptions()
                .opsetVersion(17)
                .inputNames("input")
                .outputNames("output")
                .verbose(true)
                .validateSchema(true, false);

        // ---- 1. C++ 通路 ----
        System.out.println("\n================ C++ 通路 ================");
        byte[] cppBytes = ONNXJavaExporter.exportCpp(model, inputs, opts);
        System.out.println("C++ 通路产物: " + cppBytes.length + " 字节");
        File cppFile = new File("/tmp/dual_cpp.onnx");
        ONNXJavaExporter.save(cppBytes, cppFile);
        System.out.println("已写入: " + cppFile);

        // ---- 2. Java 通路 ----
        System.out.println("\n================ Java 通路 ================");
        ONNXJavaExporter.Result jr =
                ONNXJavaExporter.exportJavaWithReport(model, inputs, opts);
        System.out.print(jr.getReport());
        byte[] javaBytes = jr.getBytes();
        System.out.println("Java 通路产物: " + javaBytes.length + " 字节");
        File javaFile = new File("/tmp/dual_java.onnx");
        ONNXJavaExporter.save(javaBytes, javaFile);
        System.out.println("已写入: " + javaFile);

        // ---- 3. 对照 ----
        System.out.println("\n================ 双通路对照 ================");
        CompareResult cmp = ONNXJavaExporter.exportBoth(model, inputs, opts);
        System.out.print(cmp.getReport());

        // ---- 4. ONNX Runtime 加载推理 ----
        System.out.println("\n================ ORT 加载推理 ================");
        for (File f : new File[]{cppFile, javaFile}) {
            try {
                org.bytedeco.pytorch.serving.onnxruntime.ONNXBackend b =
                        org.bytedeco.pytorch.serving.onnxruntime.ONNXBackend.load(
                                f.getAbsolutePath());
                Tensor out = b.run(input);
                System.out.println(f.getName() + " 推理成功, 输出 shape = "
                        + java.util.Arrays.toString(out.shape()));
                b.close();
            } catch (Throwable t) {
                System.out.println(f.getName() + " 推理失败: " + t.getMessage());
            }
        }

        // ---- 5. 默认后端 ----
        System.out.println("\n默认后端: " + ONNXJavaExporter.getDefaultBackend());
        ONNXJavaExporter.setDefaultBackend(Backend.CPP);
        System.out.println("改成 C++ 后: " + ONNXJavaExporter.getDefaultBackend());
        byte[] viaDefault = ONNXJavaExporter.export(model, inputs, opts);
        System.out.println("默认后端导出: " + viaDefault.length + " 字节");
        ONNXJavaExporter.setDefaultBackend(Backend.JAVA);
        System.out.println("恢复默认: " + ONNXJavaExporter.getDefaultBackend());
    }
}
