/*
 * AOTI .pt2 导出 + 加载推理的 Java 端端到端验证。
 *
 * 流程：
 *   1. 用 Java 端 AOTIExporter.exportToFile 把一个 eager 模块导出成 .pt2；
 *   2. 用 AOTIExporter.listEntries / readTextEntry 校验包结构与元数据
 *      （与 Python AOTI 规范逐项对照）；
 *   3. 用 Java 端 AOTIModelPackageLoader 加载刚导出的 .pt2 并推理；
 *   4. 校验数值与手算期望一致。
 *
 * 用法: java -cp <classpath> org.bytedeco.pytorch.demo.AOTIExportE2ETest [输出目录]
 */
import java.io.File;
import java.util.Arrays;
import java.util.List;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.inductor.*;

import static org.bytedeco.pytorch.global.torch.*;
import static org.bytedeco.pytorch.global.torch.ArtifactKind;

public class AOTIExportE2ETest {

    private static int failures = 0;

    private static void check(boolean ok, String what) {
        System.out.println((ok ? "  OK   " : "  FAIL ") + what);
        if (!ok) failures++;
    }

    private static String trim(String s) {
        return s == null ? "" : s.trim();
    }

    public static void main(String[] args) throws Exception {
        String outDir = args.length > 0 ? args[0] : "/tmp/aoti_java_e2e";
        new File(outDir).mkdirs();

        // ------------------------------------------------------------------
        // 1. 构造模型：y = relu(Linear(x * 2 + 1))，Linear 权重全 1、bias 全 0
        // ------------------------------------------------------------------
        System.out.println("=== 1. 构造模型 ===");
        final LinearImpl linear = new LinearImpl(4, 3);
        linear.weight().fill_(1.0);
        if (!linear.bias().isNull()) {
            linear.bias().fill_(0.0);
        }

        // 一个自定义 Module，forward 里手写 relu(linear(x*2+1))。
        final Module model = new Module() {
            @Override
            public Tensor forward(Tensor input) {
                return torch.relu(linear.forward(torch.add(torch.mul(input, 2.0), 1.0)));
            }
        };

        // 输入 [[1,2,3,4],[5,6,7,8]]
        Tensor input = new Tensor(new long[]{2, 4});
        FloatPointer dataPtr = new FloatPointer(8);
        dataPtr.put(new float[]{1, 2, 3, 4, 5, 6, 7, 8});
        input.copy_(dataPtr);
        System.out.println("  输入: " + input);

        // eager 参考输出（用于比对）
        Tensor eagerOut = model.forward(input);
        System.out.println("  eager 输出: " + eagerOut);

        // ------------------------------------------------------------------
        // 2. 导出
        // ------------------------------------------------------------------
        System.out.println("\n=== 2. Java 端导出 .pt2 ===");
        AOTIExporter.Options opt = new AOTIExporter.Options()
                .outputDir(outDir)
                .modelName("java_aoti_demo")
                .device(AOTIExporter.Device.CPU)
                .verbose(true);

        File pt2File;
        try {
            pt2File = AOTIExporter.exportToFile(model, new Tensor[]{input}, opt,
                    new File(outDir, "java_aoti_demo.pt2"));
        } catch (Throwable t) {
            System.out.println("  导出异常: " + t);
            t.printStackTrace();
            System.exit(1);
            return;
        }
        check(pt2File.exists(), ".pt2 文件已生成: " + pt2File);

        // ------------------------------------------------------------------
        // 3. 校验包结构
        // ------------------------------------------------------------------
        System.out.println("\n=== 3. 校验包结构 ===");
        List<String> entries = AOTIExporter.listEntries(pt2File);
        for (String e : entries) System.out.println("  " + e);

        check(entries.contains("archive_format"), "含 archive_format");
        check(entries.contains("archive_version"), "含 archive_version");
        check(entries.contains(".data/version"), "含 .data/version");
        check(entries.contains("byteorder"), "含 byteorder");
        check(entries.contains(".data/serialization_id"), "含 .data/serialization_id");

        String modelDir = "data/aotinductor/java_aoti_demo/";
        check(entries.contains(modelDir + "java_aoti_demo.wrapper.so"), "含 .wrapper.so");
        check(entries.contains(modelDir + "java_aoti_demo.wrapper.cpp"), "含 .wrapper.cpp");
        check(entries.contains(modelDir + "java_aoti_demo.wrapper_metadata.json"),
                "含 .wrapper_metadata.json");

        check("pt2".equals(trim(AOTIExporter.readTextEntry(pt2File, "archive_format"))),
                "archive_format == pt2");
        check("0".equals(trim(AOTIExporter.readTextEntry(pt2File, "archive_version"))),
                "archive_version == 0");
        check("6".equals(trim(AOTIExporter.readTextEntry(pt2File, ".data/version"))),
                ".data/version == 6");
        check("little".equals(trim(AOTIExporter.readTextEntry(pt2File, "byteorder"))),
                "byteorder == little");
        String sid = trim(AOTIExporter.readTextEntry(pt2File, ".data/serialization_id"));
        check(sid.length() == 40, "serialization_id 是 40 位 (实际 " + sid.length() + ")");
        String meta = AOTIExporter.readTextEntry(pt2File,
                modelDir + "java_aoti_demo.wrapper_metadata.json");
        System.out.println("  wrapper_metadata = " + meta);
        check(meta != null && meta.contains("AOTI_DEVICE_KEY"),
                "wrapper_metadata 含 AOTI_DEVICE_KEY");
        check(meta != null && meta.contains("AOTI_CPU_ISA"),
                "wrapper_metadata 含 AOTI_CPU_ISA");

        check(AOTIExporter.detectKind(pt2File) == ArtifactKind.AOTI_PT2,
                "detectKind == AOTI_PT2");

        // ------------------------------------------------------------------
        // 4. Java 端加载 + 推理
        // ------------------------------------------------------------------
        System.out.println("\n=== 4. Java 端 AOTIModelPackageLoader 加载 + 推理 ===");
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2File.getAbsolutePath(), "java_aoti_demo");
        System.out.println("  loader 创建成功");

        TensorVector inputs = new TensorVector();
        inputs.push_back(input);
        TensorVector outputs = loader.run(inputs);
        check(outputs.size() == 1, "输出个数 == 1 (实际 " + outputs.size() + ")");

        Tensor out = outputs.get(0);
        System.out.println("  输出: " + out);
        System.out.println("  输出形状: " + Arrays.toString(out.sizes().vec().get()));

        // 与 eager 输出比对
        Tensor ref = eagerOut.contiguous();
        Tensor got = out.contiguous();
        check(Arrays.equals(ref.sizes().vec().get(), got.sizes().vec().get()),
                "输出形状与 eager 一致");
        int n = (int) ref.numel();
        FloatPointer rp = new FloatPointer(n);
        FloatPointer gp = new FloatPointer(n);
        ref.data().get(rp);
        got.data().get(gp);
        float worst = 0f;
        for (int i = 0; i < n; i++) {
            float d = Math.abs(rp.get(i) - gp.get(i));
            if (d > worst) worst = d;
        }
        System.out.println("  与 eager 最大偏差: " + worst);
        check(worst < 1e-4f, "推理数值与 eager 一致");

        System.out.println(failures == 0 ? "\nPASS 全部通过" : "\nFAIL " + failures + " 项失败");
        System.exit(failures == 0 ? 0 : 1);
    }
}
