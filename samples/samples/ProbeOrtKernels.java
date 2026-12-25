import org.bytedeco.pytorch.serving.onnxruntime.*;

import java.nio.file.*;

/**
 * 用 Java 侧（ORT 1.28）实测：CPU EP 到底支持哪些 dtype 的算子。
 * 这是决定 bf16/fp16 ONNX 能不能跑的直接依据。
 */
public class ProbeOrtKernels {

    static String onnxMl() {
        return "<?xml version=\"1.0\"?>\n"
             + "<onnx xmlns=\"http://onnx.ai/onnx\">\n"
             + "  <ir_version value=\"10\"/>\n"
             + "  <opset_import><domain value=\"\"/><version value=\"17\"/></opset_import>\n"
             + "  <graph name=\"g\">\n"
             + "    <node><domain value=\"\"/><op_type value=\"Mul\"/>\n"
             + "      <input value=\"A\"/><input value=\"B\"/><output value=\"O\"/></node>\n"
             + "    <initializer><name>A</name><data_type value=\"%DTYPE\"/>\n"
             + "      <dims><dim value=\"4\"/></dims><raw_data value=\"HEX\"/></initializer>\n"
             + "    <initializer><name>B</name><data_type value=\"%DTYPE\"/>\n"
             + "      <dims><dim value=\"4\"/></dims><raw_data value=\"HEX\"/></initializer>\n"
             + "    <output><name>O</name><type><tensor_type><elem_type value=\"%DTYPE\"/>\n"
             + "      <shape><dim value=\"4\"/></shape></tensor_type></type></output>\n"
             + "  </graph>\n"
             + "</onnx>\n";
    }

    static String hexBf16() {
        // 1.0f 的 bf16 = 0x3F80 (小端 2 字节)
        return "803f803f803f803f";
    }

    static String hexFp16() {
        // 1.0h = 0x3C00
        return "003c003c003c003c";
    }

    static String hexFp32() {
        // 1.0f = 0x3F800000
        return "0000803f0000803f0000803f0000803f";
    }

    static void probe(String label, int dtype, String hex) throws Exception {
        String xml = onnxMl().replace("%DTYPE", String.valueOf(dtype))
                              .replace("HEX", hex);
        Path p = Files.createTempFile("probe_", ".onnx");
        Files.write(p, xml.getBytes("UTF-8"));
        try {
            ONNXSession s = ONNXSession.load(p);
            System.out.println("  " + label + " : LOAD OK");
            s.close();
        } catch (Throwable t) {
            String m = String.valueOf(t.getMessage());
            if (m.length() > 900) m = m.substring(0, 900);
            System.out.println("  " + label + " : FAIL -> " + m);
        } finally {
            Files.deleteIfExists(p);
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== ONNX Runtime (Java 侧) CPU EP 算子 dtype 支持实测 ===");
        String dir = args.length > 0 ? args[0] : "/tmp/ortprobe";
        Path[] files = {
            Path.of(dir, "Mul_1.onnx"),      // float32
            Path.of(dir, "Mul_10.onnx"),     // float16
            Path.of(dir, "Mul_16.onnx"),     // bfloat16
            Path.of(dir, "MatMul_16.onnx"),  // bfloat16
            Path.of(dir, "Add_16.onnx"),     // bfloat16
            Path.of(dir, "Softmax_16.onnx"), // bfloat16
            Path.of(dir, "bf16init_cast.onnx"), // bf16 init -> Cast fp32 -> Mul fp32
            Path.of(dir, "bf16_to_fp16.onnx"),  // bf16 init -> Cast fp16 -> Mul fp16
            Path.of(dir, "bf16_to_fp32.onnx")   // bf16 init -> Cast fp32 -> Mul fp32
        };
        for (Path p : files) {
            if (!Files.exists(p)) { System.out.println("  " + p.getFileName() + " : MISSING"); continue; }
            try {
                ONNXSession s = ONNXSession.load(p);
                System.out.println("  " + p.getFileName() + " : LOAD OK");
                s.close();
            } catch (Throwable t) {
                String m = String.valueOf(t.getMessage());
                int i = m.indexOf("failed:");
                if (i >= 0) m = m.substring(i + 7);
                if (m.length() > 200) m = m.substring(0, 200);
                System.out.println("  " + p.getFileName() + " : FAIL -> " + m);
            }
        }
    }
}
