/* 探测 JavaCPP 带的 ONNX Runtime（1.28.0）在 CPU EP 上对 bf16 / fp16
 * 各算子的支持情况。这决定我们导出的 ONNX 应该「保持原 dtype」
 * 还是「权重存原 dtype、计算走 fp32」。
 */
import ai.onnxruntime.*;
import java.nio.file.*;
import java.util.*;

public class ProbeOrtDtypes {
    static byte[] buildModel(String op, int elemType) {
        // 手写一个最小 ONNX ModelProto（protobuf wire format）太麻烦，
        // 改用 onnxruntime 的 OrtSession.SessionOptions 无法建图。
        // 这里走「Python 预生成 onnx 文件」的方式由调用方传入。
        return null;
    }

    public static void main(String[] args) throws Exception {
        // 生成好的探针模型目录（由 Python 预先写好）
        Path dir = Path.of(args.length > 0 ? args[0] : "/tmp/ort_dtype_probe");
        try (OrtEnvironment env = OrtEnvironment.getEnvironment()) {
            for (String f : new String[]{"bf16_mul.onnx", "bf16_add.onnx", "bf16_matmul.onnx",
                    "bf16_softmax.onnx", "fp16_mul.onnx", "fp16_add.onnx", "fp16_matmul.onnx"}) {
                Path p = dir.resolve(f);
                if (!Files.exists(p)) {
                    System.out.println("  (missing) " + f);
                    continue;
                }
                try (OrtSession.SessionOptions so = new OrtSession.SessionOptions();
                     OrtSession sess = env.createSession(p.toString(), so)) {
                    Map<String, OnnxTensor> in = new LinkedHashMap<>();
                    for (NodeInfo ni : sess.getInputInfo().values()) {
                        long[] shape = new long[ni.getInfo().getShape().length];
                        for (int i = 0; i < shape.length; i++) shape[i] = 4;
                        OnnxTensor t = OnnxTensor.createTensor(env,
                                FloatBuffer.wrap(new float[4]), shape, ni.getInfo().getType());
                        in.put(ni.getName(), t);
                    }
                    try (OrtSession.Result r = sess.run(in)) {
                        System.out.println("  OK   " + f);
                    }
                } catch (Throwable t) {
                    String m = t.getMessage();
                    if (m != null && m.length() > 150) m = m.substring(0, 150);
                    System.out.println("  FAIL " + f + " :: " + m);
                }
            }
        }
    }
}
