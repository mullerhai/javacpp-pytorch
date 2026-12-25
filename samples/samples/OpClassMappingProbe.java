import org.bytedeco.pytorch.onnx.schema.ONNXOpClassMapping;

/**
 * 验证：类级映射（胶水类 → ATen）全量自检。
 */
public class OpClassMappingProbe {

    public static void main(String[] args) {
        System.out.print(ONNXOpClassMapping.verify());

        // 抽样打印几个算子的所有版本形态
        for (String[] q : new String[][]{
                {"GRU", "ai.onnx"}, {"Attention", "ai.onnx"},
                {"LayerNormalization", "ai.onnx"}, {"TreeEnsemble", "ai.onnx.ml"}}) {
            System.out.println("---- " + q[1] + "::" + q[0] + " ----");
            for (ONNXOpClassMapping.Entry e : ONNXOpClassMapping.versionsOf(q[0], q[1])) {
                System.out.println("   " + e);
            }
        }

        // 按胶水类查
        System.out.println("\n按胶水类查 GRU_Onnx_ver14:");
        System.out.println("   " + ONNXOpClassMapping.forGlueClass(
                org.bytedeco.onnx.GRU_Onnx_ver14.class));
        System.out.println("按胶水类查 Attention_Onnx_ver23:");
        System.out.println("   " + ONNXOpClassMapping.forGlueClass(
                org.bytedeco.onnx.Attention_Onnx_ver23.class));
    }
}
