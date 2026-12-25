import org.bytedeco.pytorch.onnx.schema.ONNXSchemaGlueClasses;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry;

/**
 * 验证：634 个胶水类全部加载后，原生注册表里到底有多少算子形态。
 */
public class GlueClassVerifyProbe {

    public static void main(String[] args) {
        System.out.print(ONNXSchemaGlueClasses.verifyAgainstRegistry());

        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        System.out.print(reg.summary());

        // 抽样：查几个关键算子的 schema
        for (String op : new String[]{"GRU", "Attention", "RotaryEmbedding",
                "LayerNormalization", "BitCast", "QuantizeLinear", "If", "Loop"}) {
            Object s = reg.lookup(op, 27, "ai.onnx");
            System.out.println("查 " + op + " @opset27 -> " + s);
        }
    }
}
