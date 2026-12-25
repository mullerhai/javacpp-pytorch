import org.bytedeco.pytorch.onnx.schema.ONNXAtenOpMap;

/**
 * 验证：映射表 vs 胶水类全量清单的覆盖情况。
 */
public class AtenMapCoverageProbe {

    public static void main(String[] args) {
        System.out.print(ONNXAtenOpMap.verifyAgainstGlueClasses());
        System.out.println("未映射算子: " + ONNXAtenOpMap.unmappedOperators());
    }
}
