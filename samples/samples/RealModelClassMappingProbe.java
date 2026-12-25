import org.bytedeco.pytorch.onnx.schema.ONNXSchemaValidator;
import org.bytedeco.pytorch.onnx.schema.ONNXOpClassMapping;

/**
 * 用真实 ONNX 模型验证类级映射在节点上的解析。
 */
public class RealModelClassMappingProbe {

    public static void main(String[] args) {
        String path = args.length > 0 ? args[0]
                : "/Users/muller/Documents/javacpp-mini-torch/pytorch-onnx-export-test/"
                + "target/export-out/eager_module.onnx";

        System.out.print(ONNXOpClassMapping.verify());
        System.out.println();

        ONNXSchemaValidator v = new ONNXSchemaValidator();
        ONNXSchemaValidator.Result r = v.validate(path);
        System.out.println(r.getReport());
    }
}
