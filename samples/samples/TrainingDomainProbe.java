import org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry;
import org.bytedeco.pytorch.onnx.schema.ONNXAtenOpMap;

import org.bytedeco.pytorch.optim.*;

/**
 * 验证 preview.training 域算子（Adagrad/Adam/Momentum/Gradient）。
 * 这些算子在 preset 里只有 OpSet_OnnxTraining_ver1 聚合类，没有独立胶水类。
 */
public class TrainingDomainProbe {

    public static void main(String[] args) {
        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        String[] ops = {"Adagrad", "Adam", "Momentum", "Gradient"};
        for (String op : ops) {
            Object s = reg.lookup(op, 1, "ai.onnx.preview.training");
            System.out.println(op + " -> " + s);
            System.out.println("   ATen映射: " + ONNXAtenOpMap.rule(op));
        }
    }
}
