import org.bytedeco.javacpp.Loader;
import org.bytedeco.onnx.ISchemaRegistry;
import org.bytedeco.onnx.OpSchema;
import org.bytedeco.onnx.OpSchemaRegistry;

import org.bytedeco.pytorch.jit.*;

/**
 * 探针：验证 {@code GetSchema(op, opset, domain)} 与 {@code Schema(op, domain)}
 * 取到的形态是否不同。
 *
 * <p>关键验证点：{@code ReduceMean} 在 opset 17 的合法属性是
 * {@code [axes, keepdims]}，在 opset 18+ 是
 * {@code [noop_with_empty_axes, keepdims]}。</p>
 */
public final class OnnxSchemaVersionProbe {

    public static void main(String[] args) {
        Loader.load(org.bytedeco.onnx.presets.onnx.class);
        ISchemaRegistry reg = OpSchemaRegistry.Instance();

        String[] ops = {"ReduceMean", "ReduceMax", "ReduceSum", "Softmax", "Gather"};
        int[] opsets = {13, 17, 18, 20};

        for (String op : ops) {
            System.out.println("=== " + op);
            for (int v : opsets) {
                OpSchema s = reg.GetSchema(op, v, "");
                if (s == null || s.isNull()) {
                    System.out.printf("   opset %-3d -> (null)%n", v);
                    continue;
                }
                StringBuilder attrs = new StringBuilder();
                try {
                    org.bytedeco.onnx.StringAttributeMap am = s.attributes();
                    if (am != null && !am.isNull()) {
                        for (org.bytedeco.onnx.StringAttributeMap.Iterator it = am.begin();
                                it != null && !it.equals(am.end()); it = it.increment()) {
                            OpSchema.Attribute a = it.second();
                            if (a != null && !a.isNull() && a.name() != null
                                    && !a.name().isNull()) {
                                if (attrs.length() > 0) attrs.append(", ");
                                attrs.append(a.name().getString());
                            }
                        }
                    }
                } catch (Throwable t) {
                    attrs.append("(err ").append(t.getMessage()).append(")");
                }
                System.out.printf("   opset %-3d -> since=%d attrs=[%s] minIn=%d maxIn=%d%n",
                        v, s.SinceVersion(), attrs, s.min_input(), s.max_input());
            }
            // 旧接口（最新形态）
            OpSchema latest = OpSchemaRegistry.Schema(op, "");
            if (latest != null && !latest.isNull()) {
                System.out.printf("   Schema(op,domain) -> since=%d%n", latest.SinceVersion());
            }
        }
    }
}
