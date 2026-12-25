import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.Tensor;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

/**
 * 探查 aten::linear 节点的输入顺序。
 */
public class GraphInputProbe {

    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        Tensor input = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();

        ValueArrayRef outs = g.outputs();
        for (int i = 0; i < outs.size(); i++) {
            JitNode n = outs.get(i).node();
            if (n == null || n.isNull()) continue;
            System.out.println("输出节点: " + n.kind().toQualString().getString());
            ValueArrayRef ni = n.inputs();
            for (int j = 0; j < ni.size(); j++) {
                Value iv = ni.get(j);
                JitNode pn = iv.node();
                System.out.println("  in[" + j + "] unique=" + iv.unique()
                        + " name=" + iv.debugName().getString()
                        + " producer=" + (pn == null || pn.isNull() ? "none"
                            : pn.kind().toQualString().getString()));
            }
        }

        System.out.println("\n=== 用 namedInput 试 ===");
        JitNode n = outs.get(0).node();
        for (String nm : new String[]{"input", "self", "weight", "bias"}) {
            try {
                if (n.hasNamedInput(nm)) {
                    Value v = n.namedInput(nm);
                    System.out.println("  namedInput(" + nm + ") = unique " + v.unique()
                            + " name=" + v.debugName().getString());
                }
            } catch (Throwable e) {
                System.out.println("  namedInput(" + nm + ") 抛异常: " + e);
            }
        }
    }
}
