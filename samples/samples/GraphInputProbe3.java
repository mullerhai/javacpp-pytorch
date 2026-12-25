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
import org.bytedeco.pytorch.c10.*;

public class GraphInputProbe3 {
    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        Tensor input = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();
        ValueArrayRef ins = g.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            System.out.println("input[" + i + "] name=" + v.debugName().getString()
                    + " type=" + (v.type() == null || v.type().isNull() ? "null" : v.type().toString())
                    + " typeKind=" + (v.type() == null || v.type().isNull() ? "-"
                        : "?"));
        }
        // 输出节点各输入的常量形状
        ValueArrayRef outs = g.outputs();
        JitNode n = outs.get(0).node();
        System.out.println("out node = " + n.kind().toQualString().getString());
        ValueArrayRef ni = n.inputs();
        for (int j = 0; j < ni.size(); j++) {
            Value iv = ni.get(j);
            JitNode pn = iv.node();
            String kind = (pn == null || pn.isNull()) ? "none" : pn.kind().toQualString().getString();
            System.out.println("  in[" + j + "] " + kind + " type="
                    + (iv.type() == null || iv.type().isNull() ? "null" : iv.type().toString()));
            if (pn != null && !pn.isNull()) {
                try {
                    if (pn.hasAttributeS("value")) {
                        Tensor t = pn.t(org.bytedeco.pytorch.c10.Symbol.attr("value"));
                        System.out.println("      const shape=" + java.util.Arrays.toString(t.shape()));
                    }
                } catch (Throwable e) {
                    System.out.println("      const read failed: " + e);
                }
            }
        }
    }
}
