import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.SigmoidImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.Tensor;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

/** 探查多层模型的 script() 图结构。 */
public class GraphInputProbe4 {
    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        model.push_back(new ReLUImpl());
        model.push_back(new LinearImpl(16, 4));
        model.push_back(new SigmoidImpl());

        Tensor input = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();

        System.out.println("=== g.inputs() ===");
        ValueArrayRef ins = g.inputs();
        for (int i = 0; i < ins.size(); i++) {
            System.out.println("  [" + i + "] unique=" + ins.get(i).unique()
                    + " name=" + ins.get(i).debugName().getString());
        }
        System.out.println("=== g.outputs() ===");
        ValueArrayRef outs = g.outputs();
        for (int i = 0; i < outs.size(); i++) {
            System.out.println("  [" + i + "] unique=" + outs.get(i).unique()
                    + " name=" + outs.get(i).debugName().getString());
        }
        System.out.println("=== 节点 ===");
        org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
        org.bytedeco.pytorch.jit.graph_node_list_iterator it = nodes.begin();
        int idx = 0;
        while (true) {
            JitNode n = it.access();
            if (n == null || n.isNull()) break;
            StringBuilder sb = new StringBuilder();
            sb.append("node[").append(idx).append("] ").append(n.kind().toQualString().getString());
            ValueArrayRef ni = n.inputs();
            for (int j = 0; j < ni.size(); j++) {
                Value iv = ni.get(j);
                JitNode pn = iv.node();
                sb.append("\n    in[").append(j).append("] u=").append(iv.unique())
                  .append(" producer=").append(pn == null || pn.isNull() ? "none"
                      : pn.kind().toQualString().getString());
                if (pn != null && !pn.isNull() && pn.hasAttributeS("value")) {
                    try {
                        Tensor t = pn.t(org.bytedeco.pytorch.c10.Symbol.attr("value"));
                        sb.append(" shape=").append(java.util.Arrays.toString(t.shape()));
                    } catch (Throwable e) { }
                }
            }
            ValueArrayRef no = n.outputs();
            for (int j = 0; j < no.size(); j++) {
                sb.append("\n    out[").append(j).append("] u=").append(no.get(j).unique());
            }
            System.out.println(sb);
            // iterator 前进
            org.bytedeco.pytorch.jit.graph_node_list_iterator next = it.increment();
            if (next == null) break;
            if (next.isNull()) break;
            it = next;
            idx++;
            if (idx > 200) break;
        }
    }
}
