import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.Tensor;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

public class GraphInputProbe2 {
    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        Tensor input = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();
        System.out.println("=== g.inputs() ===");
        ValueArrayRef ins = g.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            JitNode pn = v.node();
            System.out.println("  [" + i + "] unique=" + v.unique()
                    + " name=" + v.debugName().getString()
                    + " producer=" + (pn == null || pn.isNull() ? "none"
                        : pn.kind().toQualString().getString()));
        }
        System.out.println("=== g.outputs() ===");
        ValueArrayRef outs = g.outputs();
        for (int i = 0; i < outs.size(); i++) {
            System.out.println("  [" + i + "] unique=" + outs.get(i).unique()
                    + " name=" + outs.get(i).debugName().getString());
        }
        System.out.println("=== 前端节点 ===");
        org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
        System.out.println("front=" + nodes.front().kind().toQualString().getString());
        System.out.println("back=" + nodes.back().kind().toQualString().getString());
    }
}
