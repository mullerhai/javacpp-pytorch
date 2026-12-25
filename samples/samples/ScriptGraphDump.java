import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Method;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

import static org.bytedeco.pytorch.global.torch.*;

public class ScriptGraphDump {
    public static void main(String[] args) throws Exception {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        model.push_back(new ReLUImpl());
        model.push_back(new LinearImpl(16, 4));
        Tensor input = randn(new long[]{2, 8});
        JitModule jit = ONNXExporter.script(model, new Tensor[]{input}, "OnnxExportModule");
        Method m = jit.get_method("forward");
        Graph g = m.graph();
        System.out.println("=== inputs ===");
        ValueArrayRef ins = g.inputs();
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            System.out.println("  [" + i + "] " + v.debugName().getString()
                + " type=" + v.type().toString()
                + " node=" + (v.node().isNull() ? "null" : v.node().kind().toQualString().getString()));
        }
        System.out.println("=== outputs ===");
        ValueArrayRef outs = g.outputs();
        for (int i = 0; i < outs.size(); i++) {
            Value v = outs.get(i);
            System.out.println("  [" + i + "] " + v.debugName().getString()
                + " type=" + v.type().toString()
                + " node=" + (v.node().isNull() ? "null" : v.node().kind().toQualString().getString()));
        }
        System.out.println("=== graph ===");
        System.out.println(g.toString());
        System.out.println("=== nodes ===");
        // 反向回溯打印
        printDeps(g.outputs().get(0), 0, new java.util.HashSet<Long>());
    }

    static void printDeps(Value v, int depth, java.util.Set<Long> seen) {
        if (v == null || v.isNull() || depth > 50) return;
        long id = v.unique();
        if (!seen.add(id)) return;
        JitNode n = v.node();
        if (n == null || n.isNull()) {
            System.out.println(rep(depth) + v.debugName().getString() + " (no node)");
            return;
        }
        System.out.println(rep(depth) + v.debugName().getString() + " <- "
            + n.kind().toQualString().getString()
            + "  inputs=" + n.inputs().size() + " outputs=" + n.outputs().size());
        ValueArrayRef ni = n.inputs();
        for (int i = 0; i < ni.size(); i++) {
            printDeps(ni.get(i), depth + 1, seen);
        }
    }
    static String rep(int d) { StringBuilder sb = new StringBuilder(); for (int i=0;i<d;i++) sb.append("  "); return sb.toString(); }
}
