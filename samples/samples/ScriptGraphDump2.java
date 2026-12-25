import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.recommend.benchmarks.RecommendOnnxExportVerify;

import java.util.*;

public class ScriptGraphDump2 {
    public static void main(String[] args) throws Exception {
        Map<String, RecommendOnnxExportVerify.Case> cases = RecommendOnnxExportVerify.cases();
        for (String key : new String[]{"ranking/DeepFM", "matching/GRU4Rec"}) {
            RecommendOnnxExportVerify.Case kase = cases.get(key);
            if (kase == null) { System.out.println("no case " + key); continue; }
            Module model = kase.build();
            model.eval();
            Map<String, Tensor> inputs = kase.inputs(model);
            Tensor flat = null;
            for (Tensor t : inputs.values()) { flat = t; break; }
            System.out.println("######## " + key + " inputs=" + inputs.keySet());
            JitModule jit = ONNXExporter.script(model, new Tensor[]{flat}, "OnnxExportModule");
            Method m = jit.get_method("forward");
            Graph g = m.graph();
            ValueArrayRef ins = g.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                System.out.println("  in[" + i + "] " + v.debugName().getString()
                    + " node=" + (v.node().isNull() ? "null" : v.node().kind().toQualString().getString()));
            }
            printDeps(g.outputs().get(0), 0, new HashSet<Long>());
        }
    }

    static void printDeps(Value v, int depth, Set<Long> seen) {
        if (v == null || v.isNull() || depth > 60) return;
        long id = v.unique();
        if (!seen.add(id)) return;
        JitNode n = v.node();
        if (n == null || n.isNull()) {
            System.out.println(rep(depth) + v.debugName().getString() + " (no node)");
            return;
        }
        StringBuilder sb = new StringBuilder();
        sb.append(rep(depth)).append(v.debugName().getString()).append(" <- ")
          .append(n.kind().toQualString().getString());
        ValueArrayRef ni = n.inputs();
        sb.append("  in=").append(ni.size());
        // 输出张量类型信息
        try {
            Value o = n.outputs().get(0);
            sb.append("  shape=");
            org.bytedeco.pytorch.Tensor tt = o.toTensor();
            if (tt != null && tt.defined()) sb.append(Arrays.toString(tt.shape()));
            else sb.append("(non-tensor)");
        } catch (Throwable e) { sb.append("(type?)"); }
        System.out.println(sb);
        for (int i = 0; i < ni.size(); i++) {
            printDeps(ni.get(i), depth + 1, seen);
        }
    }
    static String rep(int d) { StringBuilder sb = new StringBuilder(); for (int i=0;i<d;i++) sb.append("  "); return sb.toString(); }
}
