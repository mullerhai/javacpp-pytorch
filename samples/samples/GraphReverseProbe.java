import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

/**
 * 探查：从图输出反向遍历，看能不能拿到全部节点。
 */
public class GraphReverseProbe {

    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        Tensor input = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();

        // 从图输出往回走
        List<JitNode> ordered = new ArrayList<>();
        Set<Long> seen = new LinkedHashSet<>();
        List<Value> outs = new ArrayList<>();
        ValueArrayRef gouts = g.outputs();
        for (int i = 0; i < gouts.size(); i++) {
            outs.add(gouts.get(i));
        }
        System.out.println("图输出数 = " + outs.size());

        // 深度优先回溯
        for (Value v : outs) {
            backtrack(v, ordered, seen, 0);
        }
        System.out.println("回溯得到 " + ordered.size() + " 个节点");
        for (JitNode n : ordered) {
            System.out.println("  " + n.kind().toQualString().getString()
                    + "   unique=" + n.output().unique());
        }

        // 反向（从输出往输入）
        List<JitNode> rev = new ArrayList<>(ordered);
        java.util.Collections.reverse(rev);
        System.out.println("\n=== 反向顺序 ===");
        for (JitNode n : rev) {
            System.out.println("  " + n.kind().toQualString().getString());
        }
    }

    static void backtrack(Value v, List<JitNode> ordered, Set<Long> seen, int depth) {
        if (v == null || v.isNull() || depth > 500) {
            return;
        }
        // 用 Value 自己的 unique() 去重（node.output() 对多输出节点会抛异常）。
        long id = v.unique();
        if (!seen.add(id)) {
            return;
        }
        JitNode n = v.node();
        if (n == null || n.isNull()) {
            return;
        }
        ordered.add(n);
        ValueArrayRef ins = n.inputs();
        for (int i = 0; i < ins.size(); i++) {
            backtrack(ins.get(i), ordered, seen, depth + 1);
        }
    }
}
