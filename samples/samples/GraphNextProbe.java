import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.graph_node_list;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.Tensor;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

/**
 * 探查用 JitNode.next() 走图是否可行。
 */
public class GraphNextProbe {

    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        Tensor input = org.bytedeco.pytorch.global.torch.randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();
        graph_node_list nl = g.nodes();

        System.out.println("=== front() / back() ===");
        JitNode front = nl.front();
        JitNode back = nl.back();
        System.out.println("front kind = " + front.kind().toString());
        System.out.println("back  kind = " + back.kind().toString());

        System.out.println("\n=== 用 next() 走 ===");
        int n = 0;
        for (JitNode node = nl.front(); node != null && !node.isNull(); node = node.next()) {
            System.out.println("  node " + (n++) + " " + node.kind().toString());
            if (n > 30) {
                System.out.println("  ... 超过 30，停止");
                break;
            }
        }
        System.out.println("共 " + n + " 个节点");
    }
}
