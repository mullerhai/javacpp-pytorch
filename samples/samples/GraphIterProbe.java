import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.graph_node_list;
import org.bytedeco.pytorch.jit.graph_node_list_iterator;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.Tensor;

import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 探查 graph_node_list 迭代器怎么判断到头。
 */
public class GraphIterProbe {

    public static void main(String[] args) {
        SequentialImpl model = new SequentialImpl();
        model.push_back(new LinearImpl(8, 16));
        Tensor input = randn(new long[]{2, 8});
        JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(model,
                new Tensor[]{input}, "Probe");
        Method m = jit.get_method("forward");
        Graph g = m.graph();
        graph_node_list nl = g.nodes();

        graph_node_list_iterator begin = nl.begin();
        graph_node_list_iterator end = nl.end();
        System.out.println("begin.address = " + begin.address());
        System.out.println("end.address   = " + end.address());
        System.out.println("begin.equals(end) = " + begin.equals(end));
        System.out.println("begin.multiply() = " + (begin.multiply() == null ? "null" : "ok"));

        graph_node_list_iterator it = nl.begin();
        for (int i = 0; i < 20; i++) {
            JitNode n = it.multiply();
            System.out.println("i=" + i
                    + " itAddr=" + it.address()
                    + " node=" + (n == null ? "null" : (n.isNull() ? "nullPtr" : "ok"))
                    + " nodeAddr=" + (n == null ? -1 : n.address()));
            graph_node_list_iterator nx = it.increment();
            System.out.println("   increment -> same obj? " + (nx == it)
                    + " nxAddr=" + nx.address() + " nxNodeAddr="
                    + (nx.multiply() == null ? -1 : nx.multiply().address()));
            it = nx;
        }
    }
}
