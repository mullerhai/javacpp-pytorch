package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Method;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.jit.graph_node_list;
import org.bytedeco.pytorch.jit.graph_node_list_iterator;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

import java.util.ArrayList;
import java.util.List;

/** 探针：TorchScript 图里常量张量与 named_parameters 的 storage 是否同一份。 */
public final class JitGraphProbe {
    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType("cpu"));

        List<Feature> f = new ArrayList<>();
        for (int i = 0; i < 4; i++) f.add(new SparseFeature("f" + i, 32, 8));

        Module m = new org.bytedeco.pytorch.recommend.models.ranking.DeepFM(
                f, f, 8, new long[]{32L, 16L}, 0.2f, "cpu");
        m.eval();

        // named_parameters 的 data_ptr
        java.util.Map<String, Long> ptrs = new java.util.LinkedHashMap<>();
        StringTensorDict np = m.named_parameters();
        for (int i = 0; i < np.size(); i++) {
            StringTensorDictItem it = np.get(i);
            Tensor t = it.value();
            ptrs.put(it.key().getString(), t.data_ptr() == null ? 0L : t.data_ptr().address());
        }
        System.out.println("named_parameters: " + ptrs);

        Tensor x = torch.randint(32L, new long[]{4, 1}).to(org.bytedeco.pytorch.global.torch.ScalarType.Int);
        JitModule jm = ONNXExporter.script(m, new Tensor[]{x}, "DeepFM");
        Method meth = jm.get_method("forward");
        Graph g = meth.graph();
        System.out.println("graph inputs: " + g.inputs().size());
        ValueArrayRef ins = g.inputs();
        for (int i = 0; i < ins.size(); i++) {
            System.out.println("  in[" + i + "] = " + ins.get(i).debugName().getString());
        }
        graph_node_list nl = g.nodes();
        int n = 0;
        // 结束条件必须比地址：`increment()` 每次返回新对象，
        // 用 `it != nl.end()` 做引用比较会永远不等 → 死循环。
        long endAddr = nl.end().address();
        for (graph_node_list_iterator it = nl.begin(); it.address() != endAddr; ) {
            JitNode node = it.multiply();
            it = it.increment();
            String kind = node.kind().toString();
            if (n < 25 || kind.contains("Constant")) {
                System.out.println("  node " + (n++) + " " + kind
                        + " attrs=" + node.attributeNamesS().size());
                if (kind.contains("Constant")) {
                    org.bytedeco.pytorch.c10.Symbol sym =
                            org.bytedeco.pytorch.c10.Symbol.attr("value");
                    try {
                        Tensor tv = node.t(sym);
                        if (tv != null && tv.defined()) {
                            System.out.println("     const tensor ptr=" + tv.data_ptr()
                                    + " shape=" + java.util.Arrays.toString(tv.shape()));
                        }
                    } catch (Throwable t) {
                        System.out.println("     const read fail " + t);
                    }
                }
            }
        }
    }
}
