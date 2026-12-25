/*
 * ONNX 导出后处理 —— 纯 Java，不依赖 libtorch 重编。
 *
 * 解决两个真问题：
 *
 *   1) 死节点残留
 *      libtorch 侧的 DCE 只剪 Constant 节点（onnx_aten_converter.h 里
 *      明确写了「只删 Constant 节点」），所以 aten::t 分支产生的
 *      重复 MatMul（197 个）会留在图里。本类做**通用后向可达性 DCE**：
 *      从图输出反向标记所有活节点，删掉其余的。
 *
 *   2) initializer 同时列在 graph.input 里
 *      ExportOptions.keepInitializersAsInputs 默认 true，权重既写进
 *      initializer 又留在 graph.input，ORT 就无法做常量折叠，刷一屏：
 *        [W:onnxruntime:, graph.cc:1462 Graph] Initializer onnx_weight_0
 *        appears in graph inputs and will not be treated as constant value.
 *      本类把纯 initializer 的输入从 graph.input 里摘掉。
 *
 * 所有改动都基于**官方 ONNX protobuf**（javacpp org.bytedeco:onnx 的
 * ModelProto / GraphProto / NodeProto），没有手写任何编解码。
 */
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;
import org.bytedeco.onnx.ValueInfoProto;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * ONNX 图的后处理清理器。
 *
 * <p>典型用法（在 {@code ONNXExporter.exportToFile} 里、写出文件之前调用）：
 * <pre>{@code
 * ONNXGraphCleaner.Result r = ONNXGraphCleaner.clean(bytes);
 * byte[] cleaned = r.bytes();
 * }</pre>
 */
public final class ONNXGraphCleaner {

    private ONNXGraphCleaner() { }

    /** 清理结果。 */
    public static final class Result {
        private final byte[] bytes;
        private final int removedNodes;
        private final int removedInputs;
        private final int removedInitializers;
        private final int totalNodes;
        private final int totalInputs;

        Result(byte[] bytes, int removedNodes, int removedInputs,
               int removedInitializers, int totalNodes, int totalInputs) {
            this.bytes = bytes;
            this.removedNodes = removedNodes;
            this.removedInputs = removedInputs;
            this.removedInitializers = removedInitializers;
            this.totalNodes = totalNodes;
            this.totalInputs = totalInputs;
        }

        /** 清理后的模型字节。 */
        public byte[] bytes() { return bytes; }
        /** 删掉的死节点数。 */
        public int removedNodes() { return removedNodes; }
        /** 从 graph.input 里摘掉的 initializer 数。 */
        public int removedInputs() { return removedInputs; }
        /** 删掉的死 initializer 数。 */
        public int removedInitializers() { return removedInitializers; }
        /** 清理前的节点总数。 */
        public int totalNodes() { return totalNodes; }
        /** 清理前的 graph.input 总数。 */
        public int totalInputs() { return totalInputs; }

        @Override public String toString() {
            return "死节点=" + removedNodes
                    + ", 摘掉的双重输入=" + removedInputs
                    + ", 死 initializer=" + removedInitializers
                    + " (节点 " + totalNodes + "→" + (totalNodes - removedNodes)
                    + ", 输入 " + totalInputs + "→" + (totalInputs - removedInputs) + ")";
        }
    }

    /**
     * 清理 ONNX 模型字节。
     *
     * @param protoBytes 原始模型字节
     * @return 清理结果；解析失败时原样返回（不抛异常）
     */
    public static Result clean(byte[] protoBytes) {
        ModelProto model = new ModelProto();
        try (BytePointer bp = new BytePointer(protoBytes)) {
            if (!model.ParseFromString(bp)) {
                return new Result(protoBytes, 0, 0, 0, 0, 0);
            }
        } catch (RuntimeException e) {
            return new Result(protoBytes, 0, 0, 0, 0, 0);
        }

        GraphProto g = model.graph();
        if (g == null) {
            return new Result(protoBytes, 0, 0, 0, 0, 0);
        }

        int totalNodes = g.node_size();
        int totalInputs = g.input_size();

        // ---- 1. 收集名字空间 ------------------------------------------------
        // initializer 名字
        Set<String> initNames = new HashSet<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            initNames.add(g.initializer(i).name().getString());
        }
        // 节点输出名（= 被定义的名字）
        Set<String> definedByNode = new HashSet<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.output_size(); k++) {
                BytePointer o = n.output(k);
                if (o != null && !o.getString().isEmpty()) {
                    definedByNode.add(o.getString());
                }
            }
        }
        // 图输出名（根）
        Set<String> roots = new HashSet<>();
        for (int i = 0; i < g.output_size(); i++) {
            roots.add(g.output(i).name().getString());
        }

        // ---- 2. 后向可达性：标出活节点 -------------------------------------
        // 定义：producer(名字) -> 产出该名字的节点下标
        Map<String, Integer> producer = new HashMap<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.output_size(); k++) {
                BytePointer o = n.output(k);
                if (o != null && !o.getString().isEmpty()) {
                    producer.put(o.getString(), i);
                }
            }
        }

        boolean[] live = new boolean[g.node_size()];
        // 用「需要访问的名字」队列做反向遍历
        List<String> work = new ArrayList<>(roots);
        Set<String> visited = new HashSet<>(roots);
        while (!work.isEmpty()) {
            String name = work.remove(work.size() - 1);
            Integer p = producer.get(name);
            if (p == null) continue;
            if (live[p]) continue;
            live[p] = true;
            NodeProto n = g.node(p);
            for (int k = 0; k < n.input_size(); k++) {
                BytePointer in = n.input(k);
                if (in == null) continue;
                String s = in.getString();
                if (s.isEmpty() || visited.contains(s)) continue;
                visited.add(s);
                work.add(s);
            }
        }

        // ---- 3. 删掉死节点 -------------------------------------------------
        // 死节点的输出没人用；它的输入（权重）如果也没人用，
        // 那对应的 initializer 也是死的（下一段一并清）。
        //
        // ★ 必须先深拷贝再 clear_node() ★
        // clear_node() 会销毁所有原生 NodeProto；如果只留引用再拷贝，
        // 读到的就是已释放的内存（表现为 op_type() 返回 null，
        // 或者 initializer 全被误判成死节点）。
        int removedNodes = 0;
        List<NodeProto> keep = new ArrayList<>();
        for (int i = 0; i < g.node_size(); i++) {
            if (live[i]) {
                keep.add(new NodeProto(g.node(i)));
            } else {
                removedNodes++;
            }
        }
        if (removedNodes > 0) {
            g.clear_node();
            for (NodeProto n : keep) {
                NodeProto nn = g.add_node();
                nn.put(n);
            }
        }

        // ---- 4. 清理死 initializer -----------------------------------------
        // 现在重算「被引用」的名字集合（用清理后的节点表）。
        Set<String> referenced = new HashSet<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.input_size(); k++) {
                BytePointer in = n.input(k);
                if (in != null && !in.getString().isEmpty()) {
                    referenced.add(in.getString());
                }
            }
        }
        for (int i = 0; i < g.output_size(); i++) {
            referenced.add(g.output(i).name().getString());
        }
        // 真正的图输入（input_ids 等）必须保留
        Set<String> realInputs = new HashSet<>();
        for (int i = 0; i < totalInputs; i++) {
            String nm = g.input(i).name().getString();
            if (!initNames.contains(nm)) {
                realInputs.add(nm);
                referenced.add(nm);
            }
        }

        int removedInitializers = 0;
        List<TensorProto> keepInit = new ArrayList<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            TensorProto t = g.initializer(i);
            String nm = t.name().getString();
            if (referenced.contains(nm)) {
                // 同样先深拷贝，clear_initializer() 会销毁原生对象。
                keepInit.add(new TensorProto(t));
            } else {
                removedInitializers++;
            }
        }
        if (removedInitializers > 0) {
            g.clear_initializer();
            for (TensorProto t : keepInit) {
                TensorProto tt = g.add_initializer();
                tt.put(t);
            }
        }

        // ---- 5. 把「纯 initializer」从 graph.input 里摘掉 --------------------
        // 这是 ORT 告警
        //   "Initializer onnx_weight_0 appears in graph inputs and will not be
        //    treated as constant value/weight"
        // 的根因。摘掉之后 ORT 才能做 const folding。
        int removedInputs = 0;
        List<ValueInfoProto> keepInputs = new ArrayList<>();
        for (int i = 0; i < g.input_size(); i++) {
            ValueInfoProto vi = g.input(i);
            String nm = vi.name().getString();
            if (initNames.contains(nm)) {
                removedInputs++;
            } else {
                keepInputs.add(new ValueInfoProto(vi));
            }
        }
        if (removedInputs > 0) {
            g.clear_input();
            for (ValueInfoProto vi : keepInputs) {
                ValueInfoProto vv = g.add_input();
                vv.put(vi);
            }
        }

        // ---- 6. 序列化 ------------------------------------------------------
        byte[] out;
        try {
            // SerializeToString(BytePointer*) 在 javacpp 的 onnx preset 上会崩
            // （protobuf 的 std::string* 重载映射不对），所以用
            // ByteSizeLong + SerializeToArray 这条官方路径。
            int size = (int) model.ByteSizeLong();
            try (BytePointer bp = new BytePointer(size)) {
                if (!model.SerializeToArray(bp, size)) {
                    return new Result(protoBytes, 0, 0, 0, totalNodes, totalInputs);
                }
                out = new byte[size];
                bp.get(out);
            }
        } catch (RuntimeException e) {
            // 序列化失败就退回原始字节，绝不产出损坏的模型
            return new Result(protoBytes, 0, 0, 0, totalNodes, totalInputs);
        }

        return new Result(out, removedNodes, removedInputs,
                removedInitializers, totalNodes, totalInputs);
    }
}
