/*
 * ONNX 图结构体检：
 *   1. 有没有「输出没被任何节点引用」的死节点
 *   2. 有没有孤立输入（initializer 混进 graph.input）
 *   3. 图输入 / 图输出的形状与符号维
 *   4. 节点数 / 算子分布
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;
import org.bytedeco.onnx.ValueInfoProto;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXModelInfo;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXTensorInfo;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class OnnxGraphAudit {

    public static void main(String[] args) throws Exception {
        Path p = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genonnx/Qwen__Qwen3-0.6B/Qwen__Qwen3-0.6B.onnx");
        System.out.println("审计: " + p);

        byte[] bytes = java.nio.file.Files.readAllBytes(p);
        ModelProto model = new ModelProto();
        try (org.bytedeco.javacpp.BytePointer bp =
                     new org.bytedeco.javacpp.BytePointer(bytes)) {
            model.ParseFromString(bp);
        }
        GraphProto g = model.graph();
        System.out.println("节点数 = " + g.node_size()
                + ", 初始化器 = " + g.initializer_size()
                + ", 图输入 = " + g.input_size()
                + ", 图输出 = " + g.output_size());

        // ---- 1) 死节点检测 ----
        Set<String> live = new HashSet<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.input_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.input(k);
                if (bp == null) continue;
                String in = bp.getString();
                if (!in.isEmpty()) live.add(in);
            }
        }
        for (int i = 0; i < g.output_size(); i++) live.add(g.output(i).name().getString());

        List<String> dead = new ArrayList<>();
        Map<String, Integer> opHist = new HashMap<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            opHist.merge(n.op_type().getString(), 1, Integer::sum);
            boolean anyLive = false;
            for (int k = 0; k < n.output_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.output(k);
                if (bp == null) continue;
                String out = bp.getString();
                if (!out.isEmpty() && live.contains(out)) { anyLive = true; break; }
            }
            if (!anyLive) dead.add(n.op_type().getString() + " → " + outNames(n));
        }
        System.out.println();
        System.out.println("=== 死节点（输出无人引用）===");
        if (dead.isEmpty()) {
            System.out.println("  ✓ 无死节点");
        } else {
            System.out.println("  ✗ " + dead.size() + " 个死节点:");
            Map<String, Integer> deadByOp = new HashMap<>();
            for (String d : dead) deadByOp.merge(d.split(" ")[0], 1, Integer::sum);
            System.out.println("    按算子分类:");
            deadByOp.entrySet().stream()
                    .sorted((a, b) -> b.getValue() - a.getValue())
                    .forEach(e -> System.out.printf("      %-16s %d%n", e.getKey(), e.getValue()));
            for (int i = 0; i < Math.min(8, dead.size()); i++) {
                System.out.println("    " + dead.get(i));
            }
            // 打印死节点的输入，看它们引用了谁
            int shown = 0;
            for (int i = 0; i < g.node_size() && shown < 8; i++) {
                NodeProto n = g.node(i);
                boolean anyLive = false;
                for (int k = 0; k < n.output_size(); k++) {
                    org.bytedeco.javacpp.BytePointer bp = n.output(k);
                    if (bp == null) continue;
                    if (!bp.getString().isEmpty() && live.contains(bp.getString())) { anyLive = true; break; }
                }
                if (anyLive) continue;
                StringBuilder sb = new StringBuilder("    死节点输入: ");
                for (int k = 0; k < n.input_size(); k++) {
                    org.bytedeco.javacpp.BytePointer bp = n.input(k);
                    sb.append(k > 0 ? " , " : "");
                    sb.append(bp == null ? "<null>" : bp.getString());
                }
                System.out.println(sb);
                shown++;
            }
        }

        // ---- 1b) 死节点的输入是否还解析得到（悬空引用）----
        Set<String> initSet = new HashSet<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            initSet.add(g.initializer(i).name().getString());
        }
        Set<String> graphIn = new HashSet<>();
        for (int i = 0; i < g.input_size(); i++) {
            graphIn.add(g.input(i).name().getString());
        }
        List<String> dangling = new ArrayList<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            boolean anyLive = false;
            for (int k = 0; k < n.output_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.output(k);
                if (bp == null) continue;
                String out = bp.getString();
                if (!out.isEmpty() && live.contains(out)) { anyLive = true; break; }
            }
            if (anyLive) continue;
            for (int k = 0; k < n.input_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.input(k);
                if (bp == null) continue;
                String in = bp.getString();
                if (in.isEmpty()) continue;
                if (!initSet.contains(in) && !graphIn.contains(in) && !live.contains(in)) {
                    dangling.add(n.op_type().getString() + " ← " + in);
                }
            }
        }
        System.out.println("  悬空输入引用: " + dangling.size());
        for (int i = 0; i < Math.min(8, dangling.size()); i++) {
            System.out.println("    " + dangling.get(i));
        }

        // ---- 2) 孤立图输入 ----
        Set<String> initNames = new HashSet<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            initNames.add(g.initializer(i).name().getString());
        }
        List<String> orphanInputs = new ArrayList<>();
        List<String> initInInputs = new ArrayList<>();
        for (int i = 0; i < g.input_size(); i++) {
            ValueInfoProto vi = g.input(i);
            String nm = vi.name().getString();
            if (initNames.contains(nm)) { initInInputs.add(nm); continue; }
            if (!live.contains(nm)) orphanInputs.add(nm);
        }
        int tCount = 0;
        for (String nm : initNames) if (nm.endsWith("_t")) tCount++;
        System.out.println("  其中 _t（转置副本）权重 = " + tCount);
        // _t 权重是否只被死节点引用？
        Map<String, Integer> refByLive = new HashMap<>();
        Map<String, Integer> refByDead = new HashMap<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            boolean anyLive = false;
            for (int k = 0; k < n.output_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.output(k);
                if (bp == null) continue;
                if (!bp.getString().isEmpty() && live.contains(bp.getString())) { anyLive = true; break; }
            }
            for (int k = 0; k < n.input_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.input(k);
                if (bp == null) continue;
                String in = bp.getString();
                if (!in.endsWith("_t")) continue;
                if (anyLive) refByLive.merge(in, 1, Integer::sum);
                else refByDead.merge(in, 1, Integer::sum);
            }
        }
        int onlyDead = 0, alsoLive = 0;
        for (String nm : initNames) {
            if (!nm.endsWith("_t")) continue;
            if (refByLive.containsKey(nm)) alsoLive++;
            else if (refByDead.containsKey(nm)) onlyDead++;
        }
        System.out.println("  _t 权重：只被死节点引用 = " + onlyDead
                + "，同时被活节点引用 = " + alsoLive);
        // 打印引用 onnx_weight_2_t 的所有节点
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.input_size(); k++) {
                org.bytedeco.javacpp.BytePointer bp = n.input(k);
                if (bp == null) continue;
                if (!bp.getString().equals("onnx_weight_2_t")) continue;
                boolean anyLive = false;
                for (int q = 0; q < n.output_size(); q++) {
                    org.bytedeco.javacpp.BytePointer ob = n.output(q);
                    if (ob == null) continue;
                    if (!ob.getString().isEmpty() && live.contains(ob.getString())) { anyLive = true; break; }
                }
                StringBuilder sin = new StringBuilder();
                for (int q = 0; q < n.input_size(); q++) {
                    org.bytedeco.javacpp.BytePointer ib = n.input(q);
                    sin.append(q > 0 ? " , " : "");
                    sin.append(ib == null ? "<null>" : ib.getString());
                }
                System.out.println("    引用 onnx_weight_2_t 的节点 #" + i + " op="
                        + n.op_type().getString() + " 输出=" + outNames(n)
                        + " 输入=[" + sin + "]"
                        + " 存活=" + anyLive);
                // 该节点输出的消费者
                String o = outNames(n);
                for (int j = 0; j < g.node_size(); j++) {
                    NodeProto m = g.node(j);
                    for (int q = 0; q < m.input_size(); q++) {
                        org.bytedeco.javacpp.BytePointer ib = m.input(q);
                        if (ib == null) continue;
                        if (ib.getString().equals(o)) {
                            System.out.println("        ← 被节点 #" + j + " op="
                                    + m.op_type().getString() + " 消费");
                        }
                    }
                }
            }
        }

        System.out.println();
        System.out.println("=== 图输入 ===");
        System.out.println("  总数 " + g.input_size()
                + "（其中 initializer 也列在输入里: " + initInInputs.size() + "）");
        List<String> orphanOut = new ArrayList<>();
        for (int i = 0; i < g.input_size(); i++) {
            ValueInfoProto vi = g.input(i);
            if (initNames.contains(vi.name().getString())) continue;
            System.out.println("  " + vi.name().getString() + "  " + shapeStr(vi));
        }
        System.out.println("=== 孤立图输入（非 initializer 且无人引用）===");
        if (orphanInputs.isEmpty()) {
            System.out.println("  ✓ 无孤立输入");
        } else {
            System.out.println("  ✗ " + orphanInputs.size() + " 个: "
                    + orphanInputs.subList(0, Math.min(10, orphanInputs.size())));
        }
        System.out.println("=== 图输出 ===");
        for (int i = 0; i < g.output_size(); i++) {
            System.out.println("  " + g.output(i).name().getString() + "  " + shapeStr(g.output(i)));
        }

        // ---- 3) 算子分布 top 15 ----
        System.out.println();
        System.out.println("=== 算子分布 top 15 ===");
        opHist.entrySet().stream()
                .sorted((a, b) -> b.getValue() - a.getValue())
                .limit(15)
                .forEach(e -> System.out.printf("  %-20s %d%n", e.getKey(), e.getValue()));

        // ---- 3b) Constant 节点的 dtype 分布（找残留的 bfloat16）----
        System.out.println();
        System.out.println("=== initializer dtype 分布 ===");
        Map<Integer, Integer> initDtype = new HashMap<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            initDtype.merge(g.initializer(i).data_type(), 1, Integer::sum);
        }
        initDtype.forEach((k, v) -> System.out.printf("  elemType=%d (%s) × %d%n",
                k, elemTypeName(k), v));

        // ---- 3c) Constant 节点的 dtype 分布 ----
        Map<Integer, Integer> constDtype = new HashMap<>();
        List<String> bf16Consts = new ArrayList<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            if (!"Constant".equals(n.op_type().getString())) continue;
            for (int a = 0; a < n.attribute_size(); a++) {
                org.bytedeco.onnx.AttributeProto at = n.attribute(a);
                if (!at.has_t()) continue;
                org.bytedeco.onnx.TensorProto tp = at.t();
                int dt = tp.data_type();
                constDtype.merge(dt, 1, Integer::sum);
                if (dt == 14 && bf16Consts.size() < 8) {
                    bf16Consts.add("节点 #" + i + " 输出=" + outNames(n)
                            + " 尺寸=" + tp.dims_size());
                }
            }
        }
        System.out.println();
        System.out.println("=== Constant 节点 dtype 分布 ===");
        if (constDtype.isEmpty()) {
            System.out.println("  (无)");
        } else {
            constDtype.forEach((k, v) -> System.out.printf("  elemType=%d (%s) × %d%n",
                    k, elemTypeName(k), v));
        }
        if (!bf16Consts.isEmpty()) {
            System.out.println("  ★ 残留 bfloat16 Constant:");
            for (String s2 : bf16Consts) System.out.println("    " + s2);
        }

        // ---- 4) ORT 视角 ----
        System.out.println();
        System.out.println("=== ONNX Runtime 视角 ===");
        try (ONNXSession sess = ONNXSession.load(p)) {
            ONNXModelInfo mi = sess.getModelInfo();
            System.out.println("  输入:");
            for (ONNXTensorInfo ti : mi.getInputs()) {
                System.out.println("    " + ti.getName() + " " + ti.getElementTypeString()
                        + " shape=" + Arrays.toString(ti.getShape())
                        + " 动态=" + ti.hasDynamicShape());
            }
            System.out.println("  输出:");
            for (ONNXTensorInfo ti : mi.getOutputs()) {
                System.out.println("    " + ti.getName() + " " + ti.getElementTypeString()
                        + " shape=" + Arrays.toString(ti.getShape())
                        + " 动态=" + ti.hasDynamicShape());
            }
        }
    }

    static String elemTypeName(int t) {
        switch (t) {
            case 1: return "float32";
            case 2: return "uint8";
            case 3: return "int8";
            case 6: return "int32";
            case 7: return "int64";
            case 9: return "bool";
            case 10: return "float16";
            case 11: return "float64";
            case 14: return "bfloat16";
            default: return "?";
        }
    }

    static String outNames(NodeProto n) {
        List<String> l = new ArrayList<>();
        for (int k = 0; k < n.output_size(); k++) {
            org.bytedeco.javacpp.BytePointer bp = n.output(k);
            l.add(bp == null ? "" : bp.getString());
        }
        return String.join(",", l);
    }

    static String shapeStr(ValueInfoProto vi) {
        StringBuilder sb = new StringBuilder("[");
        org.bytedeco.onnx.TypeProto_Tensor tt = vi.type().tensor_type();
        org.bytedeco.onnx.TensorShapeProto sh = tt.shape();
        for (int i = 0; i < sh.dim_size(); i++) {
            org.bytedeco.onnx.Dimension d = sh.dim(i);
            if (sb.length() > 1) sb.append(", ");
            if (d.has_dim_param()) sb.append(d.dim_param().getString());
            else sb.append(d.dim_value());
        }
        return sb.append("] elemType=").append(tt.elem_type()).toString();
    }
}
