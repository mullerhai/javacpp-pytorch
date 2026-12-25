/*
 * 验证 ONNXGraphCleaner：
 *   1. 对已有 .onnx 做清理
 *   2. 清理前后都用体检工具对比（死节点 / 图输入 / 初始化器）
 *   3. 用 ONNX Runtime 真实推理，确认清理后模型仍可加载并输出正确 logits
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.TensorProto;
import org.bytedeco.onnx.ValueInfoProto;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.onnx.ONNXGraphCleaner;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXModelInfo;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXTensorInfo;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class OnnxCleanVerify {

    public static void main(String[] args) throws Exception {
        Path src = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genonnx/Qwen__Qwen3-0.6B/Qwen__Qwen3-0.6B.onnx");
        Path out = Path.of(args.length > 1 ? args[1]
                : "/tmp/cleaned.onnx");

        byte[] raw = Files.readAllBytes(src);
        System.out.println("原始文件: " + src + "  (" + raw.length + " 字节)");

        report("清理前", raw);

        ONNXGraphCleaner.Result r = ONNXGraphCleaner.clean(raw);
        System.out.println();
        System.out.println("清理结果: " + r);
        Files.write(out, r.bytes());
        System.out.println("已写出: " + out + "  (" + r.bytes().length + " 字节)");

        report("清理后", r.bytes());

        // ---- ONNX Runtime 真实推理 ----
        System.out.println();
        System.out.println("=== ONNX Runtime 推理验证 ===");
        try (ONNXSession sess = ONNXSession.load(out)) {
            ONNXModelInfo mi = sess.getModelInfo();
            for (ONNXTensorInfo ti : mi.getInputs()) {
                System.out.println("  输入 " + ti.getName() + " " + ti.getElementTypeString()
                        + " shape=" + Arrays.toString(ti.getShape())
                        + " 动态=" + ti.hasDynamicShape());
            }
            // 用非 3 的长度（之前会报 Expected: 3）验证动态序列长度
            int[] ids = {1, 5, 3, 9, 7, 11};
            long[] v = new long[ids.length];
            for (int i = 0; i < ids.length; i++) v[i] = ids[i];
            Tensor input = org.bytedeco.pytorch.global.torch.tensor(v)
                    .to(org.bytedeco.pytorch.global.torch.ScalarType.Long)
                    .reshape(new long[]{1, ids.length});
            Map<String, Tensor> in = new HashMap<>();
            String inName = mi.getInputs().get(0).getName();
            in.put(inName, input);
            Map<String, Tensor> outs = sess.run(in);
            Tensor lg = outs.values().iterator().next();
            System.out.println("  ✓ 推理 ok, 输出名=" + outs.keySet()
                    + ", logits shape=" + Arrays.toString(shapeOf(lg))
                    + " (输入 seq=6，不是 trace 时的 3)");
        }
    }

    static long[] shapeOf(Tensor t) {
        long[] s = new long[(int) t.dim()];
        for (int i = 0; i < s.length; i++) s[i] = t.size(i);
        return s;
    }

    static void report(String tag, byte[] bytes) {
        ModelProto model = new ModelProto();
        try (BytePointer bp = new BytePointer(bytes)) {
            if (!model.ParseFromString(bp)) {
                System.out.println("[" + tag + "] 解析失败");
                return;
            }
        }
        GraphProto g = model.graph();

        Set<String> initNames = new HashSet<>();
        for (int i = 0; i < g.initializer_size(); i++) {
            initNames.add(g.initializer(i).name().getString());
        }

        // 后向可达性（与 cleaner 同一套逻辑）
        Map<String, Integer> producer = new HashMap<>();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.output_size(); k++) {
                org.bytedeco.javacpp.BytePointer o = n.output(k);
                if (o != null && !o.getString().isEmpty()) producer.put(o.getString(), i);
            }
        }
        boolean[] live = new boolean[g.node_size()];
        List<String> work = new ArrayList<>();
        for (int i = 0; i < g.output_size(); i++) work.add(g.output(i).name().getString());
        Set<String> seen = new HashSet<>(work);
        while (!work.isEmpty()) {
            String nm = work.remove(work.size() - 1);
            Integer p = producer.get(nm);
            if (p == null || live[p]) continue;
            live[p] = true;
            NodeProto n = g.node(p);
            for (int k = 0; k < n.input_size(); k++) {
                org.bytedeco.javacpp.BytePointer in = n.input(k);
                if (in == null) continue;
                String s = in.getString();
                if (s.isEmpty() || seen.contains(s)) continue;
                seen.add(s);
                work.add(s);
            }
        }
        int dead = 0;
        Map<String, Integer> deadByOp = new HashMap<>();
        for (int i = 0; i < g.node_size(); i++) {
            if (!live[i]) {
                dead++;
                deadByOp.merge(g.node(i).op_type().getString(), 1, Integer::sum);
            }
        }

        int dupInputs = 0;
        List<String> realIn = new ArrayList<>();
        for (int i = 0; i < g.input_size(); i++) {
            String nm = g.input(i).name().getString();
            if (initNames.contains(nm)) dupInputs++;
            else realIn.add(nm);
        }

        // 悬空引用检查
        Set<String> defined = new HashSet<>(producer.keySet());
        for (String nm : initNames) defined.add(nm);
        for (int i = 0; i < g.input_size(); i++) defined.add(g.input(i).name().getString());
        int dangling = 0;
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto n = g.node(i);
            for (int k = 0; k < n.input_size(); k++) {
                org.bytedeco.javacpp.BytePointer in = n.input(k);
                if (in == null) continue;
                String s = in.getString();
                if (!s.isEmpty() && !defined.contains(s)) dangling++;
            }
        }

        System.out.println();
        System.out.println("[" + tag + "] 节点=" + g.node_size()
                + ", 初始化器=" + g.initializer_size()
                + ", 图输入=" + g.input_size()
                + ", 图输出=" + g.output_size());
        System.out.println("   死节点 = " + dead
                + (dead > 0 ? "  " + deadByOp : "")
                + " | 悬空引用 = " + dangling);
        System.out.println("   initializer 同时在 graph.input 里 = " + dupInputs
                + "  | 真正的图输入 = " + realIn);
    }
}
