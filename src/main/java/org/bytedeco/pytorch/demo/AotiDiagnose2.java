/*
 * AOTI 诊断：对比 eager 前向 与 AOTI(.pt2) 前向 在同一输入上的 logits。
 *
 * 目的：确认 AOTI 产物输出乱码的根因是
 *   (a) 权重在导出/序列化过程中被破坏，还是
 *   (b) 图结构（尤其是 causal mask / 动态形状改写）不对。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.inductor.*;
import org.bytedeco.pytorch.autograd.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.jit.JitModule;

import java.util.Arrays;

public final class AotiDiagnose2 {

    public static void main(String[] args) throws Exception {
        String jitPath = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genaoti_mps/Qwen__Qwen3-0.6B/Qwen__Qwen3_0_6B_mps.jit.pt";
        String pt2Path = args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_mps/Qwen__Qwen3-0.6B/Qwen__Qwen3_0_6B_mps.pt2";

        // ---------- 1) 打印 .jit.pt 的 forward 图（前 60 个节点） ----------
        System.out.println("=== 1) TorchScript 归档的 forward 图 ===");
        JitModule m = org.bytedeco.pytorch.global.torch.load(jitPath);
        var g = m.get_method("forward").graph();
        System.out.println("  图输入: " + g.inputs().size() + ", 图输出: " + g.outputs().size());
        int i = 0;
        org.bytedeco.pytorch.jit.graph_node_list_iterator nit = g.nodes().begin();
        org.bytedeco.pytorch.jit.graph_node_list_iterator nend = g.nodes().end();
        while (!nit.equals(nend)) {
            org.bytedeco.pytorch.jit.JitNode n = nit.access();
            if (i++ > 60) break;
            String outName = "?";
            if (n.outputs().size() > 0) {
                outName = n.output(0).debugName().getString();
            }
            StringBuilder sb = new StringBuilder();
            sb.append("  #").append(n.kind()).append(" ").append(outName).append(" = ");
            org.bytedeco.pytorch.jit.ValueArrayRef nins = n.inputs();
            for (int k = 0; k < nins.size(); k++) {
                sb.append(nins.get(k).debugName().getString()).append(", ");
            }
            System.out.println(sb);
            nit = nit.increment();
        }

        // ---------- 2) 用固定输入跑 AOTI，看 top-5 token ----------
        System.out.println("=== 2) AOTI(.pt2) 前向 top-5 ===");
        String modelName = "Qwen__Qwen3_0_6B_mps";
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2Path, modelName, false, 1L, (byte) -1, false);

        long[] ids = {151644, 8948, 198, 9707, 151645, 198};
        Tensor t = org.bytedeco.pytorch.global.torch.tensor(ids)
                .reshape(new long[]{1, ids.length})
                .to(new org.bytedeco.pytorch.Device(
                                org.bytedeco.pytorch.global.torch.DeviceType.MPS),
                        org.bytedeco.pytorch.global.torch.ScalarType.Long);
        TensorVector in = new TensorVector();
        in.push_back(t);
        Tensor logits = loader.run(in).get(0);
        System.out.println("  logits shape = " + Arrays.toString(logits.sizes().vec().get())
                + "  dtype=" + logits.scalar_type());

        Tensor row = logits.select(1, ids.length - 1).select(0, 0);
        if (row.scalar_type() != org.bytedeco.pytorch.global.torch.ScalarType.Float) {
            row = row.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        }
        float[] data = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
        Integer[] idx = new Integer[data.length];
        for (int k = 0; k < data.length; k++) idx[k] = k;
        Arrays.sort(idx, (a, b) -> Float.compare(data[b], data[a]));
        for (int k = 0; k < 10; k++) {
            System.out.printf("  top-%d  id=%d  logit=%.4f%n", k + 1, idx[k], data[idx[k]]);
        }
        float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
        for (int k = 0; k < data.length; k++) {
            mn = Math.min(mn, data[k]);
            mx = Math.max(mx, data[k]);
        }
        System.out.println("  min=" + mn + " max=" + mx);
    }
}
