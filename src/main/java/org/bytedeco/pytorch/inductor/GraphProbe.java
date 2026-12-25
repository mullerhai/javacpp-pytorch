/*
 * 探针：trace 出来的图里，权重到底长什么样？
 *
 * 目的：搞清楚 InductorGraphCapture 为什么抓到 0 个常量 / 0 个输入。
 * 要看：
 *   1) 图输入有几个、类型分别是什么（self? Tensor?）
 *   2) 权重是 prim::Constant 还是 prim::Param 还是别的东西
 *   3) 常量的 dtype / 形状
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.TreeMap;

public final class GraphProbe {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int L = 28, NH = 16, HD = 128, pastLen = 8;

        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = typed;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor[] ex = new Tensor[1 + 2 * L];
        ex[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            ex[1 + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            ex[1 + L + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        TensorVector tv = new TensorVector();
        for (Tensor t : ex) tv.push_back(t);

        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < L; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < L; i++) argNames.add("past_value_" + i);
        org.bytedeco.pytorch.StringVector names = new org.bytedeco.pytorch.StringVector();
        for (String s : argNames) names.push_back(s);

        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L];
                Tensor[] pv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L + i);
                }
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                                .forwardCached(ids, pastLen, pk, pv);
                return r.logits();
            }
        };

        System.out.println("trace 中…");
        Graph g = torch.trace_nn_module_multi_for_java(model, tv, fn, names);
        System.out.println("✓ trace 完成");

        // ---- 图输入 ----
        ValueArrayRef gi = g.inputs();
        System.out.println("=== 图输入: " + gi.size() + " 个 ===");
        for (int i = 0; i < Math.min(5, gi.size()); i++) {
            Value v = gi.get(i);
            String tn = InductorGraphCapture.typeName(v);
            System.out.println("  in[" + i + "] type=" + tn
                    + " dtype=" + v.type().get().str().getString());
        }

        // ---- 节点种类统计 ----
        TreeMap<String, Integer> hist = new TreeMap<>();
        List<JitNode> nodes = JavaGraphWalker.collectReachable(g);
        System.out.println("=== 可达节点: " + nodes.size() + " ===");
        for (JitNode n : nodes) {
            if (n == null || n.isNull()) continue;
            hist.merge(JavaGraphWalker.kindOf(n), 1, Integer::sum);
        }
        for (var e : hist.entrySet()) {
            System.out.printf("  %-40s %d%n", e.getKey(), e.getValue());
        }

        // ---- 常量长什么样 ----
        System.out.println("=== 前 5 个 prim::Constant ===");
        int shown = 0;
        for (JitNode n : nodes) {
            if (n == null || n.isNull()) continue;
            if (!JavaGraphWalker.kindOf(n).startsWith("prim::Constant")) continue;
            ValueArrayRef outs = n.outputs();
            Value v = outs.size() > 0 ? outs.get(0) : null;
            if (v == null || v.isNull()) continue;
            String ts = v.type().get().str().getString();
            System.out.println("  " + ts);
            if (++shown >= 5) break;
        }

        // ---- 图输出 ----
        ValueArrayRef go = g.outputs();
        System.out.println("=== 图输出: " + go.size() + " 个 ===");
        for (int i = 0; i < Math.min(3, go.size()); i++) {
            Value v = go.get(i);
            System.out.println("  out[" + i + "] type=" + v.type().get().str().getString());
        }
    }
}
